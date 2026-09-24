import os, glob, argparse, random
import numpy as np
import torch
from safetensors.torch import load_file
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio
import train as T
from model import StreamingNet
from dataset_synth import HFStreamingVideos
from updater_probes import build_cache, get_teacher, vkey

CKPT_GLOB = "/kaggle/input/datasets/yousefr/ip-dpt/ip_dpt-large*.safetensors"
CUES, CORE_MS, PROP_MS = 3.2, 31.5, 0.9          # Table 1 (DPT-Large)
CMAP = "inferno"

def _raw(p): return "_raw_" in p

@torch.no_grad()
def rollout(model, cache, tau, cap, fixed_k=None, dither_p=None, seed=0):
    """One arm on the cached clip. Exactly one of (tau,cap) / fixed_k / dither_p."""
    teachers, flows, confs, zs = (cache["teachers"], cache["flows"],
                                  cache["confs"], cache["zs"])
    B, Tn = cache["f"].shape[:2]; S, dev = model.size, cache["f"].device
    rng = random.Random(seed)
    g_ref = acc_flow = acc_drift = None
    gap = 0; outs, flags = [], []
    for t in range(Tn):
        teacher = get_teacher(cache, t)
        if g_ref is None:
            refresh = True
        elif fixed_k is not None:
            refresh = gap >= fixed_k - 1
        elif dither_p is not None:
            refresh = rng.random() < dither_p
        else:
            r = float(model.gate(model.gate_in(zs[t], flows[t], acc_flow,
                                               confs[t], acc_drift)).view(-1)[0])
            refresh = r > tau or gap >= cap - 1
        if refresh:
            g = teacher; g_ref = teacher
            acc_flow = torch.zeros(B, 2, S, S, device=dev)
            acc_drift = torch.zeros(B, device=dev); gap = 0
        else:
            hard_acc = acc_flow + flows[t]
            anchor = model.warp(g_ref, hard_acc)
            delta, M = model.updater(zs[t], anchor)
            g = anchor + M * delta
            acc_flow = hard_acc
            acc_drift = acc_drift + (M * delta).abs().mean((1, 2, 3)) / model.drift_scale
            gap += 1
        outs.append(g[0, 0].float().cpu().numpy()); flags.append(refresh)
    return np.stack(outs), np.array(flags)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="breakdance")
    ap.add_argument("--tau", type=float, default=0.55)
    ap.add_argument("--gap", type=int, default=4)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--grid", action="store_true", help="budget/quality grid, no render")
    args = ap.parse_args()
    dev = torch.device("cuda")
    ck = args.ckpt or sorted(glob.glob(CKPT_GLOB))[0]
    print("checkpoint:", ck)
    core_fn, state_ch, size, _ = T.load_core("dpt-large", device=dev)
    model = StreamingNet(core_fn, state_ch, size, up_base=64).to(dev).eval()
    sd = {k: v for k, v in load_file(ck).items() if not k.endswith("base_grid")}
    model.load_state_dict(sd, strict=False)

    val = HFStreamingVideos("emirkisa/DAVIS-2017-480p-mp4", mode="paths",
                            size=512, max_frames=None, augment=False,
                            token=os.environ.get("HF_TOKEN", ""),
                            rank=0, world=1, filter_fn=_raw)
    loader = torch.utils.data.DataLoader(val, batch_size=1, num_workers=0)
    frames = vn = None
    for path, img in loader:
        name = vkey(path[0] if isinstance(path, (list, tuple)) else path)
        if args.video in name:
            vn, frames = name, T.normalized_float(img.to(dev)); break
    assert frames is not None, f"clip '{args.video}' not found"

    cache = build_cache(model, frames, cpu_teachers=False)
    full = np.stack([get_teacher(cache, t)[0, 0].float().cpu().numpy()
                     for t in range(cache["f"].shape[1])])
    Tn = len(full)

    # ---- (1) AdaptiveIP FIRST: its rate sets the budget for the baselines ----
    ad, flags = rollout(model, cache, args.tau, args.gap)
    rate = float(flags.mean())
    k = max(2, int(round(1 / max(rate, 1e-9))))

    if args.grid:
        print(f"\n[{vn}] budget/quality grid (tau={args.tau}, G={args.gap}):")
        print(f"  AdaptiveIP            : {100*rate:5.1f}% calls, MSE "
              f"{np.mean((ad - full) ** 2):.4f}   <- sets the budget")
        for kk in (2, 3, 4, 6, 8):
            g, _ = rollout(model, cache, None, None, fixed_k=kk)
            gd, _ = rollout(model, cache, None, None, dither_p=1.0/kk, seed=kk)
            print(f"  fixed every-{kk} / dither {100/kk:.0f}%: MSE "
                  f"{np.mean((g - full) ** 2):.4f} / {np.mean((gd - full) ** 2):.4f}")
        return

    # ---- (2) matched-budget baselines -> the final answer ----
    fx, _ = rollout(model, cache, None, None, fixed_k=k)
    dt, _ = rollout(model, cache, None, None, dither_p=rate, seed=0)
    mse    = float(np.mean((ad - full) ** 2))
    mse_fx = float(np.mean((fx - full) ** 2))
    mse_dt = float(np.mean((dt - full) ** 2))
    fps = 1000.0 / (CUES + rate * CORE_MS + (1 - rate) * PROP_MS)
    print(f"\n[{vn}] tau={args.tau}  G={args.gap}")
    print(f"  AdaptiveIP FIRST       : {int(flags.sum())}/{Tn} core calls "
          f"({100*rate:.0f}%), MSE vs full {mse:.4f}")
    print(f"  fixed every-{k} (matched) : MSE {mse_fx:.4f}")
    print(f"  dither {100*rate:.0f}% (matched): MSE {mse_dt:.4f}")
    print(f"  wall-clock            : ~{fps:.0f} FPS vs {1000/CORE_MS:.0f} FPS full")

    # ---- render: input | fixed | dither | AdaptiveIP | full | error ----
    cm = plt.get_cmap(CMAP)
    vmin, vmax = np.percentile(full, [2, 98])
    def colorize(x):
        return cm(np.clip((x - vmin) / max(vmax - vmin, 1e-6), 0, 1))[..., :3]
    err = np.abs(ad - full)
    escale = max(np.percentile(err, 98), 1e-6)
    errs = np.clip(np.sqrt(err / escale), 0, 1)

    writer = imageio.get_writer(f"demo_{vn}.mp4", fps=args.fps, macro_block_size=1)
    run = 0
    for t in range(Tn):
        run += int(flags[t])
        inp = np.clip(cache["f"][0, t].float().cpu().numpy().transpose(1, 2, 0), 0, 1)
        row = np.concatenate(
            [inp, colorize(fx[t]), colorize(dt[t]), colorize(ad[t]),
             colorize(full[t]), cm(errs[t])[..., :3]], axis=1)
        rib = np.full((12, row.shape[1], 3), 0.85)
        for j in range(t + 1):
            a = int(j * row.shape[1] / Tn); b = int((j + 1) * row.shape[1] / Tn)
            rib[:, a:b] = (0.0, 0.62, 0.36) if flags[j] else (0.72, 0.72, 0.72)
        fig = plt.figure(figsize=(23.0, 3.9), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
        ax.imshow(np.vstack([row, rib]), interpolation="nearest")
        for j, lab in enumerate(["input", f"fixed every-{k}",
                                 f"dither {100*rate:.0f}%",
                                 f"AdaptiveIP (tau={args.tau})",
                                 "full compute", "|AdaptiveIP - full|"]):
            ax.text(j * size + size / 2, 16, lab, color="w", fontsize=8,
                    ha="center", transform=ax.transData,
                    bbox=dict(fc="black", alpha=.55, ec="none", pad=1.5))
        bb = dict(fc="black", alpha=.55, ec="none", pad=2)
        ax.text(.002, .96, f"frame {t+1}/{Tn}", color="w", fontsize=9,
                transform=ax.transAxes, va="top", bbox=bb)
        ax.text(.998, .96,
                f"{'I-FRAME (core call)' if flags[t] else 'P-frame (propagate)'}"
                f"  |  core calls so far {100*run/(t+1):.0f}%",
                color="w", fontsize=9, ha="right", va="top",
                transform=ax.transAxes, bbox=bb)
        fig.canvas.draw()
        writer.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
        plt.close(fig)
    writer.close()

    idx = np.linspace(0, Tn - 1, min(6, Tn)).astype(int)
    fig, axes = plt.subplots(6, len(idx), figsize=(2.1 * len(idx), 8.6))
    rowsf = [("input", lambda i: np.clip(
                  cache["f"][0, i].float().cpu().numpy().transpose(1, 2, 0), 0, 1)),
             (f"fixed every-{k}", lambda i: colorize(fx[i])),
             (f"dither {100*rate:.0f}%", lambda i: colorize(dt[i])),
             ("AdaptiveIP", lambda i: colorize(ad[i])),
             ("full compute", lambda i: colorize(full[i])),
             ("|error|", lambda i: cm(errs[i])[..., :3])]
    for r, (name, fn) in enumerate(rowsf):
        for c, i in enumerate(idx):
            a = axes[r, c] if len(idx) > 1 else axes[r]
            a.imshow(fn(int(i))); a.set_xticks([]); a.set_yticks([])
            if c == 0: a.set_ylabel(name, fontsize=8)
            if r == 0: a.set_title("I" if flags[i] else "P", fontsize=8)
    fig.tight_layout(); fig.savefig(f"demo_{vn}_strip.png", dpi=200, bbox_inches="tight")
    print(f"saved demo_{vn}.mp4, demo_{vn}_strip.png")
    print(f"README caption: '{vn} @ tau={args.tau}: AdaptiveIP {100*rate:.0f}% calls, "
          f"MSE {mse:.3f} | fixed every-{k}: {mse_fx:.3f} | dither: {mse_dt:.3f} | "
          f"~{fps:.0f} vs {1000/CORE_MS:.0f} FPS full'")

if __name__ == "__main__":
    main()