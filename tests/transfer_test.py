# transfer_test.py zero-shot transfer: DPT-trained wrapper -> new teacher for DA3.
# Outputs: transfer_test.csv (benchmark format + core/seed cols), transfer_summary.csv
# Smoke test: python transfer_test.py --videos 6
# Full:       python transfer_test.py
# + control:  python transfer_test.py --cores da3,dpt

import os, glob, math, csv, random, argparse
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import train as T
from model import StreamingNet, block_flow
from dataset_synth import HFStreamingVideos

TAUS     = [0.45, 0.5, 0.55, 0.6]
FIXED_K  = [2, 3, 4, 6, 8]
DITHER_P = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
ORACLE_P = np.geomspace(0.02, 24.0, 18).tolist()   # dense -> oracle curve interpolable
MAX_GAP  = 4


def pol_fixed(k):            return lambda g, r, e: g >= k - 1        # matches hard_eval interval
def pol_learned(tau):        return lambda g, r, e: r > tau
def pol_hybrid(tau, mg=MAX_GAP): return lambda g, r, e: r > tau or g >= mg - 1
def pol_dither(p, rng):      return lambda g, r, e: rng.random() < p
def pol_oracle(p, mg=MAX_GAP):   return lambda g, r, e: e > p or g >= mg - 1

@torch.no_grad()
def replay(model, cache, policy):
    """Sequential rollout under policy(gap, r, e_t); mirrors model.step() exactly."""
    teachers, flows, confs, zs = cache["teachers"], cache["flows"], cache["confs"], cache["zs"]
    B, Tn = cache["f"].shape[:2]; S, dev = model.size, cache["f"].device
    g_ref = acc_flow = acc_drift = None
    gap = 0; se = 0.0; n = 0; n_ref = 0
    for t in range(Tn):
        teacher = teachers[:, t]
        if g_ref is None:
            refresh = True; g = teacher; n_ref += 1
            g_ref = teacher
            acc_flow = torch.zeros(B, 2, S, S, device=dev)
            acc_drift = torch.zeros(B, device=dev)
        else:
            r = float(model.gate(model.gate_in(zs[t], flows[t], acc_flow, confs[t],
                                                acc_drift)).view(-1)[0])
            hard_acc = acc_flow + flows[t]
            g_anchor = model.warp(g_ref, hard_acc)
            delta, M = model.updater(zs[t], g_anchor)
            prop = g_anchor + M * delta
            scale2 = teacher.std().clamp_min(1e-3) ** 2          # = training-time label
            e_t = float((F.mse_loss(prop, teacher) / scale2).clamp(max=300.0))
            refresh = bool(policy(gap, r, e_t))
            if refresh:
                g = teacher; g_ref = teacher; n_ref += 1
                acc_flow = torch.zeros_like(hard_acc); acc_drift = torch.zeros_like(acc_drift)
            else:
                g = prop; acc_flow = hard_acc
                acc_drift = acc_drift + (M * delta).detach().abs().mean((1, 2, 3)) / model.drift_scale
        gap = 0 if refresh else gap + 1
        se += F.mse_loss(g, teacher, reduction="sum").item(); n += g.numel()
    return dict(mse=se / n, rate=n_ref / Tn)

@torch.no_grad()
def build_cache(model, frames):
    """Per-video caches shared across seeds (teachers depend only on the core)."""
    B, Tv, C, H, W = frames.shape; S = model.size
    f = model.resize(frames.reshape(B * Tv, C, H, W)).view(B, Tv, C, S, S)
    teachers = torch.cat([model.run_core(f[:, i:i + 4].reshape(-1, C, S, S))
                          for i in range(0, Tv, 4)], 0).view(B, Tv, model.state_ch, S, S)
    flows, confs, zs = [None], [None], [f[:, 0]]
    for t in range(1, Tv):
        fl, cf = block_flow(f[:, t - 1], f[:, t])
        flows.append(fl); confs.append(cf); zs.append((f[:, t] - f[:, t - 1]).abs())
    return {"f": f, "teachers": teachers, "flows": flows, "confs": confs, "zs": zs}

def make_curve(pts):
    """running-min envelope: best MSE achievable with refresh-rate <= x (main-paper protocol)."""
    if len(pts) < 2: return (None, None)
    d = {}
    for x, y in pts:
        k = round(float(x), 4); d[k] = min(float(y), d.get(k, float("inf")))
    xs = sorted(d)
    return np.array(xs), np.minimum.accumulate(np.array([d[k] for k in xs]))

def interp_curve(curve, x):
    xs, ys = curve
    if xs is None or x < xs[0] - 1e-9 or x > xs[-1] + 1e-9: return float("nan")
    return float(np.interp(x, xs, ys))

def vname(path):
    s = str(path[0] if isinstance(path, (list, tuple)) else path)
    return os.path.basename(s).rsplit(".", 1)[0]

RHO = {("da3", 0): 0.42, ("da3", 1): 0.41, ("da3", 2): 0.36}   # from the run log

def analyze(core, store):
    videos = sorted({vn for (_, _, vn) in store})
    seeds = sorted({s for (c, s, _) in store if c == core})
    print(f"\n===== {core} | corrected (rho from run log) =====")
    print(f"{'seed':>4} {'rho':>5} {'med@.5':>7} {'win@.5':>8} {'orc@.5':>7} {'frontier':>8} {'no-cap':>7}")
    per = []
    for si in seeds:
        ratios = {t: [] for t in TAUS}; oe = []; front = []; nocap = []; pv05 = {}
        for vn in videos:
            sv = store.get((core, si, vn))
            if sv is None or f"tau=0.45|max_gap={MAX_GAP}" not in sv: continue
            fc = make_curve([(r, m) for s, (m, r) in sv.items() if s.startswith(("every=", "dither="))])
            oc = make_curve([(r, m) for s, (m, r) in sv.items() if s.startswith("price=")])
            best = float("-inf")
            for t in TAUS:
                m, r = sv[f"tau={t}|max_gap={MAX_GAP}"]
                fv = interp_curve(fc, r)
                if math.isfinite(fv) and m > 0:
                    ratios[t].append(fv / m); best = max(best, fv / m)
                    if t == 0.5: pv05[vn] = fv / m
                if t == 0.5:
                    ov = interp_curve(oc, r)
                    if math.isfinite(ov) and ov > 0 and m > 0: oe.append(m / ov)
            if math.isfinite(best): front.append(best)
            if "tau=0.5" in sv:
                m, r = sv["tau=0.5"]; fv = interp_curve(fc, r)
                if math.isfinite(fv) and m > 0: nocap.append(fv / m)
        row = {"seed": si, "rho": RHO.get((core, si), float("nan")),
               "med": float(np.median(ratios[0.5])) if ratios[0.5] else float("nan"),
               "win": f"{sum(x >= 1 for x in ratios[0.5])}/{len(ratios[0.5])}",
               "orc": float(np.median(oe)) if oe else float("nan"),
               "front": float(np.median(front)) if front else float("nan"),
               "nocap": float(np.median(nocap)) if nocap else float("nan")}
        per.append(row)
        print(f"{si:>4} {row['rho']:+.2f} {row['med']:>7.2f} {row['win']:>8} "
              f"{row['orc']:>7.2f} {row['front']:>8.2f} {row['nocap']:>7.2f}")
        pv = sorted(pv05.items(), key=lambda kv: kv[1])
        print("      worst@.5: " + ", ".join(f"{k} {v:.2f}" for k, v in pv[:4]))
        print("      best@.5:  " + ", ".join(f"{k} {v:.2f}" for k, v in pv[-4:]))
    ms = lambda k: (lambda v: f"{np.nanmean(v):.2f}±{np.nanstd(v):.2f}")(
        np.array([r[k] for r in per], float))
    print(f"mean±sd: med@.5 {ms('med')} | orc@.5 {ms('orc')} | frontier {ms('front')}")
    return per

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", default="da3", help="da3 | dpt | da3,dpt (native control)")
    ap.add_argument("--ckpts", default="/kaggle/input/datasets/yousefr/ip-dpt/ip_dpt-large*.safetensors")
    ap.add_argument("--videos", type=int, default=30)
    ap.add_argument("--out", default="transfer_test.csv")
    args = ap.parse_args()

    dev = torch.device("cuda"); torch.manual_seed(1234)
    ckpts = sorted(glob.glob(args.ckpts))
    assert ckpts, f"no checkpoints match {args.ckpts}"
    print(f"[setup] seeds = {[os.path.basename(c) for c in ckpts]}")
    print("[setup] NOTE: each file must be a distinct TRAINING seed, not epoch checkpoints "
          "of one run — otherwise report single-seed.")

    val = HFStreamingVideos("emirkisa/DAVIS-2017-480p-mp4", mode="paths", size=512,
                            max_frames=None, augment=False,
                            token=os.environ.get("HF_TOKEN", ""),
                            rank=0, world=1, filter_fn=lambda p: "_raw_" in p)
    loader = torch.utils.data.DataLoader(val, batch_size=1, num_workers=2, pin_memory=True)

    rows, store, allps = [], {}, {}
    for core in args.cores.split(","):
        if core == "da3":
            T.MODELS["da3-xfer"] = ("depth-anything/DA3METRIC-LARGE", "da3", 504)
            core_fn, state_ch, size, _ = T.load_core("da3-xfer", device=dev)
        else:
            core_fn, state_ch, size, _ = T.load_core("dpt-large", device=dev)
        def core_wrapped(x):
            d = core_fn(x)
            return d if d.shape[-2:] == (size, size) else F.interpolate(
                d.float(), size=(size, size), mode="bilinear", align_corners=False)
        model = StreamingNet(core_wrapped, state_ch, size, tau=0.5, up_base=64).to(dev).eval()

        n_done = 0
        for vi, (path, img) in enumerate(loader):
            if n_done >= args.videos: break
            vn = vname(path)
            frames = T.normalized_float(img.to(dev, non_blocking=True))
            cache = build_cache(model, frames)          # once per video, shared by seeds
            for si, ck in enumerate(ckpts):
                sd = {k: v for k, v in load_file(ck).items() if not k.endswith("base_grid")}
                missing, unexpected = model.load_state_dict(sd, strict=False)
                assert not unexpected and set(missing) <= {"base_grid"}, \
                    f"checkpoint mismatch: {missing} / {unexpected}"

                if vi == 0 and si == 0:                 # replay must equal the true path
                    mt, rr = T.hard_eval_video(model, frames, tau=0.5, max_gap=MAX_GAP, chunk=4)
                    rp = replay(model, cache, pol_hybrid(0.5))
                    rel = abs(rp["mse"] - mt) / max(mt, 1e-9)
                    print(f"[fidelity:{core}] replay {rp['mse']:.4f} vs hard-eval {mt:.4f} "
                          f"| rel diff {100*rel:.2f}% | rates {rp['rate']:.3f}/{rr:.3f}")
                    if rel > 0.05:
                        print(f"[fidelity:{core}] WARNING >5% — fix before trusting anything below")

                sv = store.setdefault((core, si, vn), {})
                def run(policy, mode, setting):
                    o = replay(model, cache, policy)
                    sv[setting] = (o["mse"], o["rate"])
                    rows.append((core, si, mode, setting, vn, o["mse"], o["rate"]))
                    return o
                for k in FIXED_K:              run(pol_fixed(k), "fixed", f"every={k}")
                for p in DITHER_P:
                    rng = random.Random((vi * 977 + si * 131 + int(p * 100)) % 2**31)
                    run(pol_dither(p, rng), "fixed", f"dither={p}")
                for tau in TAUS:               run(pol_learned(tau), "learned", f"tau={tau}")
                for tau in TAUS:
                    run(pol_hybrid(tau), "hybrid", f"tau={tau}|max_gap={MAX_GAP}")
                for p in ORACLE_P:             run(pol_oracle(p), "oracle", f"price={p:.4f}")
            n_done += 1
            h = store[(core, 0, vn)][f"tau=0.5|max_gap={MAX_GAP}"]
            print(f"[{core}] ({n_done}/{args.videos}) {vn}: tau.5 refresh {h[1]:.2f} | mse {h[0]:.4f}")
            del cache, frames; torch.cuda.empty_cache()
        allps[core] = analyze(core, store)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["core", "seed", "mode", "setting", "filename",
                    "mse_vs_full_compute", "refresh_rate"])
        w.writerows(rows)
    with open("transfer_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["core", "seed", "rho", "med_ratio_tau.5", "win", "oracle_eff_tau.5",
                    "frontier_med", "nocap_tau.5"])
        for c, ps in allps.items():
            for s in ps:
                w.writerow([c, s["seed"], f"{s['rho']:+.3f}", f"{s['med']:.3f}", s["win"],
                            f"{s['orc']:.3f}", f"{s['front']:.3f}", f"{s['nocap']:.3f}"])
    print(f"[done] wrote {args.out}, transfer_summary.csv")



if __name__ == "__main__":
    main()
