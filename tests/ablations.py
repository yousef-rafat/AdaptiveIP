"""
  python ablations.py --ngpus 2                    # DPT, 30 videos x 3 seeds (~1 h)
  python ablations.py --core b5 --ngpus 2 --ckpts "<path>/ip_segformer-b5*.safetensors"""
import os, glob, math, csv, random, argparse
import numpy as np, pandas as pd
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
from safetensors.torch import load_file
import train as T
from model import StreamingNet, block_flow
from dataset_synth import HFStreamingVideos

def _is_raw(p):
    return "_raw_" in p

BASE = "/kaggle/input/datasets/yousefr/final-results-for-adaptiveip"
TAUS   = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
CAPS   = [2, 8, 16, float("inf")]          # G=4 is the 'full' reference row
PRICES = np.geomspace(0.02, 24.0, 12)
CUE_SLICES = {"z": slice(0,3), "flow": slice(3,5), "accflow": slice(5,6),
              "conf": slice(6,7), "drift": slice(7,8)}
CORES = {
  "dpt": dict(load="dpt-large",
              ckpts="/kaggle/input/datasets/yousefr/ip-dpt/ip_dpt-large*.safetensors",
              fixed=["final_dpt_large_results.csv", "final_dpt_large_results_2.csv",
                     "final_dpt_large_results_3.csv", "dither_only_results.csv",
                     "dither_only_results_missing.csv"],
              cpu_teachers=False),
  "b5":  dict(load="segformer-b5",
              ckpts="/kaggle/input/datasets/yousefr/ip-dpt/ip_segformer-b5*.safetensors",
              fixed=["davis_seg_b5_results.csv"],
              cpu_teachers=True),
}

def fixed_envelope(core):
    parts = []
    for f in CORES[core]["fixed"]:
        p = f"{BASE}/{f}"
        if os.path.exists(p):
            d = pd.read_csv(p); d = d[d["mode"] == "fixed"]
            d["budget"] = d["refresh_rate"] * 100
            parts.append(d[["setting", "budget", "mse_vs_full_compute"]])
    fx = pd.concat(parts).groupby("setting").agg(
        b=("budget", "mean"), m=("mse_vs_full_compute", "mean"))
    pts = fx.groupby("b")["m"].min().sort_index()
    xs = np.append(pts.index.to_numpy(float), 100.0)
    ys = np.minimum.accumulate(np.append(pts.to_numpy(float), 0.0))
    return xs, ys

@torch.no_grad()
def build_cache(model, frames, cpu_teachers):
    B, Tv, C, H, W = frames.shape; S = model.size
    f = model.resize(frames.reshape(B * Tv, C, H, W)).view(B, Tv, C, S, S)
    teachers = []
    for i in range(0, Tv, 4):
        th = model.run_core(f[:, i:i + 4].reshape(-1, C, S, S))
        for j in range(th.shape[0]):
            t1 = th[j:j + 1]
            teachers.append(t1.half().cpu() if cpu_teachers else t1.float())
    flows, confs, zs = [None], [None], [f[:, 0]]
    for t in range(1, Tv):
        fl, cf = block_flow(f[:, t - 1], f[:, t])
        flows.append(fl); confs.append(cf); zs.append((f[:, t] - f[:, t - 1]).abs())
    return {"f": f, "teachers": teachers, "flows": flows, "confs": confs,
            "zs": zs, "dev": f.device}

def get_teacher(cache, t):
    th = cache["teachers"][t]
    return th.to(cache["dev"], non_blocking=True).float() \
        if th.device.type == "cpu" else th

@torch.no_grad()
def replay(model, cache, *, policy="gate", tau=0.5, cap=4, zero=(),
           prop="full", price=None, rng=None):
    B, Tn = cache["f"].shape[:2]; S, dev = model.size, cache["f"].device
    g_ref = acc_flow = acc_drift = None
    gap = 0; se = 0.0; n = 0; n_ref = 0
    for t in range(Tn):
        teacher = get_teacher(cache, t)
        if g_ref is None:
            g, refresh = teacher, True; n_ref += 1
            g_ref = teacher
            acc_flow = torch.zeros(B, 2, S, S, device=dev)
            acc_drift = torch.zeros(B, device=dev)
        else:
            if policy == "random":
                r = rng.random()                       # stable str-seeded RNG
            else:
                gi = model.gate_in(cache["zs"][t], cache["flows"][t], acc_flow,
                                   cache["confs"][t], acc_drift)
                for c in zero:
                    gi[:, CUE_SLICES[c]] = 0.0
                r = float(model.gate(gi).view(-1)[0])
            if prop == "copy":
                g_prop, d_step = g_ref, torch.zeros(B, device=dev)
            else:
                hard_acc = acc_flow + cache["flows"][t]
                anchor = g_ref if prop == "no_warp" else model.warp(g_ref, hard_acc)
                delta, M = model.updater(cache["zs"][t], anchor)
                g_prop = {"warp_only": anchor,
                          "no_mask": anchor + delta}.get(prop, anchor + M * delta)
                d_step = (M * delta).detach().abs().mean((1, 2, 3)) / model.drift_scale
            scale2 = teacher.std().clamp_min(1e-3) ** 2
            e_t = float((F.mse_loss(g_prop, teacher) / scale2).clamp(max=300.0))
            refresh = (e_t > price if policy == "oracle" else r > tau) or gap >= cap - 1
            if refresh:
                g = teacher; g_ref = teacher; n_ref += 1
                acc_flow = torch.zeros(B, 2, S, S, device=dev)
                acc_drift = torch.zeros(B, device=dev)
            else:
                g = g_prop
                acc_flow = acc_flow + cache["flows"][t]
                acc_drift = acc_drift + d_step
        gap = 0 if refresh else gap + 1
        se += F.mse_loss(g, teacher, reduction="sum").item(); n += g.numel()
    return se / n, n_ref / Tn

def worker(rank, args, world):
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank); torch.manual_seed(0)
    cfg = CORES[args.core]
    core_fn, state_ch, size, _ = T.load_core(cfg["load"], device=dev)
    model = StreamingNet(core_fn, state_ch, size, tau=0.5, up_base=64).to(dev).eval()
    ckpts = sorted(glob.glob(args.ckpts or cfg["ckpts"], recursive=True))
    if not ckpts:
        raise SystemExit(f"[gpu{rank}] no checkpoints match "
                         f"{args.ckpts or cfg['ckpts']} -- pass --ckpts")
    ckpts = ckpts[: args.seeds] if args.seeds > 0 else ckpts
    val = HFStreamingVideos("emirkisa/DAVIS-2017-480p-mp4", mode="paths", size=512,
                            max_frames=args.max_frames, augment=False,
                            token=os.environ.get("HF_TOKEN", ""),
                            rank=rank, world=world, filter_fn=_is_raw)
    loader = torch.utils.data.DataLoader(val, batch_size=1, num_workers=0,
                                         pin_memory=True)
    limit = math.ceil(args.videos / world)
    rows, done, first = [], 0, True
    for path, img in loader:
        if done >= limit: break
        vn = os.path.basename(str(path[0] if isinstance(path, (list, tuple))
                                   else path)).rsplit(".", 1)[0]
        frames = T.normalized_float(img.to(dev))
        cache = build_cache(model, frames, cfg["cpu_teachers"])
        for si, ck in enumerate(ckpts):
            sd = {k: v for k, v in load_file(ck).items() if not k.endswith("base_grid")}
            missing, unexpected = model.load_state_dict(sd, strict=False)
            assert not unexpected and set(missing) <= {"base_grid"}
            if first and si == 0:                      # validity check #1
                mt, _ = T.hard_eval_video(model, frames, tau=0.5, max_gap=4,
                                          chunk=2 if state_ch > 8 else 4)
                rp = replay(model, cache, tau=0.5, cap=4)
                rel = abs(rp[0] - mt) / max(mt, 1e-9)
                print(f"[gpu{rank} fidelity] replay {rp[0]:.4f} vs hard-eval "
                      f"{mt:.4f} ({100*rel:.2f}%){'  WARNING >5%' if rel > .05 else ''}",
                      flush=True)

            def run(family, variant, setting, **kw):
                m, r = replay(model, cache, **kw)
                rows.append((si, vn, family, variant, setting, m, r))

            for tau in TAUS:
                run("gate", "full", f"tau={tau}", tau=tau, cap=4)
                for z_, nm in [(("flow", "accflow"), "no_flow"),
                               (("drift",), "no_drift"), (("conf",), "no_conf")]:
                    run("gate", nm, f"tau={tau}", tau=tau, cap=4, zero=z_)
                run("gate", "random", f"tau={tau}", policy="random", tau=tau,
                    cap=4, rng=random.Random(f"{si}|{vn}|{tau}"))
            for p in PRICES:
                run("gate", "oracle", f"price={p:.3f}", policy="oracle",
                    price=float(p), cap=4)
            for tau in TAUS:
                for nm in ["warp_only", "no_warp", "no_mask", "copy"]:
                    run("prop", nm, f"tau={tau}", tau=tau, cap=4, prop=nm)
            for cap in CAPS:
                for tau in TAUS:
                    run("cap", f"G={cap}", f"tau={tau}", tau=tau, cap=cap)
        first = False
        done += 1
        print(f"[gpu{rank}] ({done}/{limit}) {vn}", flush=True)
        del cache, frames; torch.cuda.empty_cache()
    out = f"ablations_{args.core}_gpu{rank}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "video", "family", "variant", "setting", "mse", "rate"])
        w.writerows(rows)
    print(f"[gpu{rank}] wrote {out} ({len(rows)} rows)", flush=True)

def fmt(m, s):
    return f"{m:.2f}" if not np.isfinite(s) else f"{m:.2f}±{s:.2f}"

def analyze(core):
    ex, ys = fixed_envelope(core)
    dfs = [pd.read_csv(f"ablations_{core}_gpu{r}.csv")
           for r in range(torch.cuda.device_count())
           if os.path.exists(f"ablations_{core}_gpu{r}.csv")]
    df = pd.concat(dfs).drop_duplicates(["seed", "video", "family",
                                         "variant", "setting"])
    df["ratio"] = np.where((df.rate >= ex[0]) & (df.rate <= 100.0),
                           np.interp(df.rate, ex, ys) / df.mse, np.nan)
    REF = {("prop", "full"): ("gate", "full"), ("cap", "G=4"): ("gate", "full")}
    print(f"\n===== ablations: {core} =====")
    print(f"{'variant':22s} {'frontier med':>14s} {'tau=.5 med':>12s} {'wins@.5':>8s}")
    for fam, order in [("gate", ["oracle", "random", "no_flow", "no_drift",
                                 "no_conf", "full"]),
                       ("prop", ["copy", "warp_only", "no_warp", "no_mask", "full"]),
                       ("cap", [f"G={c}" for c in CAPS] + ["G=4"])]:
        print(f"-- {fam} --")
        for v in order:
            fam_v, var_v = REF.get((fam, v), (fam, v))
            sub = df[(df.family == fam_v) & (df.variant == var_v)]
            if not len(sub): continue
            per = []
            for (s, vid), g in sub.groupby(["seed", "video"]):
                h = g[g.setting == "tau=0.5"]
                per.append((s, vid, np.nanmax(g.ratio.values),
                            h.ratio.iloc[0] if len(h) else np.nan))
            p = pd.DataFrame(per, columns=["s", "v", "best", "h"])
            agg = p.groupby("s").agg(f=("best", "median"), h=("h", "median"),
                                     w=("h", lambda x: int((x >= 1).sum())))
            wins = "  --  " if not np.isfinite(agg.w.mean()) else \
                f"{agg.w.mean():4.0f}/{p.v.nunique()}"
            print(f"{v:22s} {fmt(agg.f.mean(), agg.f.std()):>14s} "
                  f"{fmt(agg.h.mean(), agg.h.std()):>12s} {wins:>8s}")
    print("\n[checks] random ~ 1.0 (dither sanity) | 'full' frontier ~ "
          "Table 2's value | fidelity lines above < 5%")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default="dpt", choices=["dpt", "b5"])
    ap.add_argument("--videos", type=int, default=30)
    ap.add_argument("--seeds", type=int, default=99)
    ap.add_argument("--ngpus", type=int, default=min(2, torch.cuda.device_count()))
    ap.add_argument("--ckpts", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.videos, args.seeds = 6, 1
    world = max(1, min(args.ngpus, torch.cuda.device_count()))
    if world > 1:
        mp.spawn(worker, args=(args, world), nprocs=world, join=True)
    else:
        worker(0, args, 1)
    analyze(args.core)

if __name__ == "__main__":
    main()