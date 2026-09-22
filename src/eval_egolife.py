%%writefile eval_egolife.py
"""
2-GPU EgoLife eval for SegFormer-B5 -- v4 (fixed + fast).

v3 bug: compute_full() returns a LIST of chunks (OOM fix), but callers still
tensor-index it -> TypeError. Fixing that alone re-arms: (a) host RAM
(2 workers x ~18GB refs -> OOM on two T=150 videos), (b) ~680GB/video of PCIe
re-pulls. v4 replaces the cache with a windowed engine:

  - teacher runs ONCE per video -> WIN-frame fp16 windows on GPU;
  - all ~40 settings run through each window as checkpointed state machines
    (g_ref checkpointed to CPU per setting; small state kept as GPU tensor
    REFERENCES -- step() rebinds, never mutates in place, so references are
    exact snapshots);
  - per setting, the sequence of model.step() calls is IDENTICAL to the naive
    sequential rollout. `--verify` checks engine == naive bit-for-bit.

RAM: ~10GB/worker regardless of T. Speed: teacher 1x, ~50-100GB PCIe/video,
no per-frame .item() syncs, hf_transfer downloads, incremental CSV writes.

Run:  python eval_egolife.py            (full run)
      python eval_egolife.py --verify   (exactness check on video 1, then exit)
"""
import os
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
try:
    import hf_transfer  # noqa: F401  (pip install hf_transfer for fast downloads)
except Exception:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import gc, csv, re, sys, time, zlib, argparse, traceback
from collections import Counter, defaultdict
import numpy as np
import torch
import torch.multiprocessing as mp
import pandas as pd
from safetensors.torch import load_file
from huggingface_hub import HfApi, hf_hub_download
from decord import VideoReader

from dataset_synth import _mp4_clip
from model import StreamingNet, block_flow
from train import load_core, normalized_float

# ---------------- config ----------------
REPO        = "lmms-lab/EgoLife"
CORE_BS     = 4        # teacher batch (B5@640^2 is heavy; 4 is known-safe)
WIN         = 16       # engine window in frames (fp16 GPU, ~2GB at 150ch/640^2)
MAX_FRAMES  = 150
TAUS        = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
INTERVALS   = [2, 3, 4, 6, 8]
DITHER      = [0.60, 0.66, 0.75, 0.85, 0.95]
DITH_PHASES = [0.0, 0.5]
HYBRID_GAPS = [4, 8]
MAX_VIDEOS  = 30
MIN_GROUPS  = 8
PER_GROUP_CAP = 5
MODEL_NAME  = "segformer-b5"
CKPT   = "/kaggle/input/datasets/yousefr/ip-dpt/ip_segformer-b5 (1).safetensors"
OUT_CSV = "egolife_results.csv"
TOKEN  = os.environ.get("HF_TOKEN", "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")
assert WIN % CORE_BS == 0

GRP_RE = re.compile(r"(DAY\d+)_(A\d+)_([A-Z]+)")

def group_key(path):
    m = GRP_RE.search(str(path))
    return "_".join(m.groups()) if m else "UNKNOWN"

def video_of(fn):
    m = re.search(r"\('([^']+)'", str(fn))
    s = m.group(1) if m else str(fn)
    return s.split("/")[-1].replace(".mp4", "")

def dither_flags(T, budget, phase=0.0):
    flags = np.zeros(T, bool)
    ph = phase
    for t in range(T):
        ph += budget
        if ph >= 1.0:
            flags[t] = True
            ph -= 1.0
    flags[0] = True
    return flags

def build_plan():
    api = HfApi()
    tree = api.list_repo_tree(REPO, recursive=True, repo_type="dataset")
    files = sorted(f.path for f in tree if f.path.endswith(".mp4"))
    print(f"[plan] repo lists {len(files)} mp4 files (metadata only)", flush=True)
    by_group = defaultdict(list)
    for p in files:
        by_group[group_key(p)].append(p)
    keys = sorted(by_group)
    plan = []
    while len(plan) < MAX_VIDEOS and any(by_group[k] for k in keys):
        for k in keys:
            if len(plan) >= MAX_VIDEOS:
                break
            if by_group[k]:
                plan.append(by_group[k].pop(0))
    counts = Counter(group_key(p) for p in plan)
    if len(counts) < MIN_GROUPS:
        print(f"[WARN] DIVERSITY NOT MET: {len(counts)} groups (< {MIN_GROUPS}).", flush=True)
    print(f"[plan] {len(plan)} videos from {len(counts)} groups: "
          f"{dict(counts.most_common())}", flush=True)
    return plan

def load_one(repo_path):
    local = hf_hub_download(repo_id=REPO, filename=repo_path,
                            repo_type="dataset", token=TOKEN)
    np.random.seed(zlib.crc32(repo_path.encode()) % 2**32)
    vr = VideoReader(local)
    clip = torch.as_tensor(np.asarray(_mp4_clip(vr, size=512,
                                                max_frames=MAX_FRAMES, augment=False)))
    if clip.ndim == 4:
        if clip.shape[-1] in (1, 3) and clip.shape[1] not in (1, 3):   # (T,H,W,C)
            clip = clip.permute(0, 3, 1, 2)
        elif clip.shape[1] not in (1, 3):
            raise ValueError(f"unexpected clip shape {tuple(clip.shape)}")
    elif clip.ndim == 5:
        assert clip.shape[0] == 1 and clip.shape[2] == 3
        return clip
    else:
        raise ValueError(f"unexpected clip ndim {clip.ndim}")
    assert clip.ndim == 4 and clip.shape[1] == 3, f"unexpected {tuple(clip.shape)}"
    return clip.unsqueeze(0)                                            # (1,T,C,H,W)

# ---------------- windowed multi-setting engine ----------------
def _pin(t):
    try:
        return t.pin_memory()
    except RuntimeError:
        return t                                          # pageable fallback

def build_specs(T, dev):
    specs = [dict(mode="meta", label="e_t", tau=0.5, mg=4, et=True)]
    for tau in TAUS:
        specs.append(dict(mode="learned", label=f"tau={tau}", tau=tau))
    for k in INTERVALS:
        specs.append(dict(mode="fixed", label=f"every={k}", interval=k))
    for b in DITHER:
        for ph in DITH_PHASES:
            specs.append(dict(mode="fixed", label=f"dither={b:.2f}",
                              sched=dither_flags(T, b, ph)))
    for tau in TAUS:
        for mg in HYBRID_GAPS:
            specs.append(dict(mode="hybrid", label=f"tau={tau}|max_gap={mg}",
                              tau=tau, mg=mg))
    for sp in specs:
        sp.update(started=False, gap=0, dirty=True, slot=None, small=None,
                  se=torch.zeros((), device=dev, dtype=torch.float32), ets=[])
    return specs

def drive_frame(model, sp, frames01, flat, t, ref16):
    """Advance one setting by one frame. Default driver == model.step, exactly
    as the naive rollout. e_t spec: manual driver whose semantics are FROZEN to
    match the tier definition used for the DPT results (anchor-relative
    propagation cost; state advances only on refresh frames). Do NOT 'fix' the
    e_t state handling without re-tiering every dataset."""
    if sp.get("et"):
        tau, mg = sp["tau"], sp["mg"]
        if model.g_ref is None:
            model.step(frames01[:, t], tau=tau)
            sp["gap"] = 0
            return
        ft = flat[:, t]
        z = (ft - model.frame_prev).abs()
        flow, conf = block_flow(model.frame_prev, ft)
        r = model.gate(model.gate_in(z, flow, model.acc_flow, conf, model.acc_drift))
        hard_acc = model.acc_flow + flow
        g_anchor = model.warp(model.g_ref, hard_acc)
        delta, M = model.updater(z, g_anchor)
        prop = g_anchor + M * delta
        sp["ets"].append((prop.half() - ref16).float().pow(2).mean())
        refreshed = bool((r > tau).any()) or sp["gap"] >= mg - 1
        if refreshed:
            model.step(frames01[:, t], force_refresh=True, tau=tau)
            sp["dirty"] = True
        sp["gap"] = 0 if refreshed else sp["gap"] + 1
        return

    if sp.get("sched") is not None:
        g, refreshed = model.step(frames01[:, t],
                                  force_refresh=bool(sp["sched"][t]), tau=float("inf"))
    elif sp.get("interval") is not None:
        g, refreshed = model.step(frames01[:, t],
                                  force_refresh=(sp["gap"] >= sp["interval"] - 1),
                                  tau=float("inf"))
    elif sp.get("mg") is not None:
        g, refreshed = model.step(frames01[:, t],
                                  force_refresh=(sp["gap"] >= sp["mg"] - 1),
                                  tau=sp["tau"])
    else:
        g, refreshed = model.step(frames01[:, t], force_refresh=False, tau=sp["tau"])
    sp["gap"] = 0 if refreshed else sp["gap"] + 1
    if refreshed:
        sp["dirty"] = True
    sp["se"] += (g.half() - ref16).float().pow(2).sum()   # no per-frame sync

def _save(model, sp):
    sp["small"] = (model.frame_prev, model.acc_flow, model.acc_drift,
                   model.core_calls, sp["gap"])            # references: exact (rebinding)
    if sp["dirty"] and model.g_ref is not None:
        sp["slot"] = _pin(model.g_ref.detach().cpu())      # exact fp32 snapshot
        sp["dirty"] = False

def _restore(model, sp):
    fp, af, ad, cc, gap = sp["small"]
    model.frame_prev, model.acc_flow, model.acc_drift = fp, af, ad
    model.core_calls, sp["gap"] = cc, gap
    model.g_ref = (sp["slot"].to(fp.device, non_blocking=True)
                   if sp["slot"] is not None else None)

def _finalize(specs, T, ch, S, path):
    n_el = T * ch * S * S
    rows, agg = [], {}
    for sp in specs:
        if sp.get("et"):
            e = torch.stack(sp["ets"]).mean().item() if sp["ets"] else 0.0
            rows.append(("meta", "e_t", path, e, float("nan")))
            continue
        mse = (sp["se"] / n_el).item()
        rr = sp["small"][3] / T
        agg.setdefault((sp["mode"], sp["label"]), []).append((mse, rr))
    for (mode, label), vals in agg.items():                # dither phases -> mean
        rows.append((mode, label, path,
                     sum(v[0] for v in vals) / len(vals),
                     sum(v[1] for v in vals) / len(vals)))
    return rows

@torch.no_grad()
def eval_video(model, frames01, path):
    """Windowed engine. Teacher once; every setting driven through each window
    with exact state checkpoints. Identical step() sequences to naive rollout."""
    B, T, C, H, W = frames01.shape
    S, dev, ch = model.size, frames01.device, model.state_ch
    flat = model.resize(frames01.reshape(B * T, C, H, W)).view(B, T, C, S, S)
    specs = build_specs(T, dev)
    for w0 in range(0, T, WIN):
        w1 = min(w0 + WIN, T)
        win16 = torch.empty(B, w1 - w0, ch, S, S, device=dev, dtype=torch.float16)
        for c0 in range(w0, w1, CORE_BS):
            c1 = min(c0 + CORE_BS, w1)
            n = c1 - c0
            x = flat[:, c0:c1]
            if n < CORE_BS:                                # one compiled shape, ever
                x = torch.cat([x, x[:, -1:].expand(-1, CORE_BS - n, -1, -1, -1)], 1)
            out = model.run_core(x.reshape(-1, C, S, S)).view(B, CORE_BS, ch, S, S)
            win16[:, c0 - w0:c1 - w0] = out[:, :n].half()
        for sp in specs:
            if not sp["started"]:
                model.reset()
                sp["started"] = True
            else:
                _restore(model, sp)
            for t in range(w0, w1):
                drive_frame(model, sp, frames01, flat, t, win16[:, t - w0])
            _save(model, sp)
        del win16
    return _finalize(specs, T, ch, S, path)

@torch.no_grad()
def naive_rows(model, frames01, path):
    """Naive sequential rollouts, chunked CPU fp16 reference (v3 design, accessor
    fixed). Used ONLY by --verify on a truncated video."""
    B, T, C, H, W = frames01.shape
    S, dev, ch = model.size, frames01.device, model.state_ch
    flat = model.resize(frames01.reshape(B * T, C, H, W)).view(B, T, C, S, S)
    refs = []
    for t0 in range(0, T, CORE_BS):
        t1 = min(t0 + CORE_BS, T)
        n = t1 - t0
        x = flat[:, t0:t1]
        if n < CORE_BS:
            x = torch.cat([x, x[:, -1:].expand(-1, CORE_BS - n, -1, -1, -1)], 1)
        out = model.run_core(x.reshape(-1, C, S, S)).view(B, CORE_BS, ch, S, S)
        refs.append((t0, t1, out[:, :n].half().cpu()))
    def ref_at(t):
        for a, b, ten in refs:
            if a <= t < b:
                return ten[:, t - a].to(dev)
    specs = build_specs(T, dev)
    for sp in specs:
        model.reset()
        for t in range(T):
            drive_frame(model, sp, frames01, flat, t, ref_at(t))
    return _finalize(specs, T, ch, S, path)

# ---------------- worker ----------------
def worker(gpu, world, plan):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True
    torch.set_grad_enabled(False)

    core_fn, state_ch, size, _ = load_core(MODEL_NAME, device=device)
    model = StreamingNet(core_fn, state_ch, size, tau=0.5, up_base=64).to(device)
    model.load_state_dict(load_file(CKPT, device=str(device)))
    model.eval()
    S = model.size
    _ = model.run_core(torch.zeros(CORE_BS, 3, S, S, device=device))
    _ = model.run_core(torch.zeros(1, 3, S, S, device=device))
    print(f"[gpu{gpu}] model ready (both core shapes warm)", flush=True)

    mine = [p for i, p in enumerate(plan) if i % world == gpu]
    print(f"[gpu{gpu}] assigned {len(mine)} videos", flush=True)

    out, wrote_header, got = f"results_gpu{gpu}.csv", False, set()
    t_start = time.time()
    for p in mine:
        try:
            clip = load_one(p)
            frames = normalized_float(clip.to(device, non_blocking=True))
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            rows = eval_video(model, frames, p)
            with open(out, "a", newline="") as fcsv:        # incremental: crash-safe
                w = csv.writer(fcsv)
                if not wrote_header:
                    w.writerow(["mode", "setting", "filename",
                                "mse_vs_full_compute", "refresh_rate"])
                    wrote_header = True
                w.writerows(rows)
            got.add(p)
            print(f"[gpu{gpu}] {len(got)}/{len(mine)} | {video_of(p)} "
                  f"T={frames.shape[1]} {time.time()-t0:.1f}s "
                  f"(peak {torch.cuda.max_memory_allocated()/2**30:.1f}GiB)", flush=True)
            del clip, frames
            gc.collect(); torch.cuda.empty_cache()
        except Exception:
            print(f"[gpu{gpu}] FAILED {p}", flush=True)
            traceback.print_exc()
            gc.collect(); torch.cuda.empty_cache()
    missing = set(mine) - got
    if missing:
        print(f"[gpu{gpu}][WARN] {len(missing)} failed: {sorted(missing)}", flush=True)
    print(f"[gpu{gpu}] finished {len(got)} videos in "
          f"{(time.time()-t_start)/60:.1f} min -> {out}", flush=True)

# ---------------- verify ----------------
def verify():
    device = torch.device("cuda:0")
    core_fn, state_ch, size, _ = load_core(MODEL_NAME, device=device)
    model = StreamingNet(core_fn, state_ch, size, tau=0.5, up_base=64).to(device)
    model.load_state_dict(load_file(CKPT, device=str(device)))
    model.eval()
    S = model.size
    _ = model.run_core(torch.zeros(CORE_BS, 3, S, S, device=device))
    _ = model.run_core(torch.zeros(1, 3, S, S, device=device))
    plan = build_plan()
    frames = normalized_float(load_one(plan[0]).to(device))[:, :48]   # short clip
    a = {(m, l): (x, r) for m, l, _, x, r in naive_rows(model, frames, plan[0])}
    b = {(m, l): (x, r) for m, l, _, x, r in eval_video(model, frames, plan[0])}
    worst, bad = 0.0, []
    for k in a:
        if k not in b:
            bad.append((k, "missing")); continue
        d = abs(a[k][0] - b[k][0])
        worst = max(worst, d)
        if d > 1e-6 or a[k][1] != b[k][1]:
            bad.append((k, f"mse {a[k][0]:.6g} vs {b[k][0]:.6g}, rr {a[k][1]} vs {b[k][1]}"))
    print(f"[verify] {len(a)} settings | worst |dmse| = {worst:.3e} | mismatches: {bad or 'none'}")
    print("[verify] PASS" if not bad else "[verify] FAIL -- do not run the full eval")

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.verify:
        verify()
        return

    world = max(1, torch.cuda.device_count())
    print(f"{world} GPU(s)", flush=True)
    plan = build_plan()
    for g in range(world):                                  # stale partials guard
        f = f"results_gpu{g}.csv"
        if os.path.exists(f):
            os.remove(f)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(g, world, plan)) for g in range(world)]
    for p in procs: p.start()
    for p in procs: p.join()

    dfs = [pd.read_csv(f"results_gpu{g}.csv") for g in range(world)]
    df = pd.concat(dfs, ignore_index=True)
    dup = df.duplicated(subset=["mode", "setting", "filename"]).sum()
    if dup:
        print(f"[warn] {dup} duplicate rows across workers -- should be 0")
    df = df.drop_duplicates(subset=["mode", "setting", "filename"], keep="first")
    df.to_csv(OUT_CSV, index=False)
    print(f"merged {len(df)} rows ({df['filename'].map(video_of).nunique()} videos) -> {OUT_CSV}")

    # ---- analysis (v3, unchanged) + B5-specific readouts ----
    df["video"] = df["filename"].map(video_of)
    cost = df[(df["mode"] == "meta") & (df["setting"] == "e_t")] \
             [["video", "mse_vs_full_compute"]].rename(columns={"mse_vs_full_compute": "cost"})
    assert len(cost) >= 15, f"too few meta rows for terciles ({len(cost)})"
    df = df[df["mode"] != "meta"]
    df = df.merge(cost, on="video", how="left")
    qs = cost["cost"].quantile([1/3, 2/3]).to_numpy()
    df["tier"] = np.where(df["cost"] <= qs[0], "easy",
                  np.where(df["cost"] <= qs[1], "medium", "hard"))
    print(f"[tiers] true-e_t terciles at {qs.round(4).tolist()}")

    full_rows = df[df["refresh_rate"] >= 0.999]
    if len(full_rows):
        print(f"[floor] full-refresh rows: min MSE {full_rows['mse_vs_full_compute'].min():.3e} "
              f"-- fp16/batch-shape noise floor; read all skip-cost MSE relative to it")
    lrn = df[df["mode"] == "learned"].groupby("setting")["refresh_rate"].mean()
    print("[tau region] learned refresh by tau:\n" + lrn.round(3).to_string())
    print("  -> taus below the first 100%-refresh tau are dead rows; "
          "trim TAUS for a ~25% faster rerun")

    fx = df[df["mode"] == "fixed"]
    fi = fx[fx["setting"].str.startswith("every")].groupby("setting")[
        ["refresh_rate", "mse_vs_full_compute"]].mean().sort_values("refresh_rate")
    fd = fx[fx["setting"].str.startswith("dither")].groupby("setting")[
        ["refresh_rate", "mse_vs_full_compute"]].mean().sort_values("refresh_rate")
    print("\n[fixed family] intervals:"); print(fi.round(3))
    print("\n[fixed family] dithered:"); print(fd.round(3))

    print("\n[anchor validation] fixed-MSE at high budgets: anchor vs measured dither")
    for tier in ("easy", "medium", "hard"):
        fi_t = fx[(fx["setting"].str.startswith("every")) & (fx["tier"] == tier)] \
                 .groupby("setting")[["refresh_rate", "mse_vs_full_compute"]].mean().sort_values("refresh_rate")
        b = np.append(fi_t["refresh_rate"].to_numpy(float) * 100, 100.0)
        m = np.append(fi_t["mse_vs_full_compute"].to_numpy(float), 0.0)
        fd_t = fx[(fx["setting"].str.startswith("dither")) & (fx["tier"] == tier)] \
                 .groupby("setting")[["refresh_rate", "mse_vs_full_compute"]].mean()
        for s, r in fd_t.iterrows():
            bud = float(r["refresh_rate"]) * 100
            anchor = float(np.interp(bud, b, m))
            meas = float(r["mse_vs_full_compute"])
            print(f"  {tier:6s} {s:11s} @{bud:4.0f}%  anchor {anchor:7.3f} vs dither {meas:7.3f}  (x{anchor/meas:.2f})")

    for stratum in ["easy", "medium", "hard"]:
        print(f"\n--- {stratum.upper()} ---")
        sub = df[df["tier"] == stratum]
        for label, flt in [("fixed (all)", fx[fx["tier"] == stratum]),
                           ("learned", sub[sub["mode"] == "learned"]),
                           ("hybrid mg4", sub[(sub["mode"] == "hybrid") &
                                              sub["setting"].str.contains("max_gap=4")])]:
            g = flt.groupby("setting")[["refresh_rate", "mse_vs_full_compute"]].mean().sort_values("refresh_rate")
            print(f"\n{label}:"); print(g.round(3))
        fxm = fx[fx["tier"] == stratum].groupby("setting")[
            ["refresh_rate", "mse_vs_full_compute"]].mean().sort_values("refresh_rate")
        fb = fxm["refresh_rate"].to_numpy(float) * 100
        fms = fxm["mse_vs_full_compute"].to_numpy(float)
        lo, hi = fb.min(), fb.max()
        print("\nmatched-budget ratios (fixed/adaptive):")
        hy = sub[(sub["mode"] == "hybrid") & sub["setting"].str.contains("max_gap=4")]
        for s, r in hy.groupby("setting")[["refresh_rate", "mse_vs_full_compute"]] \
                     .mean().sort_values("refresh_rate").iterrows():
            bud = float(r["refresh_rate"]) * 100
            fmse = float(np.interp(bud, fb, fms))
            tag = "" if lo <= bud <= hi else "  [EXTRAP: pinned to fixed endpoint]"
            print(f"  {s:20s} @{bud:4.1f}%  adaptive {r['mse_vs_full_compute']:8.3f}  "
                  f"fixed {fmse:8.3f}  ratio {fmse/r['mse_vs_full_compute']:.2f}{tag}")

if __name__ == "__main__":
    main()
