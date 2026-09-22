%%writefile test.py
"""
DPT-Large on MCL-JCV -- the third-dataset run (v4 engine, YUV loader).

Dataset role in the paper: the REDUNDANCY EXTREME of the characterization
axis (30 fps, high-res, mostly smooth motion). Expected outcome: fixed
schedules near-optimal, adaptive ~ties, occasional wins on the few
high-motion clips. A tie here is a RESULT -- it completes the
burstiness <-> advantage story, not a failure.

YUV handling:
  - 4:2:0 planar, 8-bit, no header -> geometry auto-detected from file size
    (MCL-JCV: 1920x1080x150). Loud error w/ file size if unmatched.
  - BT.709 limited-range RGB conversion, bilinear chroma up. The conversion
    choice CANCELS in MSE-vs-teacher (reference and rollouts share it);
    consistency is what matters.
  - ~466MB/file: per-worker download -> decode -> delete (blob included).

Protocol parity (do not drift): same v4 windowed engine, same baseline
family (intervals + dither@{60,66,75,85,95} x2 phases), same true-e_t
tercile tiers, same matched-budget ratios as the EgoLife/DAVIS runs.
Frames decoded to square 512 (all prior datasets passed square-512 too).

Run:  python test.py            (full run)
      python test.py --verify   (engine == naive, 1 truncated clip, then exit)
"""
import os
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
try:
    import hf_transfer  # noqa: F401
except Exception:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import gc, csv, re, sys, time, argparse, traceback
import numpy as np
import torch
import torch.nn.functional as F
import torch.multiprocessing as mp
import pandas as pd
from safetensors.torch import load_file
from huggingface_hub import HfApi, hf_hub_download

from model import StreamingNet, block_flow
from train import load_core, normalized_float

# ---------------- config ----------------
REPO        = "Boriskovich/MCL-JCV"
CORE_BS     = 16       # DPT@384^2 is light; back to 16
WIN         = 16       # engine window
MAX_FRAMES  = 150      # MCL-JCV clips are 150 frames (5 s @ 30 fps)
DECODE_SIZE = 512      # square, matches prior datasets' preprocessing
TAUS        = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65]
INTERVALS   = [2, 3, 4, 6, 8]
DITHER      = [0.60, 0.66, 0.75, 0.85, 0.95]
DITH_PHASES = [0.0, 0.5]
HYBRID_GAPS = [4, 8]
MAX_VIDEOS  = 30
MODEL_NAME  = "dpt-large"
CKPT        = "/kaggle/input/datasets/yousefr/ip-dpt/ip_dpt-large (4).safetensors"  # seed-1 / primary ckpt
OUT_CSV     = "mcljcv_dpt_results.csv"
TOKEN       = os.environ.get("HF_TOKEN", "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")
HF_CACHE    = "/tmp/hf_mcl"          # outside the 20GB working dir
assert WIN % CORE_BS == 0

# 4:2:0 candidates: frame size = W*H*3/2; file size must be an exact multiple
YUV_CANDIDATES = [(1920, 1080), (1920, 1088), (1280, 720), (3840, 2160),
                  (4096, 2160), (720, 480), (720, 576), (352, 288)]

def video_of(fn):
    m = re.search(r"\('([^']+)'", str(fn))
    s = m.group(1) if m else str(fn)
    for ext in ("_raw_24fps.mp4", ".mp4", ".yuv"):
        if s.endswith(ext):
            s = s[: -len(ext)]
            break
    return s.split("/")[-1]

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
    files = sorted(f.path for f in tree if f.path.lower().endswith(".yuv"))
    print(f"[plan] repo lists {len(files)} .yuv files (metadata only)", flush=True)
    if len(files) != MAX_VIDEOS:
        print(f"[note] expected {MAX_VIDEOS}, found {len(files)}; taking first {MAX_VIDEOS}", flush=True)
    return files[:MAX_VIDEOS]

# ---------------- YUV loader ----------------
def detect_yuv420(size_bytes):
    for (w, h) in YUV_CANDIDATES:
        fs = w * h * 3 // 2
        if fs and size_bytes % fs == 0:
            n = size_bytes // fs
            if 24 <= n <= 2000:
                return w, h, n
    return None

def decode_yuv420_frame(buf, W, H):
    """One 4:2:0 planar frame (bytes) -> (H,W,3) float in [0,1]. BT.709
    limited-range; bilinear chroma up. Conversion CANCELS in the metric
    (reference and rollouts share it)."""
    a = np.frombuffer(buf, dtype=np.uint8)
    off = W * H
    cw, ch_ = W // 2, H // 2
    Y = torch.from_numpy(a[:off].copy()).view(H, W).float()
    U = torch.from_numpy(a[off:off + cw * ch_].copy()).view(ch_, cw).float()[None, None]
    V = torch.from_numpy(a[off + cw * ch_:off + 2 * cw * ch_].copy()).view(ch_, cw).float()[None, None]
    U = F.interpolate(U, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    V = F.interpolate(V, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    y = (Y - 16.0) * 1.1644
    u = U - 128.0
    v = V - 128.0
    R = y + 1.5960 * v
    G = y - 0.3918 * u - 0.8130 * v
    B = y + 2.0172 * u
    return torch.stack([R, G, B], dim=-1).clamp_(0.0, 255.0) / 255.0

def _rm_cache(local):
    try:
        real = os.path.realpath(local)
        os.remove(local)                       # snapshot symlink
        if real != local and os.path.exists(real):
            os.remove(real)                    # blob (frees the ~466MB)
    except OSError:
        pass

def load_one(repo_path):
    """YUV -> (1,T,3,512,512) float [0,1]. Downloads only this clip, deletes
    the cached file after decoding to bound disk usage."""
    local = hf_hub_download(repo_id=REPO, filename=repo_path,
                            repo_type="dataset", token=TOKEN, cache_dir=HF_CACHE)
    try:
        size = os.path.getsize(local)
        det = detect_yuv420(size)
        assert det is not None, (
            f"unrecognized 4:2:0 layout: {repo_path} is {size} bytes; "
            f"add its (W,H) to YUV_CANDIDATES")
        W, H, n_total = det
        T = min(MAX_FRAMES, n_total)
        assert T >= 2, f"clip too short ({n_total} frames)"
        fs = W * H * 3 // 2
        frames = []
        with open(local, "rb") as f:
            for _ in range(T):
                buf = f.read(fs)
                assert len(buf) == fs, "short read"
                frames.append(decode_yuv420_frame(buf, W, H))
        clip = torch.stack(frames, 0).permute(0, 3, 1, 2)          # (T,3,H,W)
        clip = F.interpolate(clip, size=(DECODE_SIZE, DECODE_SIZE),
                             mode="bilinear", align_corners=False)  # square-512 (protocol)
        print(f"[yuv] {os.path.basename(repo_path)}: {W}x{H}x{n_total} -> "
              f"T={T} @ {DECODE_SIZE}", flush=True)
        return clip.unsqueeze(0)                                    # (1,T,3,512,512)
    finally:
        _rm_cache(local)

# ---------------- windowed multi-setting engine (identical to prior v4 runs) ----------------
def _pin(t):
    try:
        return t.pin_memory()
    except RuntimeError:
        return t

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
    """Advance one setting by one frame. Default driver == model.step exactly.
    e_t spec: manual driver, semantics FROZEN to the tier definition used for
    every prior run (anchor-relative propagation cost; state advances only on
    refresh frames). Do not change without re-tiering every dataset."""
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
    sp["se"] += (g.half() - ref16).float().pow(2).sum()            # no per-frame sync

def _save(model, sp):
    sp["small"] = (model.frame_prev, model.acc_flow, model.acc_drift,
                   model.core_calls, sp["gap"])                     # references: exact
    if sp["dirty"] and model.g_ref is not None:
        sp["slot"] = _pin(model.g_ref.detach().cpu())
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
    for (mode, label), vals in agg.items():                         # dither phases -> mean
        rows.append((mode, label, path,
                     sum(v[0] for v in vals) / len(vals),
                     sum(v[1] for v in vals) / len(vals)))
    return rows

@torch.no_grad()
def eval_video(model, frames01, path):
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
            if n < CORE_BS:                                         # one compiled shape, ever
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
    """Naive sequential rollouts w/ CPU fp16 reference. --verify only."""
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
            clip = load_one(p)                                       # download->decode->delete
            frames = normalized_float(clip.to(device, non_blocking=True))
            del clip
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            rows = eval_video(model, frames, p)
            with open(out, "a", newline="") as fcsv:                  # crash-safe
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
            del frames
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
    frames = normalized_float(load_one(plan[0]).to(device))[:, :48]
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

# ---------------- main + analysis ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    args, _ = ap.parse_known_args()          # ignores notebook-kernel flags (-f, --HistoryManager...)
    if args.verify:
        verify()
        return

    world = max(1, torch.cuda.device_count())
    print(f"{world} GPU(s)", flush=True)
    plan = build_plan()
    for g in range(world):                                          # stale partials guard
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

    # ---- analysis: same protocol as EgoLife/DAVIS runs ----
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
    print("  -> taus below the first 100%-refresh tau are dead rows")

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