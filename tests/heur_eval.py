import os
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
try:
    import hf_transfer  # noqa: F401
except Exception:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import gc, csv, re, sys, time, zlib, argparse, traceback
import numpy as np
import torch
import torch.multiprocessing as mp
import pandas as pd
from safetensors.torch import load_file
from huggingface_hub import hf_hub_download
from decord import VideoReader

from dataset_synth import _mp4_clip
from model import StreamingNet, block_flow
from train import load_core, normalized_float

# ---------------- config ----------------
REPO          = "emirkisa/DAVIS-2017-480p-mp4"
CORE_BS       = 16       # DPT@384^2 is light
WIN           = 16
MAX_FRAMES    = 150
MODEL_NAME    = "dpt-large"
CKPT_TEMPLATE = "/kaggle/input/datasets/yousefr/ip-dpt/ip_dpt-large ({seed}).safetensors"
BASE_CSV_BY_SEED = {   # GUESS -- the [regression] check validates it
    4: "/kaggle/input/datasets/yousefr/final-results-for-adaptiveip/final_dpt_large_results.csv",
    5: "/kaggle/input/datasets/yousefr/final-results-for-adaptiveip/final_dpt_large_results_2.csv",
    6: "/kaggle/input/datasets/yousefr/final-results-for-adaptiveip/final_dpt_large_results_3.csv",
}
OUT_BASE      = "davis_dpt"
HEUR_SUMMARY  = "heur_summary_davis_dpt.csv"
TOKEN         = os.environ.get("HF_TOKEN", "")     # set env var or paste here
assert WIN % CORE_BS == 0

REPO = "lmms-lab/EgoLife"
BASE_CSV_BY_SEED = {
    4: "/kaggle/input/datasets/yousefr/final-results-for-adaptiveip/egolife_results_dpt_large.csv",
    5: "/kaggle/input/datasets/yousefr/final-results-for-adaptiveip/egolife_results_dpt_large_2.csv",
    6: "/kaggle/input/datasets/yousefr/final-results-for-adaptiveip/egolife_results_dpt_large_3.csv",
}
OUT_BASE     = "egolife_dpt"
HEUR_SUMMARY = "heur_summary_egolife_dpt.csv"

# ---------------- hand-crafted gates (same grids as the MCL run) -----------
# Contract: decision rule UNCHANGED (refresh iff score > thr OR gap >= G-1),
# propagation UNCHANGED, thresholds are FIXED constants swept like tau, and
# the SAME grids across datasets (report once, in the appendix).
HEURS = {
    # naive: mean |f_t - f_{t-1}|, [0,1] intensity units
    "z":       [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.35],
    # naive: mean |phi_t|, pixels
    "flow":    [0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0],
    # STRONG: motion-compensated residual |Warp(f_{t-1}, phi_t) - f_t|
    #         -- the literal H.264/HEVC I/P decision criterion
    "mcr":     [0.003, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3],
    # STRONG: mean |Phi_t| since last refresh, px (motion budget per P-run)
    "accflow": [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0],
    # STRONG: running sum of mcr since last refresh (drift budget per P-run)
    "accmcr":  [0.01, 0.02, 0.05, 0.1, 0.15, 0.25, 0.4, 0.6, 1.0, 1.5],
}
HEUR_MG = 4   # same cap as the deployed hybrid rule (tau | G=4)

def video_of(fn):
    m = re.search(r"\('([^']+)'", str(fn))
    s = m.group(1) if m else str(fn)
    return s.split("/")[-1].replace("_raw_24fps.mp4", "").replace(".mp4", "")

def _hf_path(p):
    """DPT base CSVs store filenames as tuple reprs: "('clip.mp4',)".
    Unwrap ONLY at the HF boundary; the raw string stays the row key so
    merges and the e_t regression check line up with the base csv 1:1."""
    m = re.fullmatch(r"\('([^']+)',?\)", str(p))
    return m.group(1) if m else str(p)

def build_plan(base_csv, limit=None):
    """Plan = exactly the videos in that seed's base results file -> the
    merge lines up 1:1 with the prior fixed/learned/hybrid rows."""
    df = pd.read_csv(base_csv)
    files = sorted(df["filename"].unique())
    assert files, f"no videos in {base_csv}"
    if limit:
        files = files[:limit]
    print(f"[plan] {len(files)} videos from base csv (exact match to prior run)", flush=True)
    return files

def load_one(repo_path, local_dir=None):
    hf_path = _hf_path(repo_path)                  # <-- unwrap here
    if local_dir:                                  # Kaggle input clips: no HF, no token
        local = os.path.join(local_dir, os.path.basename(hf_path))
        assert os.path.exists(local), f"missing clip: {local}"
    else:
        local = hf_hub_download(repo_id=REPO, filename=hf_path,
                                repo_type="dataset", token=TOKEN)
    np.random.seed(zlib.crc32(hf_path.encode()) % 2**32)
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
    return clip.unsqueeze(0)

# ---------------- windowed engine (v4 + heur specs + core memo) ------------
def _pin(t):
    try:
        return t.pin_memory()
    except RuntimeError:
        return t

def build_specs(T, dev, families=None, thin=False):
    specs = [dict(mode="meta", label="e_t", tau=0.5, mg=4, et=True)]  # regression probe
    fams = HEURS if families is None else {k: HEURS[k] for k in families}
    for name, grid in fams.items():
        # thin: 3 thresholds/family -- verify only (validates code paths)
        thrs = grid if not thin else [grid[0], grid[len(grid) // 2], grid[-1]]
        for thr in thrs:
            specs.append(dict(mode="heur", label=f"heur={name}@{thr:g}",
                              heur=name, thr=float(thr), mg=HEUR_MG))
    for sp in specs:
        sp.update(started=False, gap=0, dirty=True, slot=None, small=None,
                  se=torch.zeros((), device=dev, dtype=torch.float32), ets=[],
                  am=0.0)                               # accmcr accumulator
    return specs

def drive_frame(model, sp, frames01, flat, t, ref16):
    """e_t spec: FROZEN semantics (identical to prior runs; doubles as the
    regression probe that validates the seed<->csv mapping).
    heur spec: SAME rule, SAME propagation, SAME cap; only r_t is replaced by
    a fixed function of the same cues (+ the codec mcr criterion)."""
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

    # heur specs also carry 'mg' -> this branch MUST stay above the generic
    # mg/tau branches (it does; else it KeyErrors loudly, not silently)
    if sp.get("heur") is not None:
        if model.g_ref is None:
            g, refreshed = model.step(frames01[:, t], tau=float("inf"))
            sp["am"] = 0.0
        else:
            ft = flat[:, t]
            z = (ft - model.frame_prev).abs()
            flow, _ = block_flow(model.frame_prev, ft)
            # codec criterion: how much of f_t does flow NOT explain?
            mcr = (model.warp(model.frame_prev, flow) - ft).abs().mean().item()
            if sp["heur"] == "z":
                s = z.mean().item()
            elif sp["heur"] == "flow":
                s = flow.abs().mean().item()
            elif sp["heur"] == "mcr":
                s = mcr
            elif sp["heur"] == "accflow":
                s = (model.acc_flow + flow).abs().mean().item()
            elif sp["heur"] == "accmcr":
                s = sp["am"] + mcr
            else:
                raise ValueError(sp["heur"])
            refresh = (s > sp["thr"]) or (sp["gap"] >= sp["mg"] - 1)
            g, refreshed = model.step(frames01[:, t], force_refresh=refresh,
                                      tau=float("inf"))
            sp["am"] = 0.0 if refreshed else sp["am"] + mcr
    elif sp.get("sched") is not None:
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
    sp["se"] += (g.half() - ref16).float().pow(2).sum()          # no per-frame sync

def _save(model, sp):
    sp["small"] = (model.frame_prev, model.acc_flow, model.acc_drift,
                   model.core_calls, sp["gap"])                    # references: exact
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
    for (mode, label), vals in agg.items():
        rows.append((mode, label, path,
                     sum(v[0] for v in vals) / len(vals),
                     sum(v[1] for v in vals) / len(vals)))
    return rows

@torch.no_grad()
def eval_video(model, frames01, path, families=None, thin=False):
    B, T, C, H, W = frames01.shape
    S, dev, ch = model.size, frames01.device, model.state_ch
    flat = model.resize(frames01.reshape(B * T, C, H, W)).view(B, T, C, S, S)
    specs = build_specs(T, dev, families, thin)

    # ---- single-frame core memo: the speed lever -------------------------
    orig_core, core_memo = model.run_core, {}
    def memo_core(f01):
        k = getattr(model, "_rc_t", None)
        if k is not None and k in core_memo:
            return core_memo[k].float()
        out = orig_core(f01)
        if k is not None:
            core_memo[k] = out.half()
        return out
    try:
        for w0 in range(0, T, WIN):
            w1 = min(w0 + WIN, T)
            win16 = torch.empty(B, w1 - w0, ch, S, S, device=dev, dtype=torch.float16)
            for c0 in range(w0, w1, CORE_BS):
                c1 = min(c0 + CORE_BS, w1)
                n = c1 - c0
                x = flat[:, c0:c1]
                if n < CORE_BS:                                # one compiled shape, ever
                    x = torch.cat([x, x[:, -1:].expand(-1, CORE_BS - n, -1, -1, -1)], 1)
                out = orig_core(x.reshape(-1, C, S, S)).view(B, CORE_BS, ch, S, S)
                win16[:, c0 - w0:c1 - w0] = out[:, :n].half()
            core_memo.clear()                       # <=16 entries live at a time
            model.run_core = memo_core              # specs: memoized refreshes
            for sp in specs:
                if not sp["started"]:
                    model.reset()
                    sp["started"] = True
                else:
                    _restore(model, sp)
                for t in range(w0, w1):
                    model._rc_t = t                 # memo key for this frame
                    drive_frame(model, sp, frames01, flat, t, win16[:, t - w0])
                _save(model, sp)
            model.run_core = orig_core              # teacher pass stays unpatched
            del win16
    finally:
        model.run_core = orig_core
    return _finalize(specs, T, ch, S, path)

@torch.no_grad()
def naive_rows(model, frames01, path, families=None, thin=False):
    """Naive sequential rollouts w/ CPU fp16 reference. --verify only.
    Memo semantics mirror eval_video exactly (same first caller per frame
    -> same fp32/fp16 assignment), so windowed == naive stays bit-identical."""
    B, T, C, H, W = frames01.shape
    S, dev, ch = model.size, frames01.device, model.state_ch
    flat = model.resize(frames01.reshape(B * T, C, H, W)).view(B, T, C, S, S)
    refs = []
    orig_core = model.run_core
    for t0 in range(0, T, CORE_BS):
        t1 = min(t0 + CORE_BS, T)
        n = t1 - t0
        x = flat[:, t0:t1]
        if n < CORE_BS:
            x = torch.cat([x, x[:, -1:].expand(-1, CORE_BS - n, -1, -1, -1)], 1)
        out = orig_core(x.reshape(-1, C, S, S)).view(B, CORE_BS, ch, S, S)
        refs.append((t0, t1, out[:, :n].half().cpu()))
    def ref_at(t):
        for a, b, ten in refs:
            if a <= t < b:
                return ten[:, t - a].to(dev)
    specs = build_specs(T, dev, families, thin)
    core_memo = {}
    def memo_core(f01):
        k = getattr(model, "_rc_t", None)
        if k is not None and k in core_memo:
            return core_memo[k].to(dev).float()
        out = orig_core(f01)
        if k is not None:
            core_memo[k] = out.half().cpu()
        return out
    try:
        model.run_core = memo_core
        for sp in specs:
            model.reset()
            for t in range(T):
                model._rc_t = t
                drive_frame(model, sp, frames01, flat, t, ref_at(t))
            _save(model, sp)
    finally:
        model.run_core = orig_core
    return _finalize(specs, T, ch, S, path)

# ---------------- worker ----------------
def worker(gpu, world, plan, families, resume, seed, local_dir):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cudnn.benchmark = True
    torch.set_grad_enabled(False)

    core_fn, state_ch, size, _ = load_core(MODEL_NAME, device=device)
    model = StreamingNet(core_fn, state_ch, size, tau=0.5, up_base=64).to(device)
    model.load_state_dict(load_file(CKPT_TEMPLATE.format(seed=seed),
                                    device=str(device)))
    model.eval()
    S = model.size
    _ = model.run_core(torch.zeros(CORE_BS, 3, S, S, device=device))
    _ = model.run_core(torch.zeros(1, 3, S, S, device=device))
    print(f"[gpu{gpu}] model ready, seed {seed} (both core shapes warm)", flush=True)

    mine = [p for i, p in enumerate(plan) if i % world == gpu]
    print(f"[gpu{gpu}] assigned {len(mine)} videos", flush=True)

    first = load_one(mine[0], local_dir)
    print(f"[gpu{gpu}] clip contract: {tuple(first.shape)} "
          f"(expect (1, T<={MAX_FRAMES}, 3, 512, 512))", flush=True)
    del first

    out = f"heur_gpu{gpu}_s{seed}.csv"
    wrote_header = os.path.exists(out) and os.path.getsize(out) > 0
    done = set(pd.read_csv(out)["filename"].unique()) if (resume and wrote_header) else set()
    if resume and done:
        print(f"[gpu{gpu}] resuming: {len([p for p in mine if p in done])} already done", flush=True)

    got, t_start = set(done), time.time()
    for p in mine:
        if p in done:
            continue
        try:
            clip = load_one(p, local_dir)
            frames = normalized_float(clip.to(device, non_blocking=True))
            del clip
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            rows = eval_video(model, frames, p, families)
            with open(out, "a", newline="") as fcsv:                # crash-safe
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
def verify(seed=4, families=None, base=None, local=None):
    device = torch.device("cuda:0")
    core_fn, state_ch, size, _ = load_core(MODEL_NAME, device=device)
    model = StreamingNet(core_fn, state_ch, size, tau=0.5, up_base=64).to(device)
    model.load_state_dict(load_file(CKPT_TEMPLATE.format(seed=seed),
                                    device=str(device)))
    model.eval()
    S = model.size
    _ = model.run_core(torch.zeros(CORE_BS, 3, S, S, device=device))
    _ = model.run_core(torch.zeros(1, 3, S, S, device=device))
    plan = build_plan(base or BASE_CSV_BY_SEED[seed])
    frames = normalized_float(load_one(plan[0], local).to(device))[:, :32]
    a = {(m, l): (x, r) for m, l, _, x, r in
         naive_rows(model, frames, plan[0], families, thin=True)}
    b = {(m, l): (x, r) for m, l, _, x, r in
         eval_video(model, frames, plan[0], families, thin=True)}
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

# ---------------- heur head-to-head (corrected reading key) ----------------
def heur_analysis(df, tag):
    """'learned' = hybrid tau|G=4 (the deployed rule). Medians of per-video
    matched-budget ratios against per-video running-min envelopes:
      fixed_over_heur   = fixed_env_mse / heur_mse    >1 -> heur beats fixed
      learned_over_heur = learned_env_mse / heur_mse  >1 -> heur beats learned (at heur budgets)
      heur_over_learned = heur_env_mse / learned_mse  >1 -> learned beats heur (at learned budgets)
    LEARNED DOMINATES iff learned_over_heur < 1 AND heur_over_learned > 1."""
    rows = []
    h = df[df["mode"] == "heur"]
    if h.empty:
        print("[heur] no heur rows; skipping")
        return rows
    fx = df[df["mode"] == "fixed"]
    hyb = df[(df["mode"] == "hybrid") & (df["setting"].str.contains("max_gap=4"))]

    def curves(d):
        out = {}
        for v, g in d.groupby("video"):
            g = g.groupby("setting")[["refresh_rate", "mse_vs_full_compute"]] \
                   .mean().sort_values("refresh_rate")
            b = g["refresh_rate"].to_numpy(float) * 100
            m = g["mse_vs_full_compute"].to_numpy(float)
            o = np.argsort(b, kind="stable")
            b, m = b[o], m[o]
            ub, idx = np.unique(b, return_index=True)   # dedupe budgets, keep best
            um = np.minimum.reduceat(m, idx) if len(idx) else m
            out[v] = (ub, um)
        return out
    def env(c):
        return {v: (b, np.minimum.accumulate(m)) for v, (b, m) in c.items()}
    def pts_vs(pts, other_env):
        rs = []
        for v, (b, m) in pts.items():
            if v not in other_env:
                continue
            eb, em = other_env[v]
            for bi, mi in zip(b, m):
                if eb[0] - 1e-9 <= bi <= eb[-1] + 1e-9:
                    rs.append(float(np.interp(bi, eb, em)) / mi)
        return rs

    fx_env, hyb_pts = env(curves(fx)), curves(hyb)
    names = sorted({s.split("@")[0].split("=")[1] for s in h["setting"].unique()})

    def med(x):
        return float(np.median(x)) if x else float("nan")
    def verdict(lr, rev):
        if lr < 0.95 and rev > 1.05: return "LEARNED"
        if lr > 1.05 and rev < 0.95: return "HEURISTIC"
        return "parity"

    def report(d, tier, fam):
        pts = curves(d)
        r_fx = pts_vs(pts, fx_env)
        r_lr = pts_vs(pts, env(hyb_pts))
        r_rev = pts_vs(hyb_pts, env(pts))
        v = verdict(med(r_lr), med(r_rev))
        print(f"  {fam:14s} fixed/heur {med(r_fx):5.2f} | learned/heur {med(r_lr):5.2f}"
              f" | heur/learned {med(r_rev):5.2f}  ->  {v}  (n={len(r_lr)})")
        rows.append(dict(tag=tag, tier=tier, family=fam, n=len(r_lr),
                         fixed_over_heur=med(r_fx), learned_over_heur=med(r_lr),
                         heur_over_learned=med(r_rev), verdict=v))

    print("\n=============== HAND-CRAFTED GATE vs LEARNED GATE ===============")
    print("[coverage] mean refresh rate by threshold (want a spread, not a pin):")
    for n in names:
        g = h[h["setting"].str.startswith(f"heur={n}@")] \
              .groupby("setting")["refresh_rate"].mean().sort_values("refresh_rate")
        print(f"  {n:8s} " + "  ".join(f"{v:.2f}" for v in g))
    print("  (a family pinned at one value = grid off-scale; widen that grid)")

    print("\n[median matched-budget ratios] (ratio > 1 -> denominator family wins)")
    for n in names:
        report(h[h["setting"].str.startswith(f"heur={n}@")], "all", n)
    report(h, "all", "ALL(best)")
    r = pts_vs(hyb_pts, fx_env)
    print(f"  learned(ref)   fixed/learned {med(r):5.2f}  (n={len(r)})")
    if "tier" in df.columns:
        for tier in ("easy", "medium", "hard"):
            print(f"\n--- tier {tier} ---")
            report(h[h["tier"] == tier], tier, "ALL(best)")
            r = pts_vs(curves(hyb[hyb["tier"] == tier]), fx_env)
            print(f"  learned(ref)   fixed/learned {med(r):5.2f}  (n={len(r)})")
    return rows

# ---------------- analysis driver ----------------
class _Tee:
    def __init__(self, *outs): self.outs = outs
    def write(self, s):
        for o in self.outs: o.write(s)
    def flush(self):
        for o in self.outs: o.flush()

def run_analysis(df, tag, log_path):
    """Standard analysis (identical protocol) + heur head-to-head, logged.
    Mutates df (adds video/tier columns) -- pass a copy if needed later."""
    log = open(log_path, "w")
    old = sys.stdout
    sys.stdout = _Tee(old, log)
    summary = []
    try:
        if "video" not in df.columns:
            df["video"] = df["filename"].map(video_of)
        cost = df[(df["mode"] == "meta") & (df["setting"] == "e_t")] \
                 [["video", "mse_vs_full_compute"]].rename(columns={"mse_vs_full_compute": "cost"})
        assert len(cost) >= 3, f"too few meta rows for terciles ({len(cost)})"
        df = df[df["mode"] != "meta"]
        df = df.merge(cost, on="video", how="left")
        qs = cost["cost"].quantile([1/3, 2/3]).to_numpy()
        df["tier"] = np.where(df["cost"] <= qs[0], "easy",
                      np.where(df["cost"] <= qs[1], "medium", "hard"))
        print(f"[tiers] true-e_t terciles at {qs.round(4).tolist()}")

        full_rows = df[df["refresh_rate"] >= 0.999]
        if len(full_rows):
            print(f"[floor] full-refresh rows: min MSE {full_rows['mse_vs_full_compute'].min():.3e} "
                  f"-- fp16 noise floor; ignore x-huge ratios at 100% budget")
        lrn = df[df["mode"] == "learned"].groupby("setting")["refresh_rate"].mean()
        print("[tau region] learned refresh by tau:\n" + lrn.round(3).to_string())

        fx = df[df["mode"] == "fixed"]
        fi = fx[fx["setting"].str.startswith("every")].groupby("setting")[
            ["refresh_rate", "mse_vs_full_compute"]].mean().sort_values("refresh_rate")
        fd = fx[fx["setting"].str.startswith("dither")].groupby("setting")[
            ["refresh_rate", "mse_vs_full_compute"]].mean().sort_values("refresh_rate")
        print("\n[fixed family] intervals:"); print(fi.round(3))
        print("\n[fixed family] dithered:"); print(fd.round(3))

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
            print("\nmatched-budget ratios (fixed/adaptive):")
            hy = sub[(sub["mode"] == "hybrid") & sub["setting"].str.contains("max_gap=4")]
            for s, r in hy.groupby("setting")[["refresh_rate", "mse_vs_full_compute"]] \
                         .mean().sort_values("refresh_rate").iterrows():
                bud = float(r["refresh_rate"]) * 100
                if bud >= 99.9:
                    continue                                    # full-compute artifact
                fmse = float(np.interp(bud, fb, fms))
                print(f"  {s:20s} @{bud:4.1f}%  adaptive {r['mse_vs_full_compute']:8.3f}  "
                      f"fixed {fmse:8.3f}  ratio {fmse/r['mse_vs_full_compute']:.2f}")

        summary = heur_analysis(df, tag)
    finally:
        sys.stdout = old
        log.close()
    return summary

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[4])
    ap.add_argument("--base", default=None,
                    help="override base csv for every seed (else BASE_CSV_BY_SEED)")
    ap.add_argument("--families", nargs="+", default=None, choices=list(HEURS))
    ap.add_argument("--videos", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--local", default=None,
                    help="dir with the *_raw_24fps.mp4 clips; skips HF entirely")
    args = ap.parse_args()
    if args.verify:
        base = args.base or BASE_CSV_BY_SEED[args.seeds[0]]
        verify(args.seeds[0], args.families, base, args.local)
        return

    world = max(1, torch.cuda.device_count())
    print(f"{world} GPU(s) | seeds {args.seeds} | clips {args.local or 'HF'} | "
          f"resume {args.resume}", flush=True)
    all_merged, summary = [], []
    for seed in args.seeds:
        base_csv = args.base or BASE_CSV_BY_SEED[seed]
        print(f"\n================ seed {seed} | base {os.path.basename(base_csv)} ================",
              flush=True)
        plan = build_plan(base_csv, args.videos)
        if not args.resume:
            for g in range(world):                              # stale partials guard
                f = f"heur_gpu{g}_s{seed}.csv"
                if os.path.exists(f):
                    os.remove(f)
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=worker,
                             args=(g, world, plan, args.families, args.resume, seed, args.local))
                 for g in range(world)]
        for p in procs: p.start()
        for p in procs: p.join()

        per_gpu = []
        for g in range(world):
            f = f"heur_gpu{g}_s{seed}.csv"
            if os.path.exists(f) and os.path.getsize(f) > 0:
                per_gpu.append(pd.read_csv(f))
            else:
                print(f"[warn] {f} missing/empty -- every video failed on gpu{g} "
                      f"(loader/404?); see worker traceback above", flush=True)
        if not per_gpu:
            print(f"[abort] seed {seed}: no results produced; skipping", flush=True)
            continue
        new = pd.concat(per_gpu, ignore_index=True)
        new = new.drop_duplicates(subset=["mode", "setting", "filename"], keep="last")
        base = pd.read_csv(base_csv)

        # regression check: e_t probe vs base (validates seed<->csv mapping!)
        a = new[new["mode"] == "meta"][["filename", "mse_vs_full_compute"]] \
                .rename(columns={"mse_vs_full_compute": "e_new"})
        b = base[base["mode"] == "meta"][["filename", "mse_vs_full_compute"]] \
                .rename(columns={"mse_vs_full_compute": "e_base"})
        mrg = a.merge(b, on="filename")
        if len(mrg):
            rel = (mrg["e_new"] - mrg["e_base"]).abs() / mrg["e_base"].abs().clip(lower=1e-9)
            ok = rel.max() < 1e-3
            print(f"[regression] seed {seed} e_t probe vs base: worst rel diff "
                  f"{rel.max():.2e}" + ("  OK" if ok else
                  "  [WARN] protocol/seed mismatch -- check the seed<->csv mapping!"),
                  flush=True)

        df = pd.concat([base, new], ignore_index=True)
        df = df.drop_duplicates(subset=["mode", "setting", "filename"], keep="first")
        df["seed"] = seed
        out_csv = f"{OUT_BASE}_s{seed}_with_heur.csv"
        df.to_csv(out_csv, index=False)
        print(f"merged {len(df)} rows (+{(new['mode'] == 'heur').sum()} heur, "
              f"{new['filename'].nunique()} videos) -> {out_csv}", flush=True)
        all_merged.append(df.copy())

        summary.extend(run_analysis(df, f"davis_dpt_s{seed}",
                                    f"analysis_davis_dpt_s{seed}.txt"))

    if len(all_merged) > 1:                       # pooled 3-seed = the Table 4 number
        pool = pd.concat(all_merged, ignore_index=True)
        pool["video"] = pool["filename"].map(video_of) + "|s" + pool["seed"].astype(str)
        summary.extend(run_analysis(pool, "davis_dpt_3seeds_pooled",
                                    "analysis_davis_dpt_pooled.txt"))

    if summary:
        pd.DataFrame(summary).to_csv(HEUR_SUMMARY, index=False)
        print(f"wrote {HEUR_SUMMARY} | verdict LEARNED iff learned_over_heur<1 "
              f"AND heur_over_learned>1", flush=True)

if __name__ == "__main__":
    main()
