import os
os.makedirs("/kaggle/working/torch_kernel_cache", exist_ok=True)
os.environ["TORCH_KERNEL_CACHE_DIR"] = "/kaggle/working/torch_kernel_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"

import torch
import random
from soap import SOAP
import math, csv, argparse
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch.distributed as dist
from dataclasses import dataclass
from safetensors.torch import save_file
from model import StreamingNet, block_flow
from dataset_synth import HFStreamingVideos
from huggingface_hub import hf_hub_download
from huggingface_hub import HfApi, create_repo

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_REPO_ID = "yousefg/mirage"

MODELS = {
    "segformer-b0":    ("nvidia/segformer-b0-finetuned-ade-512-512", "segmentation", 512),
    "segformer-b5":    ("nvidia/segformer-b5-finetuned-ade-640-640", "segmentation", 640),
    "dpt-large":       ("Intel/dpt-large",                           "depth",        384),
    "da3-large":       ("depth-anything/DA3-LARGE-1.1",              "depth",        504),
}

def load_core(name, task=None, size=None, device="cuda"):
    """any HF dense prediction model -> (core_fn, state_ch, size)"""
    if name in MODELS:
        repo, task, size = MODELS[name]
    
    _mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    _std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    if task == "segmentation":
        from transformers import SegformerForSemanticSegmentation
        m = SegformerForSemanticSegmentation.from_pretrained(repo, torch_dtype=torch.float16).to(device)
        state_ch = m.config.num_labels
        def post(raw, hw):
            return F.interpolate(raw.logits.float(), size=hw, mode="bilinear", align_corners=False)
    elif task == "depth":
        from transformers import AutoModelForDepthEstimation
        m = AutoModelForDepthEstimation.from_pretrained(repo, torch_dtype=torch.float16).to(device)
        state_ch = 1
        def post(raw, hw):
            d = raw.predicted_depth
            if d.dim() == 3: d = d.unsqueeze(1)
            return F.interpolate(d.float(), size=hw, mode="bilinear", align_corners=False)

    elif task == "da3":
        from depth_anything_3.api import DepthAnything3
        m = DepthAnything3.from_pretrained(repo).to(device)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        state_ch = 1
        net = m.model
        dtype = torch.float16

        def core_fn(x):
            B0 = x.shape[0]
            x5 = x.reshape(B0, 1, *x.shape[1:])
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype):
                out = net(x5, None, None, [], False, False, "first")
            d = out["depth"]
            if d.dim() == 5:
                d = d[..., 0] if d.shape[-1] == 1 else d[:, :, 0]
            d = d[:, 0].float()
            ixt = out.get("intrinsics")
            if ixt is not None:
                focal = ((ixt[..., 0, 0] + ixt[..., 1, 1]) / 2.0).reshape(B0)
                d = d * (focal / 300.0).view(B0, 1, 1)
            return d.unsqueeze(1)                     

        return core_fn, state_ch, size, name

    m = torch.compile(m, dynamic=False)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)

    def core_fn(x):
        return post(m(x.half()), x.shape[-2:])
    return core_fn, state_ch, size, name

@dataclass
class MirageReturn:
    clean_img: torch.Tensor
    loss: torch.Tensor = None
    stats: dict = None
    state: dict = None

def coverage_decide(max_skip):
    def decide(gap, r):               
        if gap < max_skip:
            return torch.zeros_like(r, dtype=torch.bool)
        return torch.ones_like(r, dtype=torch.bool)
    return decide

def policy_decide(tau=0.5, max_gap=8):
    return lambda gap, r: (r > tau) | (gap >= max_gap)

def forward_pass_streaming(noisy_batch, model, device, state=None,
                           decide=None, price_ref=1.0, call_loss=True):
    """decide(gap, r) -> (B,1,1,1) bool tensor. Defaults to the deployed rule.
    Phase logic lives in train(); this function only executes the rule."""
    if decide is None:
        decide = lambda gap, r: (r > 0.5) | (gap >= 8)

    B, T, C, H, W = noisy_batch.shape
    frames = noisy_batch.to(device, non_blocking=True).float()
    if frames.max() > 1.5:
        frames = frames / 255.0
    f = model.resize(frames.view(B*T, C, H, W)).view(B, T, C, model.size, model.size)

    gap = 0 if state is None else state["gap"]
    if state is None:
        g_ref = frame_prev = acc_flow = acc_drift = None
    else:
        g_ref, frame_prev = state["g_ref"], state["frame_prev"]
        acc_flow, acc_drift = state["acc_flow"], state["acc_drift"]

    recon = torch.zeros((), device=device)
    gate_l = torch.zeros((), device=device)
    n_dec = n_skip = 0
    e_logs, drift_vals, cleaned = [], [], []

    teachers = model.run_core(f.reshape(B*T, C, model.size, model.size)) \
                  .view(B, T, model.state_ch, model.size, model.size)

    for t in range(T):
        ft = f[:, t]; teacher = teachers[:, t]
        if teacher.is_inference():
            teacher = teacher.clone()
        z = (ft - frame_prev).abs() if frame_prev is not None else None
        flow, conf = block_flow(frame_prev, ft) if frame_prev is not None else (None, None)

        if g_ref is None:
            g = teacher
            refresh = torch.ones(B, 1, 1, 1, device=device, dtype=torch.bool)
            g_ref = teacher
            acc_flow = torch.zeros(B, 2, model.size, model.size, device=device)
            acc_drift = torch.zeros(B, device=device)
        else:
            r = model.gate(model.gate_in(z, flow, acc_flow, conf, acc_drift))

            hard_acc = acc_flow + flow
            g_anchor = model.warp(g_ref, hard_acc)
            delta, M = model.updater(z, g_anchor)
            prop = g_anchor + M * delta

            # label: true cost of skipping THIS frame (action-independent)
            with torch.no_grad():
                scale2 = teacher.std().clamp_min(1e-3) ** 2
                e_t = (F.mse_loss(prop, teacher) / scale2).clamp(max=30.0)
                tgt = torch.sigmoid(3.0 * (torch.log1p(e_t) - price_ref))
                e_logs.append(math.log1p(e_t.item()))
            gate_l = gate_l + F.binary_cross_entropy(
                r.clamp(1e-4, 1 - 1e-4),
                tgt.clamp(1e-4, 1 - 1e-4).view(1, 1, 1, 1).expand(B, 1, 1, 1))
            n_dec += 1

            refresh = decide(gap, r)
            g = torch.where(refresh, teacher, prop)

            g_ref = torch.where(refresh, teacher, g_ref)
            acc_flow = torch.where(refresh, torch.zeros_like(hard_acc), hard_acc)
            d_step = (M * delta).detach().abs().mean((1, 2, 3)) / model.drift_scale
            acc_drift = torch.where(refresh.view(-1), torch.zeros_like(d_step),
                                    acc_drift + d_step)

            if call_loss:
                scale2 = teacher.std().clamp_min(1e-3) ** 2
                recon = recon + (F.mse_loss(g, teacher) / scale2).clamp(max=30.0)
                if not bool(refresh.view(-1)[0]):
                    n_skip += 1

        cleaned.append(g); drift_vals.append(acc_drift)
        gap = 0 if bool(refresh.view(-1)[0]) else gap + 1
        frame_prev = ft

    cleaned = torch.stack(cleaned, dim=1)
    if call_loss:
        loss = recon / max(n_skip, 1) + gate_l / max(n_dec, 1)
        stats = {"recon": (recon / max(n_skip, 1)).item(),
                 "gate_bce": (gate_l / max(n_dec, 1)).item(),
                 "refresh": 1.0 - n_skip / max(n_dec, 1),
                 "e_med": sorted(e_logs)[len(e_logs) // 2] if e_logs else price_ref,
                 "drift_p90": torch.stack(drift_vals).quantile(0.9).item()}
    else:
        loss, stats = None, None
    return MirageReturn(cleaned, loss, stats,
        {"g_ref": g_ref, "frame_prev": frame_prev,
         "acc_flow": acc_flow, "acc_drift": acc_drift, "gap": gap})

@torch.no_grad()
def hard_eval_video(model, frames01, tau=None, interval=None, max_gap=None, chunk=4):
    """true inference path. returns (mse vs full-compute, refresh rate)."""
    B, T, C, H, W = frames01.shape
    flat = model.resize(frames01.reshape(B * T, C, H, W)) \
                .view(B, T, C, model.size, model.size)

    model.reset()
    gate_tau = float("inf") if interval is not None else tau
    gap, se, n = 0, 0.0, 0

    for t0 in range(0, T, chunk):
        t1 = min(t0 + chunk, T)
        gs = []
        for t in range(t0, t1):
            k = interval if interval is not None else max_gap
            force = (k is not None and gap >= k - 1)
            g, refreshed = model.step(frames01[:, t], force_refresh=force, tau=gate_tau)
            gs.append(g)
            gap = 0 if refreshed else gap + 1
        g_chunk = torch.stack(gs, dim=1).reshape(-1, model.state_ch, model.size, model.size)
        full_chunk = model.run_core(flat[:, t0:t1].reshape(-1, C, model.size, model.size))
        se = se + F.mse_loss(g_chunk, full_chunk, reduction="sum")
        n += g_chunk.numel()
    return (se / n).item(), model.core_calls / T

def normalized_float(x):
    x = x.float()
    return x / 255.0 if x.max() > 1.5 else x

def train():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="segformer-b0")
    ap.add_argument("--task", default=None)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--target-r", type=float, default=0.35)
    ap.add_argument("--eval-videos", type=int, default=8)
    ap.add_argument("--num-samples", type=int, default=1_000)
    ap.add_argument("--max-frames", type=int, default=16)
    args = ap.parse_args()

    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group(backend="nccl", world_size=world_size, rank=local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    SEED = 1234
    torch.manual_seed(SEED)
    rng = random.Random(SEED)

    core_fn, state_ch, size, name = load_core(args.model, args.task, args.size, device=f"cuda:{local_rank}")
    model = StreamingNet(core_fn, state_ch, size, tau=0.5, up_base=64).to(device)

    chunk = args.chunk or (4 if state_ch <= 8 else 2)
    save_name = f"ip_{name}.safetensors"

    dataset = HFStreamingVideos("Mhara/kinetics400", mode="paths", size=512, max_frames=args.max_frames,
                                augment=True, token=HF_TOKEN,
                                rank=local_rank, world=world_size,
                                filter_fn=lambda p: p.startswith("train/"))

    val_dataset = HFStreamingVideos("emirkisa/DAVIS-2017-480p-mp4", mode="paths",
                                    size=512, max_frames=None, augment=False, token=HF_TOKEN,
                                    rank=local_rank, world=world_size,
                                    filter_fn=lambda p: "_raw_" in p)

    loader_args = {
        "pin_memory": True, "num_workers": 4, "prefetch_factor": 4, "batch_size": 1
    }
    dataset = torch.utils.data.DataLoader(dataset, **loader_args)
    val_dataset = torch.utils.data.DataLoader(val_dataset, **loader_args, shuffle=False)

    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        if not p.requires_grad: continue
        (no_decay if p.ndim <= 1 or "bias" in n_ else decay).append(p)

    optimizer = SOAP([{"params": decay, "weight_decay": 1e-3, "lr": 1e-3},
                      {"params": no_decay, "weight_decay": 0.0, "lr": 1e-3}])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    trainable = [p for p in model.parameters() if p.requires_grad]

    TAU_SWEEP = [0.1, 0.25, 0.5]
    INTERVALS = [2, 4, 8]
    MAX_GAPS = [4, 8]
    TRAINING_SAMPLES = args.num_samples
    best_val = None

    DAGGER_START = 3
    EXPLORE_P    = 0.3
    price_ref = 0.5
    mode_ema = {"sched": None, "policy": None}
    mode_cnt = {"sched": 0, "policy": 0}

    if local_rank == 0:
        print(f"adaptive I/P on {name} | state_ch {state_ch} | size {size} | "
              f"wrapper params {model.count_parameters():,}", flush=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        smoothed = None

        for i, (path, img) in enumerate(dataset):
            T = img.shape[1]

            if epoch < DAGGER_START or rng.random() < EXPLORE_P:
                decide, mode = coverage_decide(rng.randint(1, 8)), "sched"
            else:
                decide, mode = policy_decide(), "policy"

            n_seg = max(1, math.ceil(T / chunk))
            state = None
            optimizer.zero_grad()
            for t0 in range(0, T, chunk):
                out = forward_pass_streaming(img[:, t0:t0 + chunk], model, device,
                                             state=state, decide=decide, price_ref=price_ref)
                state = out.state
                (out.loss / n_seg).backward()
            out.state = None

            nan_flag = torch.zeros(1, device=device)
            for p in trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                elif not torch.isfinite(p.grad).all():
                    nan_flag.fill_(1.0)

            dist.all_reduce(nan_flag, op=dist.ReduceOp.MAX)
            if nan_flag.item() > 0:
                print(f"[skip] nan at epoch {epoch} step {i}")
                optimizer.zero_grad()
                continue
            
            # averaging over the world_size due to not using model(x)
            for p in trainable:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= world_size
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            optimizer.step()
            optimizer.zero_grad()

            price_ref = max(0.95 * price_ref + 0.05 * out.stats["e_med"], 0.05)

            vals = (out.stats["gate_bce"], out.stats["recon"], out.stats["refresh"])
            mode_ema[mode] = vals if mode_ema[mode] is None else \
                tuple(0.95 * a + 0.05 * b for a, b in zip(mode_ema[mode], vals))
            mode_cnt[mode] += 1

            loss = out.loss.detach().item()
            smoothed = loss if smoothed is None else smoothed * 0.95 + 0.05 * loss

            if i + 1 >= TRAINING_SAMPLES:
                break

        if local_rank == 0:
            s_, p_ = mode_ema["sched"], mode_ema["policy"]
            s_txt = f"bce[s] {s_[0]:.4f} recon[s] {s_[1]:.5f}" if s_ is not None else "sched: n/a"
            p_txt = (f"bce[p] {p_[0]:.4f} recon[p] {p_[1]:.5f} refresh[p] {p_[2]:.3f}"
                     if p_ is not None else "policy: n/a (coverage epochs)")
            print(f"Epoch {epoch} | Loss: {smoothed:.5f} | videos s/p {mode_cnt['sched']}/{mode_cnt['policy']} | "
                  f"{s_txt} | {p_txt} | e_med {out.stats['e_med']:.2f} | price {price_ref:.2f}", flush=True)
        scheduler.step()

        pr = torch.tensor([price_ref], device=device)
        dist.all_reduce(pr, op=dist.ReduceOp.SUM); pr /= world_size
        price_ref = pr.item()

        model.eval()
        agg = {}
        with torch.no_grad():
            for i, (path, img) in enumerate(val_dataset):
                if i >= args.eval_videos:
                    break
                if i % world_size != local_rank:
                    continue
                frames = normalized_float(img.to(device, non_blocking=True))
                for tau in TAU_SWEEP:
                    mt, rr = hard_eval_video(model, frames, tau=tau, chunk=chunk)
                    agg.setdefault(("learned", tau), []).append((mt, rr))
                for k in INTERVALS:
                    mt, rr = hard_eval_video(model, frames, interval=k, chunk=chunk)
                    agg.setdefault(("fixed", k), []).append((mt, rr))

        gathered = [None] * world_size
        dist.all_gather_object(gathered, agg)
        if local_rank == 0:
            for g_ in gathered:
                for key, val in g_.items():
                    agg.setdefault(key, []).extend(val)
            for key in sorted(agg.keys(), key=lambda k: k[0]):
                vals = agg[key]
                mt = sum(v[0] for v in vals) / len(vals)
                rr = sum(v[1] for v in vals) / len(vals)
                print(f"  [{key[0]:>6}] {key[1]:>3}: vs-teacher {mt:.6f} | "
                      f"refresh {100 * rr:5.1f}%", flush=True)
            val_m = sum(v[0] for v in agg[("learned", 0.5)]) / len(agg[("learned", 0.5)])
            if best_val is None or val_m < best_val:
                best_val = val_m
                save_file(model.state_dict(), "model_best.safetensors")
        dist.barrier()
        model.train()

    # final benchmark sweep
    if local_rank == 0:
        rows = []
        model.eval()
        with torch.no_grad():
            for i, (path, img) in enumerate(val_dataset):
                if i >= 30: break
                frames = normalized_float(img.to(device, non_blocking=True))
                
                # pure learned (no inference safety)
                for tau in TAU_SWEEP:
                    mt, rr = hard_eval_video(model, frames, tau=tau, chunk=chunk)
                    rows.append(("learned", f"tau={tau}", path, mt, rr))
                    
                # pure fixed scheduler
                for k in INTERVALS:
                    mt, rr = hard_eval_video(model, frames, interval=k, chunk=chunk)
                    rows.append(("fixed", f"every={k}", path, mt, rr))
                    
                # hybrid (Learned + Max Gap)
                for tau in TAU_SWEEP:
                    for mg in MAX_GAPS:
                        mt, rr = hard_eval_video(model, frames, tau=tau, max_gap=mg, chunk=chunk)
                        rows.append(("hybrid", f"tau={tau}|max_gap={mg}", path, mt, rr))

        with open(f"ip_benchmark-{name}.csv", "w", newline="") as fcsv:
            w = csv.writer(fcsv)
            w.writerow(["mode", "setting", "filename", "mse_vs_full_compute", "refresh_rate"])
            w.writerows(rows)

        plt.figure(figsize=(7, 5))
        for mode in ("learned", "fixed"):
            pts = sorted((100 * r[4], r[3]) for r in rows if r[0] == mode)
            plt.plot([p[0] for p in pts], [p[1] for p in pts], "o-",
                     label={"learned": "learned gate", "fixed": "fixed interval"}[mode])
        plt.xlabel("core calls (% of frames)"); plt.ylabel("MSE vs full-compute output")
        plt.legend(); plt.grid(alpha=0.3)
        plt.savefig("ip_curve.png", dpi=120)

        save_file(model.state_dict(), save_name)
        api = HfApi(token=HF_TOKEN)
        create_repo(HF_REPO_ID, token=HF_TOKEN, exist_ok=True, repo_type="model")
        for f_ in (save_name, f"ip_benchmark-{name}.csv"):
            api.upload_file(path_or_fileobj=f_, path_in_repo=os.path.basename(f_),
                            repo_id=HF_REPO_ID, token=HF_TOKEN)
        print(f"saved {save_name}, ip_benchmark.csv, ip_curve.png", flush=True)

    dist.destroy_process_group()

if __name__ == "__main__":
    train()
