import os
os.makedirs("/kaggle/working/torch_kernel_cache", exist_ok=True)
os.environ["TORCH_KERNEL_CACHE_DIR"] = "/kaggle/working/torch_kernel_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TQDM_DISABLE"] = "1"

import torch
from soap import SOAP
import math, csv, argparse
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch.distributed as dist
from dataclasses import dataclass
from safetensors.torch import save_file
from model import StreamingNet, block_flow
from dataset_synth import HFStreamingVideos
from huggingface_hub import HfApi, create_repo

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_REPO_ID = "yousefg/mirage"

MODELS = {
    "segformer-b0":    ("nvidia/segformer-b0-finetuned-ade-512-512", "segmentation", 512),
    "segformer-b5":    ("nvidia/segformer-b5-finetuned-ade-640-640", "segmentation", 640),
    "dpt-large":       ("Intel/dpt-large",                           "depth",        384),
    "da3-giant":       ("depth-anything/DA3-GIANT-1.1",              "da3",          518),
    "moge-3-vitl":     ("Ruicheng/moge-3-vitl",                      "geometry",     518),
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
        # pip install: git clone https://github.com/ByteDance-Seed/depth-anything-3 && pip install -e .
        from depth_anything_3.api import DepthAnything3
        m = DepthAnything3.from_pretrained(repo)
        m = m.to(dtype=torch.float16)
        m = torch.compile(m, dynamic=False)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        state_ch = 1

        def core_fn(x):
            x_raw = (x * _std.to(x.device) + _mean.to(x.device)).clamp(0, 1)
            imgs = [img.permute(1, 2, 0).cpu().numpy() for img in x_raw]
            pred = m.inference(imgs)
            depth = pred.depth
            if not isinstance(depth, torch.Tensor):
                depth = torch.from_numpy(depth)
            if depth.dim() == 2:   depth = depth.unsqueeze(0).unsqueeze(0)
            elif depth.dim() == 3: depth = depth.unsqueeze(1)
            depth = depth.to(x.device).float()
            if depth.shape[-2:] != x.shape[-2:]:
                depth = F.interpolate(depth, size=x.shape[-2:],
                                      mode="bilinear", align_corners=False)
            return depth
        return core_fn, state_ch, size, name

    elif task == "geometry":
        # MoGe-3: metric point maps, normal maps, FOV
        # pip install: git clone https://github.com/microsoft/MoGe && pip install -e .
        from moge.model.v3 import MoGeModel
        m = MoGeModel.from_pretrained(repo)
        m = m.to(dtype=torch.float16)
        m = torch.compile(m, dynamic=False)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        state_ch = 3

        def core_fn(x):
            x_raw = (x * _std.to(x.device) + _mean.to(x.device)).clamp(0, 1)
            imgs = [img for img in x_raw]
            out = m.infer(imgs)
            pts = torch.stack([torch.from_numpy(o["points"]).permute(2, 0, 1) for o in out])
            pts = pts.to(x.device).float()
            if pts.shape[-2:] != x.shape[-2:]:
                pts = F.interpolate(pts, size=x.shape[-2:],
                                    mode="bilinear", align_corners=False)
            return pts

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

def forward_pass_streaming(noisy_batch, model, device, state=None, call_loss=True,
                           teacher_prob=0.0, lambda_budget=0.1, target_r=0.35):
    B, T, C, H, W = noisy_batch.shape
    frames = noisy_batch.to(device, non_blocking=True).float()
    if frames.max() > 1.5:
        frames = frames / 255.0
    f = model.resize(frames.view(B * T, C, H, W)).view(B, T, C, model.size, model.size)

    if state is None:
        g_ref = cleaned_hat_prev = frame_prev = None
        acc_flow = acc_drift = None
    else:
        g_ref = state["g_ref"]; cleaned_hat_prev = state["cleaned_hat_prev"]
        frame_prev = state["frame_prev"]; acc_flow = state["acc_flow"]
        acc_drift = state["acc_drift"]

    recon = budget = 0.0; budget_count = 0; refresh_sum = 0.0; cleaned_frames = []
    drift_vals = []
    teachers = model.run_core(f.reshape(B * T, C, model.size, model.size)) \
                  .view(B, T, model.state_ch, model.size, model.size)

    # rolling state, teacher = frozen core's own output (label-free, universal)
    for t in range(T):
        ft = f[:, t]
        z = (ft - frame_prev).abs() if frame_prev is not None else torch.zeros_like(ft)
        flow, conf = block_flow(frame_prev, ft) if frame_prev is not None else (None, None)
        teacher = teachers[:, t]
        first = g_ref is None

        if first:
            r = torch.ones(B, 1, 1, 1, device=device)
            g = teacher
            refresh = torch.ones(B, 1, 1, 1, device=device, dtype=torch.bool)
        else:
            r = model.gate(model.gate_in(z, flow, acc_flow, conf, acc_drift))
            tp = teacher_prob if model.training else 0.0
            use_teacher = torch.rand(B, 1, 1, 1, device=device) < tp

            # we accumulate all the the previous flows because of tiny errors from bilinear inter
            hard_acc = acc_flow + flow
            anchor = torch.where(use_teacher, cleaned_hat_prev, g_ref)
            acc = torch.where(use_teacher, flow, hard_acc)

            g_anchor = model.warp(anchor, acc)
            delta, M = model.updater(z, g_anchor)
            prop = g_anchor + M * delta
            g = r * teacher + (1 - r) * prop
            refresh = r > target_r
            g_ref = torch.where(refresh, teacher, g_ref)
            acc_flow = torch.where(refresh, torch.zeros_like(hard_acc), hard_acc)

            # accumulate the residual's own work since the last refresh.
            d_step = (M * delta).detach().abs().mean((1, 2, 3)) / model.drift_scale
            acc_drift = torch.where(refresh.view(-1),
                                     torch.zeros_like(d_step), acc_drift + d_step)

        cleaned_frames.append(g)
        if call_loss:
            if not hasattr(model, "teacher_scale") or model.teacher_scale is None:
                with torch.no_grad():
                    model.teacher_scale = teacher.std().clamp_min(1e-6).item()
            recon = recon + F.mse_loss(g, teacher) / (model.teacher_scale ** 2)
            refresh_sum = refresh_sum + refresh.sum()
            if not first:
                budget = budget + r.mean()
                budget_count += 1

        if first:
            g_ref = teacher
            acc_flow = torch.zeros(B, 2, model.size, model.size, device=device)
            acc_drift = torch.zeros(B, device=device)
        drift_vals.append(acc_drift)
        cleaned_hat_prev = teacher
        frame_prev = ft

    cleaned = torch.stack(cleaned_frames, dim=1)
    loss, stats = None, None
    if call_loss:
        recon_mean = recon / T
        avg_r = budget / max(budget_count, 1)
        loss = recon_mean + lambda_budget * torch.relu(avg_r - target_r)
        stats = {"recon": recon_mean.item(), "avg_r": avg_r.item(),
                 "refresh_rate": (refresh_sum / T).item(),
                 "drift_p90": torch.stack(drift_vals).quantile(0.9).item(),
                 "teacher_prob": teacher_prob}

    return MirageReturn(cleaned, loss, stats,
        state={"g_ref": g_ref, "cleaned_hat_prev": cleaned_hat_prev,
               "frame_prev": frame_prev, "acc_flow": acc_flow,
               "acc_drift": acc_drift})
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
    ap.add_argument("--lambda-budget", type=float, default=0.1)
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
    torch.manual_seed(1234)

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

    TAU_SWEEP = [0.3, 0.5, 0.7] 
    INTERVALS = [2, 4, 8]
    MAX_GAPS = [4, 8]
    TEACHER_DECAY = args.epochs - 1
    TRAINING_SAMPLES = args.num_samples
    best_val = None

    if local_rank == 0:
        print(f"adaptive I/P on {name} | state_ch {state_ch} | size {size} | "
              f"wrapper params {model.count_parameters():,}", flush=True)

    for epoch in range(1, args.epochs + 1):
        teacher_prob = max(0.0, 1.0 - (epoch - 1) / float(TEACHER_DECAY))
        model.train()
        smoothed = None

        for i, (path, img) in enumerate(dataset):
            T = img.shape[1]
            n_seg = max(1, math.ceil(T / chunk))
            state = None
            optimizer.zero_grad()
            for t0 in range(0, T, chunk):
                out = forward_pass_streaming(img[:, t0:t0 + chunk], model, device,
                                             state=state, teacher_prob=teacher_prob,
                                             lambda_budget=args.lambda_budget,
                                             target_r=args.target_r)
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

            loss = out.loss.detach().item()
            smoothed = loss if smoothed is None else smoothed * 0.95 + 0.05 * loss

            if i + 1 >= TRAINING_SAMPLES:
                break

        if local_rank == 0:
            s = out.stats
            print(f"Epoch {epoch} | Loss: {smoothed:.5f} | "
                  f"recon: {s['recon']:.5f} | avg_r: {s['avg_r']:.3f} | tp: {teacher_prob:.2f} | drift_p90: {s['drift_p90']:.3f}", flush=True)
        scheduler.step()

        # hard inference eval: learned gate vs fixed schedule, matched budgets
        model.eval()
        agg = {}
        with torch.no_grad():
            for i, (path, img) in enumerate(val_dataset):
                if i >= args.eval_videos:
                    break
                if i % world_size != local_rank:
                    continue
                frames = normalized_float(img.to(device, non_blocking=True))
                for tau in TAUS:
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
