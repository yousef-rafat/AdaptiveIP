import os
os.makedirs("/kaggle/working/torch_kernel_cache", exist_ok=True)
os.environ["TORCH_KERNEL_CACHE_DIR"] = "/kaggle/working/torch_kernel_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import math, csv, argparse
import torch
import torch.nn.functional as F
import torch.distributed as dist
import matplotlib.pyplot as plt
from soap import SOAP
from dataclasses import dataclass
from dataset_synth import MirageDataset
from safetensors.torch import save_file
from model import StreamingNet
from huggingface_hub import HfApi, create_repo

HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_REPO_ID = "yousefg/mirage"

MODELS = {
    "segformer-b0":    ("nvidia/segformer-b0-finetuned-ade-512-512", "segmentation", 512),
    "segformer-b5":    ("nvidia/segformer-b5-finetuned-ade-640-640", "segmentation", 640),
    "dpt-large":       ("Intel/dpt-large",                            "depth",        384),
    "depth-anything-l":("depth-anything/Depth-Anything-V2-Large-hf",  "depth",        518),
}

def load_core(name, task=None, size=None):
    """any HF dense prediction model -> (core_fn, state_ch, size)"""
    if name in MODELS:
        repo, task, size = MODELS[name]
    assert task and size, "unknown model: pass --task and --size"

    if task == "segmentation":
        from transformers import SegformerForSemanticSegmentation
        m = SegformerForSemanticSegmentation.from_pretrained(repo, torch_dtype=torch.float16)
        state_ch = m.config.num_labels
        def post(raw, hw):
            return F.interpolate(raw.logits.float(), size=hw, mode="bilinear", align_corners=False)
    elif task == "depth":
        from transformers import AutoModelForDepthEstimation
        m = AutoModelForDepthEstimation.from_pretrained(repo, torch_dtype=torch.float16)
        state_ch = 1
        def post(raw, hw):
            d = raw.predicted_depth
            if d.dim() == 3: d = d.unsqueeze(1)
            return F.interpolate(d.float(), size=hw, mode="bilinear", align_corners=False)
    else:
        raise ValueError(f"unsupported task: {task}")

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
        g_prev = cleaned_hat_prev = frame_prev = None
    else:
        g_prev = state["g_prev"]; cleaned_hat_prev = state["cleaned_hat_prev"]
        frame_prev = state["frame_prev"]

    recon = budget = 0.0; budget_count = 0; cleaned_frames = []

    # rolling state, teacher = frozen core's own output (label-free, universal)
    for t in range(T):
        ft = f[:, t]
        z = (ft - frame_prev).abs() if frame_prev is not None else torch.zeros_like(ft)
        teacher = model.run_core(ft)                      # full-compute reference, detached
        r = model.gate(z)

        if g_prev is None:
            r = torch.ones(B, 1, 1, 1, device=device)
            g = teacher
        else:
            tp = teacher_prob if model.training else 0.0
            use_teacher = torch.rand(B, 1, 1, 1, device=device) < tp
            g_prev_choice = torch.where(use_teacher, cleaned_hat_prev, g_prev)

            delta, M = model.updater(z, g_prev_choice)
            g = r * teacher + (1 - r) * (g_prev_choice + M * delta)

        cleaned_frames.append(g)
        if call_loss:
            recon = recon + F.mse_loss(g, teacher)
            if g_prev is not None:
                budget = budget + r.mean()
                budget_count += 1

        g_prev = g.detach()
        cleaned_hat_prev = teacher
        frame_prev = ft

    cleaned = torch.stack(cleaned_frames, dim=1)
    if call_loss:
        recon_mean = recon / T
        avg_r = budget / max(budget_count, 1)
        loss = recon_mean + lambda_budget * torch.relu(avg_r - target_r)
        stats = {"recon": recon_mean.item(), "avg_r": avg_r.item(), "teacher_prob": teacher_prob}
        return MirageReturn(cleaned, loss, stats,
            state={"g_prev": g_prev, "cleaned_hat_prev": cleaned_hat_prev,
                   "frame_prev": frame_prev})
    return MirageReturn(cleaned,
        state={"g_prev": g_prev, "cleaned_hat_prev": cleaned_hat_prev,
               "frame_prev": frame_prev})

@torch.no_grad()
def hard_eval_video(model, frames01, tau=None, interval=None):
    """true inference path. returns (mse vs full-compute, refresh rate)."""
    B, T = frames01.shape[:2]
    full = torch.stack([model.run_core(model.resize(frames01[:, t])) for t in range(T)], 1)

    model.reset()
    if tau is not None:
        model.tau = tau
    outs = []
    for t in range(T):
        force = (interval is not None) and (t % interval == 0)
        g, _ = model.step(frames01[:, t], force_refresh=force)
        outs.append(g)
    out = torch.stack(outs, 1)
    return F.mse_loss(out.float(), full).item(), model.core_calls / T

def to01(x):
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
    args = ap.parse_args()

    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group(backend="nccl", world_size=world_size, rank=local_rank)
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    core_fn, state_ch, size, name = load_core(args.model, args.task, args.size)
    model = StreamingNet(core_fn, state_ch, size, tau=0.5).to(device)
    chunk = args.chunk or (4 if state_ch <= 8 else 2)
    save_name = f"ip_{name}.safetensors"

    # any video dataset works now; moiré set is just footage
    data_path = ("/kaggle/input/datasets/yousefr/vid-moire-iphone/train/target",
                 "/kaggle/input/datasets/yousefr/vid-moire-iphone/train/source")
    val_path = ("/kaggle/input/datasets/yousefr/vid-moire-iphone/test/target",
                "/kaggle/input/datasets/yousefr/vid-moire-iphone/test/source")

    dataset = MirageDataset(data_path, size=1024, is_video=True, ram_cache_gigs=13.0,
                            world_size=world_size, local_rank=local_rank, agument=True)
    val_dataset = MirageDataset(val_path, size=1024, is_video=True, ram_cache_gigs=0.0,
                                world_size=world_size, local_rank=local_rank, agument=False)
    train_sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True)
    loader_args = {"pin_memory": True, "num_workers": 4, "persistent_workers": True,
                   "prefetch_factor": 4, "batch_size": 1}
    dataset = torch.utils.data.DataLoader(dataset, **loader_args, sampler=train_sampler)
    val_dataset = torch.utils.data.DataLoader(val_dataset, **loader_args, shuffle=False)

    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        if not p.requires_grad: continue
        (no_decay if p.ndim <= 1 or "bias" in n_ else decay).append(p)
    optimizer = SOAP([{"params": decay, "weight_decay": 1e-3, "lr": 1e-3},
                      {"params": no_decay, "weight_decay": 0.0, "lr": 1e-3}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    trainable = [p for p in model.parameters() if p.requires_grad]

    TAUS = [0.3, 0.5, 0.7]
    INTERVALS = [2, 3, 4, 6, 8, 12]
    TEACHER_DECAY = 5
    best_val = None

    if local_rank == 0:
        print(f"adaptive I/P on {name} | state_ch {state_ch} | size {size} | "
              f"wrapper params {model.count_parameters():,}", flush=True)

    for epoch in range(1, args.epochs + 1):
        train_sampler.set_epoch(epoch)
        teacher_prob = max(0.0, 1.0 - (epoch - 1) / float(TEACHER_DECAY))
        model.train()
        smoothed = None

        for i, (_, noisy_img) in enumerate(dataset):
            T = noisy_img.shape[1]
            n_seg = max(1, math.ceil(T / chunk))
            state = None
            optimizer.zero_grad()
            for t0 in range(0, T, chunk):
                out = forward_pass_streaming(noisy_img[:, t0:t0 + chunk], model, device,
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
            for p in trainable:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= world_size
            torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            optimizer.step()
            optimizer.zero_grad()

            l = out.loss.detach().item()
            smoothed = l if smoothed is None else smoothed * 0.95 + 0.05 * l

        if local_rank == 0:
            print(f"Epoch {epoch} | Loss: {smoothed:.5f} | tp: {teacher_prob:.2f}", flush=True)
        scheduler.step()

        # hard inference eval: learned gate vs fixed schedule, matched budgets
        model.eval()
        agg = {}
        with torch.no_grad():
            for i, (_, noisy_img) in enumerate(val_dataset):
                if i >= args.eval_videos: break
                frames = to01(noisy_img.to(device))
                for tau in TAUS:
                    mt, rr = hard_eval_video(model, frames, tau=tau)
                    agg.setdefault(("learned", tau), []).append((mt, rr))
                for k in INTERVALS:
                    mt, rr = hard_eval_video(model, frames, interval=k)
                    agg.setdefault(("fixed", k), []).append((mt, rr))
        if local_rank == 0:
            for key in sorted(agg.keys(), key=lambda k: k[0]):
                vals = agg[key]
                mt = sum(v[0] for v in vals) / len(vals)
                rr = sum(v[1] for v in vals) / len(vals)
                print(f"  [{key[0]:>6}] {key[1]:>3}: vs-teacher {mt:.6f} | "
                      f"refresh {100 * rr:5.1f}%", flush=True)
            val_m = sum(v[0] for v in agg[("learned", 0.5)]) / args.eval_videos
            if best_val is None or val_m < best_val:
                best_val = val_m
                save_file(model.state_dict(), "model_best.safetensors")
        model.train()

    # final benchmark sweep
    if local_rank == 0:
        rows = []
        model.eval()
        with torch.no_grad():
            for i, (_, noisy_img) in enumerate(val_dataset):
                if i >= 30: break
                frames = to01(noisy_img.to(device))
                for tau in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
                    mt, rr = hard_eval_video(model, frames, tau=tau)
                    rows.append(("learned", f"tau={tau}", mt, rr))
                for k in INTERVALS:
                    mt, rr = hard_eval_video(model, frames, interval=k)
                    rows.append(("fixed", f"every={k}", mt, rr))

        with open("ip_benchmark.csv", "w", newline="") as fcsv:
            w = csv.writer(fcsv)
            w.writerow(["mode", "setting", "mse_vs_full_compute", "refresh_rate"])
            w.writerows(rows)

        plt.figure(figsize=(7, 5))
        for mode in ("learned", "fixed"):
            pts = sorted((100 * r[3], r[2]) for r in rows if r[0] == mode)
            plt.plot([p[0] for p in pts], [p[1] for p in pts], "o-",
                     label={"learned": "learned gate", "fixed": "fixed interval"}[mode])
        plt.xlabel("core calls (% of frames)"); plt.ylabel("MSE vs full-compute output")
        plt.legend(); plt.grid(alpha=0.3)
        plt.savefig("ip_curve.png", dpi=120)

        save_file(model.state_dict(), save_name)
        api = HfApi(token=HF_TOKEN)
        create_repo(HF_REPO_ID, token=HF_TOKEN, exist_ok=True, repo_type="model")
        for f_ in (save_name, "ip_benchmark.csv"):
            api.upload_file(path_or_fileobj=f_, path_in_repo=os.path.basename(f_),
                            repo_id=HF_REPO_ID, token=HF_TOKEN)
        print(f"saved {save_name}, ip_benchmark.csv, ip_curve.png", flush=True)

    dist.destroy_process_group()

if __name__ == "__main__":
    train()
