import os
os.makedirs("/kaggle/working/torch_kernel_cache", exist_ok=True)
os.environ["TORCH_KERNEL_CACHE_DIR"] = "/kaggle/working/torch_kernel_cache"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import math
import torch
from soap import SOAP
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch.distributed as dist
from dataclasses import dataclass
from contextlib import nullcontext
from dataset_synth import MirageDataset
from safetensors.torch import save_file, load_file
from model import StreamingMirageNet, canon_y, y2c
from huggingface_hub import HfApi, create_repo, hf_hub_download

if "HF_TOKEN" not in globals():
    HF_TOKEN = os.environ.get("HF_TOKEN", "")

HF_REPO_ID = "yousefg/mirage"

TRAIN_STREAMING = False
LOSS_SCALE = 2 ** 20

def upload_to_hub(local_path, repo_id=HF_REPO_ID, token=HF_TOKEN):
    api = HfApi(token=token)
    create_repo(repo_id, token=token, exist_ok=True, repo_type="model")
    api.upload_file(
        path_or_fileobj=local_path,
        path_in_repo=os.path.basename(local_path),
        repo_id=repo_id,
        token=token,
    )
    if local_rank == 0:
        print(f"uploaded {local_path} to {repo_id}")

def load_from_hub(filename, repo_id=HF_REPO_ID, token=HF_TOKEN):
    return hf_hub_download(repo_id=repo_id, filename=filename, token=token)

@dataclass
class MirageReturn:
    clean_img: torch.Tensor
    loss: torch.Tensor = None
    stats: dict = None
    state: dict = None

def forward_pass_core(noisy_batch, clean_batch, model, device, state=None, call_loss=True,
                       teacher_prob=0.0, lambda_budget=0.0, target_r=0.35, **kw):
    if noisy_batch.dim() == 4:
        noisy_batch = noisy_batch.unsqueeze(1)
        if clean_batch is not None:
            clean_batch = clean_batch.unsqueeze(1)
    B, T, C, H, W = noisy_batch.shape

    all_frames = noisy_batch.to(device, non_blocking=True)
    if all_frames.max() > 1.5:
        all_frames = all_frames.float() / 255.0
    all_frames_flat = all_frames.view(B * T, C, H, W)

    # one batched core call replaces T sequential calls
    all_cleaned_hat, all_Gs, all_Cn = model.core(all_frames_flat)
    all_cleaned_hat = all_cleaned_hat.view(B, T, C, H, W)

    if not call_loss or clean_batch is None:
        return MirageReturn(clean_img=all_cleaned_hat)

    all_clean = clean_batch.to(device, non_blocking=True)
    if all_clean.max() > 1.5:
        all_clean = all_clean.float() / 255.0

    # teacher reconstruction quality — batched L1, no loop needed
    recon_hat_mean = F.mse_loss(all_cleaned_hat, all_clean)

    # batched teacher DTCWT on clean frames (one call instead of T)
    dwt = model.core.dwt
    all_clean_flat = all_clean.view(B * T, C, H, W)
    with torch.no_grad():
        yl_c_all, yh_c_all = dwt(all_clean_flat)
        Cc_all = []
        for y_c in yh_c_all:
            yc_c, _ = canon_y(y_c)
            Cc_all.append(y2c(yc_c))

    loss = recon_hat_mean

    with torch.no_grad():
        clean_for_psnr = clean_batch.to(device).float()
        if clean_for_psnr.max() > 1.5:
            clean_for_psnr = clean_for_psnr / 255.0
        psnr = -10 * torch.log10(
            ((all_cleaned_hat - clean_for_psnr) ** 2).mean().clamp_min(1e-12)).item()

    stats = {
        'recon': recon_hat_mean.item(),
        'recon_hat': recon_hat_mean.item(),
        'psnr': psnr,
    }
    return MirageReturn(clean_img=all_cleaned_hat, loss=loss, stats=stats)

def forward_pass_streaming(noisy_batch, clean_batch, model, device, state=None, call_loss=True,
                            teacher_prob=0.0, lambda_budget=0.1, target_r=0.35, **kw):
    if noisy_batch.dim() == 4:
        noisy_batch = noisy_batch.unsqueeze(1)
        if clean_batch is not None:
            clean_batch = clean_batch.unsqueeze(1)
    B, T, C, H, W = noisy_batch.shape

    all_frames = noisy_batch.to(device, non_blocking=True)
    if all_frames.max() > 1.5:
        all_frames = all_frames.float() / 255.0
    all_frames_flat = all_frames.view(B * T, C, H, W)

    with torch.no_grad():
        all_cleaned_hat, _, _ = model.core(all_frames_flat)
    all_cleaned_hat = all_cleaned_hat.view(B, T, C, H, W)

    all_clean = None
    if call_loss and clean_batch is not None:
        all_clean = clean_batch.to(device, non_blocking=True)
        if all_clean.max() > 1.5:
            all_clean = all_clean.float() / 255.0

    # rolling state, carried across the whole video (no chunk resets),
    # so the model learns the exact P-transitions it will see at inference
    if state is None:
        g_prev = None; cleaned_hat_prev = None; frame_prev = None
    else:
        g_prev = state["g_prev"]; cleaned_hat_prev = state["cleaned_hat_prev"]
        frame_prev = state["frame_prev"]

    recon = budget = 0.0; budget_count = 0; cleaned_frames = []

    # I/P routing logic (serial)
    for t in range(T):
        frame       = all_frames[:, t]
        cleaned_hat = all_cleaned_hat[:, t]

        # spatial change detector (for refresh gate / updater)
        z = torch.abs(frame - frame_prev) if frame_prev is not None else torch.zeros_like(frame)
        r = model.gate(z)

        # I-frame teacher: full-res DTCWTRatioCore
        if g_prev is None:
            # first frame is always an I-frame
            _ = model.updater(z, cleaned_hat)
            r = torch.ones(B, 1, 1, 1, device=device)
            g = cleaned_hat
        else:
            use_teacher = (torch.rand(B, 1, 1, 1, device=device) < teacher_prob)
            g_prev_choice = torch.where(use_teacher, cleaned_hat_prev, g_prev)

            # P-frame updater: sparse residual correction of the cached cleaned frame
            delta, M = model.updater(z, g_prev_choice)
            g_upd = g_prev_choice + M * delta

            # soft blend in training (hard switch at inference)
            g = r * cleaned_hat + (1 - r) * g_upd

        g_smooth = g.clamp(0.0, 1.0)
        cleaned_frames.append(g_smooth)

        if call_loss and all_clean is not None:
            recon  = recon + F.mse_loss(g_smooth, all_clean[:, t])
            # only count P-frame decisions in budget (exclude forced first frame)
            if g_prev is not None:
                budget = budget + r.mean()
                budget_count += 1

        # advance both caches so the next frame can choose teacher vs own
        g_prev            = g_smooth.detach()
        cleaned_hat_prev  = cleaned_hat.detach()
        frame_prev        = frame.detach()

    cleaned = torch.stack(cleaned_frames, dim=1)

    if call_loss and all_clean is not None:
        recon_mean = recon / T
        avg_r      = budget / max(budget_count, 1)

        budget_violation = torch.relu(avg_r - target_r)
        loss = recon_mean + lambda_budget * budget_violation

        with torch.no_grad():
            recon_hat = F.mse_loss(all_cleaned_hat, all_clean)
            clean_for_psnr = clean_batch.to(device).float()
            if clean_for_psnr.max() > 1.5:
                clean_for_psnr = clean_for_psnr / 255.0
            psnr = -10 * torch.log10(
                ((cleaned - clean_for_psnr) ** 2).mean().clamp_min(1e-12)).item()

        stats = {
            'recon': recon_mean.item(),
            'recon_hat': recon_hat.item(),
            'avg_r': avg_r.item(),
            'budget_violation': budget_violation.item(),
            'psnr': psnr,
            'teacher_prob': teacher_prob,
        }

        new_state = {"g_prev": g_prev, "cleaned_hat_prev": cleaned_hat_prev,
                     "frame_prev": frame_prev}
        return MirageReturn(clean_img=cleaned, loss=loss, stats=stats, state=new_state)

    return MirageReturn(clean_img=cleaned,
        state={"g_prev": g_prev, "cleaned_hat_prev": cleaned_hat_prev,
               "frame_prev": frame_prev})

def plot_final_results(cleaned_img, original_img, noisy_img):
    _, ax = plt.subplots(1, 3, figsize=(18, 6))

    cleaned_img = torch.clip(cleaned_img, 0, 1)

    ax[0].imshow(cleaned_img[0, 0].permute(1, 2, 0).detach().cpu().numpy())
    ax[1].imshow(original_img[0, 0].permute(1, 2, 0).detach().cpu().numpy())
    ax[2].imshow(noisy_img[0, 0].permute(1, 2, 0).detach().cpu().numpy())

    for a in ax:
        a.axis("off")

    ax[0].set_title("Cleaned Image")
    ax[1].set_title("Original Clean Image")
    ax[2].set_title("Noisy Image")

    plt.savefig("compare.png")
    plt.close()

def split_decay(model, weight_decay, lr=1e-3):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "bias" in name or "norm" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay, "lr": lr},
        {"params": no_decay, "weight_decay": 0.0, "lr": lr}
    ]
    return groups

def train():

    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    dist.init_process_group(backend="nccl", world_size=world_size, rank=local_rank)

    data_path = (
        "/kaggle/input/datasets/yousefr/vid-moire-iphone/train/target", "/kaggle/input/datasets/yousefr/vid-moire-iphone/train/source"
    )
    val_path = (
        "/kaggle/input/datasets/yousefr/vid-moire-iphone/test/target", "/kaggle/input/datasets/yousefr/vid-moire-iphone/test/source"
    )

    model = StreamingMirageNet(use_checkpoint=False)
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    model.to(device).to(torch.float32)

    ckpt_path = "model_stage1.safetensors" if TRAIN_STREAMING else os.path.join("..", "model", "mirage.safetensors")
    if os.path.exists(ckpt_path):
        ckpt_path = load_from_hub(ckpt_path)
        model.load_state_dict(load_file(ckpt_path), strict=False)
        print(f"ckpt loaded")

    # compile
    model.core.subnet = torch.compile(model.core.subnet, dynamic=True)
    model.core.lowpass_net = torch.compile(model.core.lowpass_net, dynamic=True)

    def return_ddp_model(model):
        return torch.nn.parallel.DistributedDataParallel(
            model,
            output_device=local_rank,
            device_ids=[local_rank],
            find_unused_parameters=False,
            bucket_cap_mb=100,
            static_graph=True
        )

    model = return_ddp_model(model)

    dataset = MirageDataset(data_path, size=1024, is_video=True, ram_cache_gigs=13.0, world_size=world_size, local_rank=local_rank, agument=True)
    val_dataset = MirageDataset(val_path, size=1024, is_video=True, ram_cache_gigs=0.0, world_size=world_size, local_rank=local_rank, agument=False)

    # determinisim for val dataset
    generator = torch.Generator()
    generator.manual_seed(42)

    train_sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True)
    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, seed=42)

    dataset_args = {"pin_memory":True, "num_workers":4, "persistent_workers": True, "prefetch_factor": 4}
    dataset = torch.utils.data.DataLoader(dataset, **dataset_args, batch_size=1, sampler=train_sampler)
    val_dataset = torch.utils.data.DataLoader(val_dataset, **dataset_args, batch_size=1, sampler=val_sampler, generator=generator)

    num_epochs = 5
    if not TRAIN_STREAMING:
        forward_fn = forward_pass_core
        optimizer = SOAP(split_decay(model.module.core, weight_decay=1e-3, lr=3e-4))
        save_name = "model_stage1.safetensors"
    else:
        forward_fn = forward_pass_streaming
        s_decay, s_no_decay = [], []
        for name, p in model.module.named_parameters():
            if not p.requires_grad: continue
            if 'core' in name: continue
            if p.ndim <= 1 or "bias" in name or "norm" in name:
                s_no_decay.append(p)
            else:
                s_decay.append(p)
        optimizer = SOAP([
            {"params": s_decay, "weight_decay": 1e-3, "lr": 1e-3},
            {"params": s_no_decay, "weight_decay": 0.0, "lr": 1e-3},
        ])
        save_name = "model.safetensors"

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs + 5)
    optimizer.state.clear()

    num_of_vals = 50
    noop_val_loss = 0
    noop_calc_done = False
    best_val_loss = None
    ema_loss = 0.95
    accum_grad = 1
    scale = LOSS_SCALE
    teacher_decay_epochs = 5
    lambda_budget = 0.1
    target_r = 0.35

    if local_rank == 0:
        print(f"started training — {'streaming' if TRAIN_STREAMING else 'core'}")
        print(f"model size: {model.module.count_parameters()}")

    CHUNK = 8
    for epoch in range(1, num_epochs + 1):
        if local_rank == 0:
            print(f"Epoch: {epoch}")

        smoothed_loss = None
        smoothed_stats = None
        optimizer.zero_grad()

        train_sampler.set_epoch(epoch)

        # epoch-based teacher forcing: reaches 0 by final epoch
        teacher_prob = max(0.0, 1.0 - (epoch - 1) / float(teacher_decay_epochs))

        for i, (clean_img, noisy_img) in enumerate(dataset):

            T = noisy_img.shape[1]
            n_seg = max(1, math.ceil(T / CHUNK))
            state = None
            optimizer.zero_grad()

            for s, t0 in enumerate(range(0, T, CHUNK)):
                seg_n = noisy_img[:, t0:t0 + CHUNK]
                seg_c = clean_img[:, t0:t0 + CHUNK]
                last_seg = (s == n_seg - 1)

                # sync gradients only on the last chunk of the video (DDP)
                with (model.no_sync() if not last_seg else nullcontext()):
                    output = forward_fn(seg_n, seg_c, model.module, device,
                                        state=state, call_loss=True,
                                        teacher_prob=teacher_prob,
                                        lambda_budget=lambda_budget,
                                        target_r=target_r)
                    state = output.state
                    (output.loss * scale / n_seg).backward()

            is_step = ((i + 1) % accum_grad) == 0
            if is_step:
                # force synchronization because we pass model.module in forward_pass
                skip = False
                for param in model.module.parameters():
                    if param.grad is not None:
                        if not torch.isfinite(param.grad).all():
                            skip = True
                            break
                        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                        param.grad /= (world_size * scale)

                if skip:
                    print(f"[skip] inf/nan at epoch {epoch} step {i}")
                    optimizer.zero_grad()
                    scale = max(scale // 2, 2 ** 14)
                    continue

                torch.nn.utils.clip_grad_norm_(model.module.parameters(), max_norm=5.0)
                optimizer.step()
                optimizer.zero_grad()

            if smoothed_loss is None:
                smoothed_loss = output.loss.detach().item() * accum_grad
                smoothed_stats = {k: v for k, v in output.stats.items()}
            else:
                smoothed_loss = smoothed_loss * ema_loss + (1 - ema_loss) * output.loss.detach().item() * accum_grad
                for k in smoothed_stats:
                    smoothed_stats[k] = smoothed_stats[k] * ema_loss + (1 - ema_loss) * output.stats[k]

        s = smoothed_stats
        if local_rank == 0:
            print(
                f"Epoch {epoch} | Loss: {smoothed_loss:.5f} | "
                f"recon: {s.get('recon', 0):.6f} | "
                f"recon_hat: {s.get('recon_hat', 0):.6f} | "
                f"avg_r: {s.get('avg_r', 0):.3f} | "
                f"PSNR: {s.get('psnr', 0):.2f} dB | "
                f"tp: {s.get('teacher_prob', 0):.2f}",
                flush=True
            )
        scheduler.step()

        val_loss = 0
        model.eval()
        with torch.no_grad():
            for i, (clean_img, noisy_img) in enumerate(val_dataset):

                T = clean_img.shape[1]

                clean_img = clean_img.to(device, non_blocking=True).float() / 255.0
                noisy_img = noisy_img.to(device, non_blocking=True).float() / 255.0

                if not noop_calc_done:
                    noop_val_loss += F.mse_loss(noisy_img, clean_img).item()

                state = None
                video_loss = 0.0
                video_chunks = 0
                for t0 in range(0, T, CHUNK):
                    seg_n = noisy_img[:, t0:t0 + CHUNK]

                    output = forward_fn(seg_n, None, model.module, device,
                                        state=state, call_loss=False,
                                        teacher_prob=teacher_prob,
                                        lambda_budget=lambda_budget,
                                        target_r=target_r)
                    state = output.state
                    video_loss += F.mse_loss(
                        output.clean_img,
                        clean_img[:, t0:t0 + CHUNK],
                    ).item()
                    video_chunks += 1

                # per-video average so we don't get inflated prints 
                val_loss += video_loss / video_chunks

                if i == num_of_vals - 1:
                    break
            # no-op is a baseline
            val_loss_w = val_loss / num_of_vals
            if local_rank == 0:
                print(f"Val Loss: {val_loss_w:.6f}, No-op Loss: {noop_val_loss / num_of_vals:.6f}", flush=True)
            noop_calc_done = True
        model.train()

        # early stop
        if best_val_loss is None or val_loss_w < best_val_loss:
            best_val_loss = val_loss_w
            if local_rank == 0:
                save_file(model.module.state_dict(), "model_best.safetensors")

    if local_rank == 0:
        model.module.core = model.module.core._orig_mod # from torch.compile
        save_file(model.module.state_dict(), save_name)
        upload_to_hub(os.path.abspath(save_name))
        torch.save({'epoch': epoch, 'optimizer_state': optimizer.state_dict(),}, "optimizer_checkpoint.pt")
        plot_final_results(output.clean_img, clean_img, noisy_img)

    dist.destroy_process_group()

if __name__ == "__main__":
    train()
