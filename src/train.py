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

@dataclass
class MirageReturn:
    clean_img: torch.Tensor
    loss: torch.Tensor = None
    stats: dict = None
    state: dict = None

def wiener_teacher_loss_dtcwt(Gs_pred, Cn, Cc, eps_lambda=0.05, log_gain_clip=4.0):
    """
    Wiener-normalized teacher loss for DTCWT complex gains.
    Hardcoded for process_levels=1 (Level 0 only).
    """
    G_pred = Gs_pred[0]
    n      = Cn[0]
    c      = Cc[0]

    n_abs = n.abs()

    # Exclude silent coefficients
    min_mag = 1e-4
    valid   = (n_abs >= min_mag).float()
    w       = valid
    denom   = w.sum().clamp_min(1.0)

    # Adaptive Wiener floor
    eps = (eps_lambda * n_abs.pow(2).median()).clamp_min(1e-12)

    with torch.no_grad():
        D     = n_abs.pow(2) + eps
        Gstar = c * torch.conj(n) / D

        max_gain = torch.exp(torch.tensor(float(log_gain_clip), device=n.device))
        gmag     = Gstar.abs()
        scale    = torch.clamp(max_gain / (gmag + 1e-8), max=1.0)
        Gstar    = Gstar * scale

    err = (G_pred - Gstar).abs().pow(2)
    return (err * w).sum() / denom


def forward_pass(noisy_batch, clean_batch, model, device, state=None, call_loss=True,
                 lambda_quality=1.0, lambda_budget=0.05, quality_tol=0.01, teacher_prob=0.0):
    LOG_GAIN_CLIP = 4.0

    if noisy_batch.dim() == 4:
        noisy_batch = noisy_batch.unsqueeze(1)
        if clean_batch is not None:
            clean_batch = clean_batch.unsqueeze(1)
    B, T, C, H, W = noisy_batch.shape

    recon = budget = 0.0
    budget_count = 0
    cleaned_frames = []
    gates_list = []

    # rolling state, carried across the whole video (no chunk resets),
    # so the model learns the exact P-transitions it will see at inference
    if state is None:
        g_prev = None; cleaned_hat_prev = None; frame_prev = None
    else:
        g_prev = state["g_prev"]; cleaned_hat_prev = state["cleaned_hat_prev"]
        frame_prev = state["frame_prev"]

    # ================================================================
    # PHASE 1 — PARALLEL: batch all expensive per-frame operations
    #           (DTCWT, subnet, inverse DTCWT, teacher DTCWT)
    # ================================================================

    # move + normalize the entire clip at once
    all_frames = noisy_batch.to(device, non_blocking=True)
    if all_frames.max() > 1.5:
        all_frames = all_frames.float() / 255.0

    all_frames_flat = all_frames.view(B * T, C, H, W)

    # one batched core call replaces T sequential calls
    all_cleaned_hat, all_Gs, all_Cn = model.core(all_frames_flat)
    all_cleaned_hat = all_cleaned_hat.view(B, T, C, H, W)

    if call_loss:
        all_clean = clean_batch.to(device, non_blocking=True)
        if all_clean.max() > 1.5:
            all_clean = all_clean.float() / 255.0

        # teacher reconstruction quality — batched L1, no loop needed
        recon_hat_mean = F.l1_loss(all_cleaned_hat, all_clean)

        # batched teacher DTCWT on clean frames (one call instead of T)
        dwt = model.core.dwt
        all_clean_flat = all_clean.view(B * T, C, H, W)
        with torch.no_grad():
            yl_c_all, yh_c_all = dwt(all_clean_flat)
            Cc_all = []
            for y_c in yh_c_all:
                yc_c, _ = canon_y(y_c)
                Cc_all.append(y2c(yc_c))

        # batched Wiener gain loss over all B*T frames at once
        teacher_gain_mean = wiener_teacher_loss_dtcwt(
            Gs_pred=all_Gs, Cn=all_Cn, Cc=Cc_all,
            eps_lambda=0.05, log_gain_clip=LOG_GAIN_CLIP,
        )

    # ================================================================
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

            # soft blend in training (hard switch at inference); the Lagrangian
            # below decides how much teacher usage is actually worth paying for
            g = r * cleaned_hat + (1 - r) * g_upd

        gates_list.append(r.mean().item())

        g_smooth = g.clamp(0.0, 1.0)
        cleaned_frames.append(g_smooth)

        if call_loss:
            recon  = recon + F.l1_loss(g_smooth, all_clean[:, t])
            # only count P-frame decisions in budget (exclude forced first frame)
            if g_prev is not None:
                budget = budget + r.mean()
                budget_count += 1

        # advance both caches so the next frame can choose teacher vs own
        g_prev            = g_smooth.detach()
        cleaned_hat_prev  = cleaned_hat.detach()
        frame_prev        = frame.detach()

    cleaned = torch.stack(cleaned_frames, dim=1)

    if call_loss:
        recon_mean = recon / T
        avg_r      = budget / max(budget_count, 1)

        # quality constraint:
        # the routed system should stay within quality_tol of the teacher
        #
        # relative form is used so the tolerance scales with the difficulty
        # of the current sequence instead of depending on the absolute loss
        quality_ratio = recon_mean / (recon_hat_mean.detach() + 1e-8)
        quality_gap = quality_ratio - (1.0 + quality_tol)
        quality_violation = torch.relu(quality_gap)

        target_r = 0.25
        budget_gap = avg_r - target_r

        # primal objective:
        #   1. keep the teacher branch itself good
        #   2. use as few I-frames as possible
        #
        # lambda_quality is the dual variable for the quality constraint
        # lambda_budget is the dual variable for the routing budget constraint
        loss = (
            recon_mean                                        # image reconstruction loss
            + 0.001 * teacher_gain_mean                       # wiener gain loss
            + lambda_quality * quality_violation              # quality constraint (ReLU)
            + lambda_budget * budget_gap                      # routing budget constraint
        )

        with torch.no_grad():
            clean_for_psnr = clean_batch.to(device).float() / 255.0
            psnr = -10 * torch.log10(
                ((cleaned - clean_for_psnr) ** 2).mean().clamp_min(1e-12)
            ).item()

            stats = {
                'recon': recon_mean.item(),
                'recon_hat': recon_hat_mean.item(),
                'budget': avg_r.item(),
                'avg_r': avg_r.item(),
                'budget_gap': budget_gap.item(),
                'quality_ratio': quality_ratio.item(),
                'quality_gap': quality_gap.item(),
                'lambda_quality': lambda_quality,
                'lambda_budget': lambda_budget,
                'psnr': psnr,
                'teacher_prob': teacher_prob,
                'teacher_gain': teacher_gain_mean.item(),
            }

        new_state = {"g_prev": g_prev, "cleaned_hat_prev": cleaned_hat_prev,
                     "frame_prev": frame_prev}

        return MirageReturn(
            clean_img=cleaned, loss=loss, stats=stats, state=new_state
        )

    return MirageReturn(clean_img=cleaned)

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

    model = StreamingMirageNet()

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    dtype = torch.float32
    model.to(device).to(dtype)

    ckpt_path = os.path.join("..", "model", "mirage.safetensors")
    if os.path.exists(ckpt_path):
        ckpt = load_file(ckpt_path)
        model.load_state_dict(ckpt, strict=False)
        print("ckpt loaded")

    # compile
    model = torch.compile(model, dynamic=True)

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

    dataset = MirageDataset(data_path, size=1024, is_video=True, ram_cache_gigs = 13.0, world_size=world_size, local_rank=local_rank, agument=True)
    val_dataset = MirageDataset(val_path, size=1024, is_video=True, ram_cache_gigs=0.0, world_size=world_size, local_rank=local_rank, agument=False)

    # determinisim for val dataset
    generator = torch.Generator()
    generator.manual_seed(42)

    train_sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True)
    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, seed=42)

    dataset_args = {"pin_memory":True, "num_workers":4, "persistent_workers": True, "prefetch_factor": 4}
    dataset = torch.utils.data.DataLoader(dataset, **dataset_args, batch_size = 1, sampler=train_sampler)
    val_dataset = torch.utils.data.DataLoader(val_dataset, **dataset_args, batch_size = 1, sampler=val_sampler, generator=generator)

    num_epochs = 7
    optimizer = SOAP(split_decay(model, weight_decay=1e-3, lr=1e-3))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs + 5)
    optimizer.state.clear()

    num_of_vals = 50
    noop_val_loss = 0
    noop_calc_done = False
    best_val_loss = None
    ema_loss = 0.95
    accum_grad = 1

    quality_tol = 0.005

    # for the quality lagrangian multiplier
    lambda_quality = 0.1

    # for the routing budget lagrangian multiplier
    lambda_budget = 0.05
    target_r = 0.35

    # dual update rates
    quality_lr = 0.05
    budget_lr = 0.005

    # keep a small EMA of the constraints so the dual variables do not react
    # violently to individual videos
    quality_gap_ema = 0.0
    budget_gap_ema = 0.0
    ema_decay = 0.9

    # teacher forcing schedule
    teacher_decay_epochs = 5

    if local_rank == 0:
        print("started training")
        print(f"model size: {model.module.count_parameters()}")

    CHUNK = 8
    for epoch in range(1, num_epochs + 1):
        if local_rank == 0:
            print(f"Epoch: {epoch}")

        smoothed_loss = None
        smoothed_stats = None
        optimizer.zero_grad()

        train_sampler.set_epoch(epoch)

        # epoch-based teacher forcing: reaches 0 by epoch 3
        teacher_prob = max(0.0, 1.0 - (epoch - 1) / float(teacher_decay_epochs))

        for i, (clean_img, noisy_img) in enumerate(dataset):

            T = noisy_img.shape[1]
            n_seg = max(1, math.ceil(T / CHUNK))
            state = None
            optimizer.zero_grad()

            chunk_recons, chunk_recon_hats = [], []
            chunk_avg_rs = []
            for s, t0 in enumerate(range(0, T, CHUNK)):
                seg_n = noisy_img[:, t0:t0 + CHUNK]
                seg_c = clean_img[:, t0:t0 + CHUNK]
                last_seg = (s == n_seg - 1)

                # sync gradients only on the last chunk of the video (DDP)
                with (model.no_sync() if not last_seg else nullcontext()):
                    output = forward_pass(seg_n, seg_c, model.module, device,
                                          state=state, call_loss=True,
                                          teacher_prob=teacher_prob,
                                          lambda_quality=lambda_quality,
                                          lambda_budget=lambda_budget,
                                          quality_tol=quality_tol)
                    state = output.state
                    chunk_recons.append(output.stats['recon'])
                    chunk_recon_hats.append(output.stats['recon_hat'])
                    chunk_avg_rs.append(output.stats['avg_r'])
                    (output.loss / n_seg).backward() 

            is_step = ((i + 1) % accum_grad) == 0
            if is_step:
                # force synchronization because we pass model.module in forward_pass
                for param in model.module.parameters():
                    if param.grad is not None:
                        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                        param.grad /= world_size

                optimizer.step()
                optimizer.zero_grad()

                # update the dual variables from the constraints
                # compute video-level metrics across all chunks
                video_recon = sum(chunk_recons) / len(chunk_recons)
                video_recon_hat = sum(chunk_recon_hats) / len(chunk_recon_hats)
                video_avg_r = sum(chunk_avg_rs) / len(chunk_avg_rs)

                video_quality_ratio = video_recon / (video_recon_hat + 1e-8)
                video_quality_gap = video_quality_ratio - (1.0 + quality_tol)
                video_budget_gap = video_avg_r - target_r

                # uses the same dual variable on the next optimization step
                # so every ddp worker get the same value
                quality_gap = torch.tensor(
                    video_quality_gap, device=device, dtype=torch.float32
                )
                dist.all_reduce(quality_gap, op=dist.ReduceOp.SUM)
                quality_gap /= world_size

                quality_gap_ema = (ema_decay * quality_gap_ema 
                                   + (1.0 - ema_decay) * quality_gap.item())

                lambda_quality = max(0.0, lambda_quality + quality_lr * quality_gap_ema)

                # --- budget dual update
                budget_gap = torch.tensor(
                    video_budget_gap, device=device, dtype=torch.float32
                )
                dist.all_reduce(budget_gap, op=dist.ReduceOp.SUM)
                budget_gap /= world_size

                budget_gap_ema = (ema_decay * budget_gap_ema
                                  + (1.0 - ema_decay) * budget_gap.item())

                lambda_budget = max(0.0, lambda_budget + budget_lr * budget_gap_ema)

                # override per-chunk stats with video-level stats
                output.stats['quality_ratio'] = video_quality_ratio
                output.stats['quality_gap'] = video_quality_gap
                output.stats['avg_r'] = video_avg_r
                output.stats['budget_gap'] = video_budget_gap

            if smoothed_loss is None:
                smoothed_loss = output.loss.detach().item() * accum_grad
                smoothed_stats = {k: v for k, v in output.stats.items()}
                quality_gap_smoothed = output.stats['quality_gap']
                budget_gap_smoothed = output.stats['budget_gap']
            else:
                smoothed_loss = smoothed_loss * ema_loss + (1 - ema_loss) * output.loss.detach().item() * accum_grad
                for k in smoothed_stats:
                    smoothed_stats[k] = smoothed_stats[k] * ema_loss + (1 - ema_loss) * output.stats[k]
                quality_gap_smoothed = quality_gap_smoothed * ema_loss + (1 - ema_loss) * output.stats['quality_gap']
                budget_gap_smoothed = budget_gap_smoothed * ema_loss + (1 - ema_loss) * output.stats['budget_gap']

        if local_rank == 0:
            print(
                f"Epoch {epoch} | Loss: {smoothed_loss:.5f} | "
                f"recon: {smoothed_stats['recon']:.5f} | "
                f"recon_hat: {smoothed_stats['recon_hat']:.5f} | "
                f"t_gain: {smoothed_stats['teacher_gain']:.4f} | "
                f"avg_r: {smoothed_stats['avg_r']:.3f} | "
                f"quality_ratio: {smoothed_stats['quality_ratio']:.4f} | "
                f"quality_gap: {quality_gap_smoothed:.4f} | "
                f"budget_gap: {budget_gap_smoothed:.4f} | "
                f"λq: {lambda_quality:.4f} | "
                f"λb: {lambda_budget:.4f} | "
                f"PSNR: {smoothed_stats['psnr']:.2f} dB | "
                f"teacher_prob: {teacher_prob:.2f}",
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
                    noop_val_loss += F.l1_loss(noisy_img, clean_img).item()

                state = None
                for t0 in range(0, T, CHUNK):
                    seg_n = noisy_img[:, t0:t0 + CHUNK]

                    output = forward_pass(
                        seg_n, None, model.module, device,
                        state=state, call_loss=False,
                    )
                    state = output.state
                    cleaned_chunk = output.clean_img

                    val_loss += F.l1_loss(
                        cleaned_chunk,
                        clean_img[:, t0:t0 + CHUNK],
                    ).item()

                if i == num_of_vals - 1:
                    break
            # no-op is a baseline
            val_loss_w = val_loss / num_of_vals
            if local_rank == 0:
                print(f"Val Loss: {val_loss_w}, No-op Loss: {noop_val_loss / num_of_vals}", flush=True)
            noop_calc_done = True
        model.train()

        # early stop
        if best_val_loss is None or val_loss_w < best_val_loss:
            best_val_loss = val_loss_w
            if (local_rank==0):
                save_file(model.module.state_dict(), "model_best.safetensors")

    if local_rank == 0:
        save_file(model.module.state_dict(), "model.safetensors")
        torch.save({'epoch': epoch, 'optimizer_state': optimizer.state_dict(),}, "optimizer_checkpoint.pt")
        plot_final_results(output.clean_img, clean_img, noisy_img)

    dist.destroy_process_group()

if __name__ == "__main__":
    train()
