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
from model import StreamingMirageNet, canon_y, y2c, wiener_teacher_loss_dtcwt

@dataclass
class MirageReturn:
    clean_img: torch.Tensor
    loss: torch.Tensor = None
    stats: dict = None
    state: dict = None

# Add this helper function above your forward_pass
def wiener_teacher_loss_fft(noisy_fft, clean_img, gain_hat, free, log_gain_clip=4.0, eps_lambda=0.05, min_rel_mag=0.1):
    """New Wiener-regularized teacher gain loss."""
    n = noisy_fft.detach()
    c = fft2(clean_img).detach() # Assumes fft2 is in scope
    
    n_abs = n.abs()
    free_w = free.detach().float()
    free_mask = free_w > 0.5

    if free_mask.any():
        active_abs = n_abs[free_mask]
        med_abs = active_abs.median()
        min_mag = (min_rel_mag * med_abs).clamp_min(1e-8)
        eps = (eps_lambda * active_abs.pow(2).median()).clamp_min(1e-12)
    else:
        min_mag = torch.tensor(1e-8, device=n.device)
        eps = torch.tensor(1e-8, device=n.device)

    valid = (n_abs >= min_mag).float()
    w = free_w * valid
    denom = w.sum().clamp_min(1.0)

    with torch.no_grad():
        D = n_abs.pow(2) + eps
        Gstar = c * torch.conj(n) / D
        max_gain = torch.exp(torch.tensor(float(log_gain_clip), device=n.device))
        gmag = Gstar.abs()
        scale = torch.clamp(max_gain / (gmag + 1e-8), max=1.0)
        Gstar = Gstar * scale

    err = (gain_hat - Gstar).abs().pow(2)
    return (err * w).sum() / denom


def forward_pass(noisy_batch, clean_batch, model, device, state=None, call_loss=True,
                 lambda_quality=1.0, quality_tol=0.01, teacher_prob=0.0):
    LOG_GAIN_CLIP = 4.0

    if noisy_batch.dim() == 4:
        noisy_batch = noisy_batch.unsqueeze(1)
        if clean_batch is not None:
            clean_batch = clean_batch.unsqueeze(1)
    B, T, C, H, W = noisy_batch.shape

    recon = recon_hat = budget = 0.0
    teacher_gain_sum = 0.0
    cleaned_frames = []
    gates_list = []

    # rolling state, carried across the whole video (no chunk resets),
    # so the model learns the exact P-transitions it will see at inference
    if state is None:
        g_prev = None; cleaned_hat_prev = None; frame_prev = None; h_smooth = None
    else:
        g_prev = state["g_prev"]; cleaned_hat_prev = state["cleaned_hat_prev"]
        frame_prev = state["frame_prev"]; h_smooth = state["h_smooth"]
        
    # we need dwt to get Cc for the teacher loss
    dwt = model.core.dwt

    for t in range(T):
        frame = noisy_batch[:, t].to(device, non_blocking=True).float() / 255.0
        clean = clean_batch[:, t].to(device, non_blocking=True).float() / 255.0

        # spatial change detector (for refresh gate / updater)
        z = torch.abs(frame - frame_prev) if frame_prev is not None else torch.zeros_like(frame)
        r = model.gate(z)

        # I-frame teacher: full-res DTCWTRatioCore
        cleaned_hat, Gs, Cn = model.core(frame)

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
        
        # apply temporal smoother to prevent flicker
        g_smooth, h_smooth = model.temporal_smoother(g, h_smooth)
        g_smooth = g_smooth.clamp(0.0, 1.0)
        cleaned_frames.append(g_smooth)

        if call_loss:
            recon = recon + F.l1_loss(g_smooth, clean)
            recon_hat = recon_hat + F.l1_loss(cleaned_hat, clean)

            # Wiener-normalized teacher objective
            with torch.no_grad():
                yl_c, yh_c = dwt(clean)
                Cc = []
                for y_c in yh_c:
                    yc_c, _ = canon_y(y_c)
                    Cc.append(y2c(yc_c))
            
            teacher_gain = wiener_teacher_loss_dtcwt(
                Gs_pred=Gs, Cn=Cn, Cc=Cc,
                eps_lambda=0.05, log_gain_clip=LOG_GAIN_CLIP,
            )
            teacher_gain_sum += teacher_gain

            budget = budget + r.mean()

        # advance both caches so the next frame can choose teacher vs own
        g_prev = g_smooth.detach()
        cleaned_hat_prev = cleaned_hat.detach()
        frame_prev = frame.detach()

    cleaned = torch.stack(cleaned_frames, dim=1)

    if call_loss:
        recon_mean = recon / T
        recon_hat_mean = recon_hat / T
        teacher_gain_mean = teacher_gain_sum / T
        avg_r = budget / T

        # quality constraint:
        # the routed system should stay within quality_tol of the teacher
        #
        # relative form is used so the tolerance scales with the difficulty
        # of the current sequence instead of depending on the absolute loss
        quality_ratio = recon_mean / (recon_hat_mean.detach() + 1e-8)
        quality_gap = quality_ratio - (1.0 + quality_tol)

        # primal objective:
        #   1. keep the teacher branch itself good
        #   2. use as few I-frames as possible
        #
        # lambda_quality is the dual variable for the quality constraint below
        loss = (
            recon_mean                                                    # routed output, end-to-end (trains updater+router as before)
            teacher_gain_mean                                             # Wiener gain loss
            + 0.01 * avg_r                                                # routing penalty
            + lambda_quality * quality_gap                                # Lagrangian
        )

        with torch.no_grad():
            psnr = -10 * torch.log10(((cleaned - clean_batch) ** 2).mean()).item()

            stats = {
                'recon': recon_mean.item(),
                'recon_hat': recon_hat_mean.item(),
                'budget': avg_r.item(),
                'avg_r': avg_r.item(),
                'quality_ratio': quality_ratio.item(),
                'quality_gap': quality_gap.item(),
                'lambda_quality': lambda_quality,
                'psnr': psnr,
                'teacher_prob': teacher_prob,
                'teacher_gain': teacher_gain_mean.item(),
            }

        new_state = {"g_prev": g_prev, "cleaned_hat_prev": cleaned_hat_prev,
                     "frame_prev": frame_prev, "h_smooth": h_smooth.detach() if h_smooth is not None else None}

        return MirageReturn(
            clean_img=cleaned, loss=loss, stats=stats, state=new_state
        )

    return MirageReturn(clean_img=cleaned)

def plot_final_results(cleaned_img, original_img, noisy_img):
    _, ax = plt.subplots(2, 3, figsize=(18, 12))

    if torch.is_complex(cleaned_img):
        cleaned_img = cleaned_img.real

    cleaned_img = torch.clip(cleaned_img, 0, 1)
    
    cleaned_img_fft_mag = torch.log(torch.abs(fft2(cleaned_img)) + 1e-8)
    original_img_fft_mag = torch.log(torch.abs(fft2(original_img)) + 1e-8)
    noisy_img_fft_mag = torch.log(torch.abs(fft2(noisy_img)) + 1e-8)

    # the images
    ax[0, 0].imshow(cleaned_img[0, 0].permute(1, 2, 0).detach().cpu().numpy())
    ax[0, 1].imshow(original_img[0, 0].permute(1, 2, 0).detach().cpu().numpy())
    ax[0, 2].imshow(noisy_img[0, 0].permute(1, 2, 0).detach().cpu().numpy())

    # the ffts    
    ax[1, 0].imshow(cleaned_img_fft_mag[0, 0].permute(1, 2, 0).detach().cpu().numpy(), cmap='gray')
    ax[1, 1].imshow(original_img_fft_mag[0, 0].permute(1, 2, 0).detach().cpu().numpy(), cmap='gray')
    ax[1, 2].imshow(noisy_img_fft_mag[0, 0].permute(1, 2, 0).detach().cpu().numpy(), cmap='gray')

    for row in ax:
        for a in row: 
            a.axis("off")

    ax[0, 0].set_title("Cleaned Image")
    ax[0, 1].set_title("Original Clean Image")
    ax[0, 2].set_title("Noisy Image")
    ax[1, 0].set_title("Cleaned Image FFT")
    ax[1, 1].set_title("Original Clean Image FFT")
    ax[1, 2].set_title("Noisy Image FFT")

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

    dataset_args = {"pin_memory":True, "num_workers":4, "persistent_workers": True }
    dataset = torch.utils.data.DataLoader(dataset, **dataset_args, batch_size = 1, sampler=train_sampler)
    val_dataset = torch.utils.data.DataLoader(val_dataset, **dataset_args, batch_size = 1, sampler=val_sampler, generator=generator)

    num_epochs = 30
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

    # for the lagrangian multipler
    lambda_quality = 0.1

    # dual update rate
    lambda_lr = 0.05

    # keep a small EMA of the constraint so the dual variable does not react
    # violently to individual videos
    quality_gap_ema = 0.0
    quality_gap_ema_decay = 0.9

    if local_rank == 0:
        print("started training")
        print(f"model size: {model.module.count_parameters()}")

    CHUNK = 4
    for epoch in range(1, num_epochs + 1):
        if local_rank == 0:
            print(f"Epoch: {epoch}")

        smoothed_loss = None
        smoothed_stats = None
        optimizer.zero_grad()

        train_sampler.set_epoch(epoch)

        for i, (clean_img, noisy_img) in enumerate(dataset):

            total_steps = 30 * len(dataset) # thirty epochs
            current_step = (epoch - 1) * len(dataset) + i
            teacher_prob = max(0.0, 1.0 - current_step / total_steps)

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
                    output = forward_pass(seg_n, seg_c, model.module, device,
                                          state=state, call_loss=True,
                                          teacher_prob=teacher_prob,
                                          lambda_quality=lambda_quality,
                                          quality_tol=quality_tol)
                    state = output.state
                    (output.loss / n_seg).backward() 

            is_step = ((i + 1) % accum_grad) == 0
            if is_step:
                optimizer.step()
                optimizer.zero_grad()

                # update the dual variable from the quality constraint
                quality_gap = torch.tensor(
                    output.stats["quality_gap"], device=device, dtype=torch.float32
                )

                # average the constraint across all DDP workers so every worker
                # uses the exact same dual variable on the next optimization step
                dist.all_reduce(quality_gap, op=dist.ReduceOp.SUM)
                quality_gap /= world_size

                quality_gap_ema = (quality_gap_ema_decay * quality_gap_ema 
                                   + (1.0 - quality_gap_ema_decay) * quality_gap.item())

                lambda_quality = max(0.0, lambda_quality + lambda_lr * quality_gap_ema)

            if smoothed_loss is None:
                smoothed_loss = output.loss.detach().item() * accum_grad
                smoothed_stats = {k: v for k, v in output.stats.items()}
            else:
                smoothed_loss = smoothed_loss * ema_loss + (1 - ema_loss) * output.loss.detach().item() * accum_grad
                for k in smoothed_stats:
                    smoothed_stats[k] = smoothed_stats[k] * ema_loss + (1 - ema_loss) * output.stats[k]

        if local_rank == 0:
            print(
                f"Epoch {epoch} | Loss: {smoothed_loss:.5f} | "
                f"recon: {smoothed_stats['recon']:.5f} | "
                f"recon_hat: {smoothed_stats['recon_hat']:.5f} | "
                f"t_mag: {smoothed_stats['teacher_mag']:.4f} | "
                f"t_ph: {smoothed_stats['teacher_phase']:.4f} | "
                f"avg_r: {smoothed_stats['avg_r']:.3f} | "
                f"quality_ratio: {smoothed_stats['quality_ratio']:.4f} | "
                f"quality_gap: {smoothed_stats['quality_gap']:.4f} | "
                f"lambda: {lambda_quality:.4f} | "
                f"PSNR: {smoothed_stats['psnr']:.2f} dB | "
                f"teacher_prob: {smoothed_stats['teacher_prob']:.2f}",
                flush=True
            )
        scheduler.step()

        val_loss = 0
        model.eval()
        with torch.no_grad():
            for i, (clean_img, noisy_img) in enumerate(val_dataset):

                if clean_img is None:
                    continue

                clean_img = clean_img.to(device, non_blocking=True).float() / 255.0
                noisy_img = noisy_img.to(device, non_blocking=True).float() / 255.0

                output = forward_pass(noisy_img.to(dtype), None, model.module, device, call_loss=False)
                cleaned_img = output.clean_img

                val_loss += F.l1_loss(cleaned_img.real, clean_img.squeeze(1).to(device=device, dtype=dtype)).item()

                if not noop_calc_done:
                    noop_val_loss += F.l1_loss(noisy_img.to(device), clean_img.to(device)).item()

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
        plot_final_results(cleaned_img, clean_img, noisy_img)
        save_file(model.module.state_dict(), "model.safetensors")
        torch.save({'epoch': epoch, 'optimizer_state': optimizer.state_dict(),}, "optimizer_checkpoint.pt")

    dist.destroy_process_group()

if __name__ == "__main__":
    train()
