import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import tarfile
import urllib.request
from soap import SOAP
from model import MirageNet
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch.distributed as dist
from dataclasses import dataclass
from contextlib import nullcontext
from dataset_synth import MirageDataset
from safetensors.torch import save_file, load_file
from fourier import fft2, ifft2, extract_apply_moire

FFT_SIZE = 1024
GRID_SIZE = 16
BLOCK_SIZE = FFT_SIZE // GRID_SIZE
PATCH_SIZE = 128 # should be patch_size >= BLOCK_SIZE

@dataclass
class MirageReturn:
    clean_img: torch.Tensor
    loss: torch.Tensor = None
    coarse_map: torch.Tensor = None   # interpretability figure for the paper


def spectral_residual(ksize, x):
    pad = ksize // 2
    mag = F.pad(x, (pad, pad, pad, pad), mode="circular")
    return x - F.avg_pool2d(mag, kernel_size=ksize, stride=1, padding=0)

def apply_gate(noisy_fft, fine, H, W, device, DEPTH=0.95):
    # upsample the fine map to the original image size
    g = F.interpolate(fine, size=(H, W), mode="bilinear", align_corners=False)

    # hermitian symmetry
    vy = (H - torch.arange(H, device=device)) % H
    vx = (W - torch.arange(W, device=device)) % W
    g = torch.maximum(g, g[:, :, vy][:, :, :, vx])

    # to never touch DC / axes / JPEG grid
    with torch.no_grad():
        py = torch.arange(H, device=device).view(H, 1).float()
        px = torch.arange(W, device=device).view(1, W).float()
        dx = torch.minimum(px, W - px)
        dy = torch.minimum(py, H - py)
        gx = torch.minimum(px % 128, 128 - (px % 128))
        gy = torch.minimum(py % 128, 128 - (py % 128))
        allowed = (((dx * dx + dy * dy) > 32 ** 2)
                   & ~((gx <= 3) | (gy <= 3))
                   & ~((dx < 6) | (dy < 6))).float().view(1, 1, H, W)
        r = torch.sqrt(dx * dx + dy * dy)
        p = torch.clamp((128.0 - r) / 80.0, 0.0, 1.0)
        dc_protect = (p * p * (3 - 2 * p)).view(1, 1, H, W)

    g = g * allowed
    att = (1.0 - DEPTH * g) * (1 - dc_protect) + dc_protect

    cleaned = ifft2(noisy_fft * att.expand(-1, noisy_fft.shape[1], -1, -1))
    if torch.is_complex(cleaned):
        cleaned = cleaned.real
    cleaned = cleaned.clamp(0, 1)
    return cleaned

def forward_pass(noisy_batch, clean_batch, model, device, call_loss=True,
                 lam=1e-3, beta=0.5, teacher_prob=0.0):
    KSIZE = 31
    DEPTH = 0.95

    if noisy_batch.dim() == 4:
        noisy_batch = noisy_batch.unsqueeze(1)
        if clean_batch is not None:
            clean_batch = clean_batch.unsqueeze(1)
    B, T, C, H, W = noisy_batch.shape

    noisy_batch = noisy_batch.to(device)
    if clean_batch is not None:
        clean_batch = clean_batch.to(device)

    # rolling state, carried across the whole video (no chunk resets),
    # so the model learns the exact P-transitions it will see at inference
    g_own_prev = None      # the model's own previous (blended) gate
    g_teach_prev = None    # the teacher's previous gate
    mag_prev = None
    h = None

    recon = recon_hat = dist = budget = 0.0
    cleaned_frames = []
    coarse_last = None

    for t in range(T):
        frame = noisy_batch[:, t]

        # spectral residual of the noisy image
        noisy_fft = fft2(frame)
        mag = torch.log(torch.abs(noisy_fft) + 1e-8)
        res = spectral_residual(KSIZE, mag)

        # per-sample normalization of the spectral residual
        with torch.no_grad():
            med = res.median(-1).values.median(-1).values.view(B, C, 1, 1)
            mad = (res - med).abs().median(-1).values.median(-1).values.view(B, C, 1, 1)
        res_norm = ((res - med) / (1.4826 * mad + 1e-6)).clamp(-6, 12) / 12.0
        res512 = F.max_pool2d(res_norm, 2)

        # I-frame teacher for this frame (also carries the recurrent state h)
        g_hat, coarse_last, h = model.core(res512, h)

        if g_own_prev is None:
            # first frame is always an I-frame
            r = torch.ones(B, 1, 1, 1, device=device)
            g = g_hat
        else:
            # cheap change detector
            z = torch.abs(mag - mag_prev)
            z512 = F.max_pool2d(z, 2)
            r = model.gate(z)

            # scheduled sampling: with prob teacher_prob feed the updater the perfect
            # teacher state (stable early), else its OWN previous output (matches
            # inference, fixes exposure bias). anneal teacher_prob 1 -> 0 over training.
            use_teacher = (torch.rand(B, 1, 1, 1, device=device) < teacher_prob)
            g_prev = torch.where(use_teacher, g_teach_prev, g_own_prev)

            # P-frame updater: sparse residual correction of the cached gate
            delta, M = model.updater(z512, g_prev, res512)
            g_upd = torch.clamp(g_prev + M * delta, 0.0, 1.0)

            # soft blend in training (hard switch at inference); dist below keeps the
            # two branches agreeing so the soft/hard gap stays small
            g = r * g_hat + (1 - r) * g_upd

        cleaned = apply_gate(noisy_fft, g, H, W, device, DEPTH)
        cleaned_frames.append(cleaned)

        if call_loss:
            recon = recon + F.l1_loss(cleaned, clean_batch[:, t])
            recon_hat = recon_hat + F.l1_loss(
                apply_gate(noisy_fft, g_hat, H, W, device, DEPTH), clean_batch[:, t])
            budget = budget + r.mean()
            if g_own_prev is not None:
                dist = dist + F.mse_loss(g_upd, g_hat.detach())

        # advance BOTH caches so the next frame can choose teacher vs own
        g_own_prev = g.detach()
        g_teach_prev = g_hat.detach()
        mag_prev = mag.detach()

    cleaned = torch.stack(cleaned_frames, dim=1)

    if call_loss:
        loss = (recon + recon_hat + lam * budget + beta * dist) / T
        return MirageReturn(clean_img=cleaned, loss=loss, coarse_map=coarse_last)
    return MirageReturn(clean_img=cleaned, coarse_map=coarse_last)

def download_imagenet(dest_dir="./data"):
    dest_dir = os.path.abspath(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)
    url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
    target_path = os.path.join(dest_dir, "imagenette2-320.tgz")
    extracted_path = os.path.join(dest_dir, "imagenette2-320")
    
    if not os.path.exists(extracted_path):
        urllib.request.urlretrieve(url, target_path)
        with tarfile.open(target_path, "r:gz") as tar:
            tar.extractall(path=dest_dir)
        # Clean up compressed tgz file
        os.remove(target_path)
        print("Dataset downloaded and extracted successfully.")
        
    return os.path.join(extracted_path, "train")

def plot_final_results(cleaned_img, original_img, noisy_img):
    _, ax = plt.subplots(2, 3, figsize=(18, 12))

    if torch.is_complex(cleaned_img):
        cleaned_img = cleaned_img.real

    cleaned_img = torch.clip(cleaned_img, 0, 1)
    
    cleaned_img_fft_mag = torch.log(torch.abs(fft2(cleaned_img)) + 1e-8)
    original_img_fft_mag = torch.log(torch.abs(fft2(original_img)) + 1e-8)
    noisy_img_fft_mag = torch.log(torch.abs(fft2(noisy_img)) + 1e-8)

    # the images
    ax[0, 0].imshow(cleaned_img[0].squeeze().permute(1, 2, 0).detach().cpu().numpy())
    ax[0, 1].imshow(original_img[0].squeeze().permute(1, 2, 0).detach().cpu().numpy())
    ax[0, 2].imshow(noisy_img[0].squeeze().permute(1, 2, 0).detach().cpu().numpy())
    
    # the ffts
    ax[1, 0].imshow(cleaned_img_fft_mag[0].squeeze().permute(1, 2, 0).detach().cpu().numpy(), cmap='gray')
    ax[1, 1].imshow(original_img_fft_mag[0].squeeze().permute(1, 2, 0).detach().cpu().numpy(), cmap='gray')
    ax[1, 2].imshow(noisy_img_fft_mag[0].squeeze().permute(1, 2, 0).detach().cpu().numpy(), cmap='gray')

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

def train(is_video = False):

    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    dist.init_process_group(backend="nccl", world_size=world_size, rank=local_rank)

    # TODO: Figure data path for video
    if not is_video:
        data_path = "./datasets/soumikrakshit/uhdm-dataset/train/train"
        val_path = "./datasets/soumikrakshit/uhdm-dataset/test/test"

    model = MirageNet(grid_size=GRID_SIZE)

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    dtype = torch.float32
    model.to(device).to(dtype)

    ckpt_path = os.path.join("..", "model", "mirage.safetensors")
    if os.path.exists(ckpt_path):
        ckpt = load_file(ckpt_path)
        model.load_state_dict(ckpt, strict=False)
        print("ckpt loaded")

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

    dataset = MirageDataset(data_path, size=1024, is_video=is_video, ram_cache_gigs = 13.0, world_size=world_size, local_rank=local_rank, agument=True)
    val_dataset = MirageDataset(val_path, size=1024, is_video=is_video, ram_cache_gigs=0.0, world_size=world_size, local_rank=local_rank, agument=False)

    # determinisim for val dataset
    generator = torch.Generator()
    generator.manual_seed(42)

    train_sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True)
    val_sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, seed=42)

    dataset_args = {"pin_memory":True, "num_workers":4, "persistent_workers": True }
    dataset = torch.utils.data.DataLoader(dataset, **dataset_args, batch_size = 32, sampler=train_sampler)
    val_dataset = torch.utils.data.DataLoader(val_dataset, **dataset_args, batch_size = 16, sampler=val_sampler, generator=generator)

    num_epochs = 30
    optimizer = SOAP(split_decay(model, weight_decay=1e-3, lr=1e-3))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    optimizer.state.clear()

    num_of_vals = 50
    noop_val_loss = 0
    noop_calc_done = False
    best_val_loss = None
    ema_loss = 0.95
    accum_grad = 1

    if local_rank == 0:
        print("started training")
        print(f"model size: {model.module.count_parameters()}")

    start_epoch = 5
    for epoch in range(start_epoch, num_epochs + 1 + start_epoch):
        if local_rank == 0:
            print(f"Epoch: {epoch}")

        smoothed_loss = None
        smoothed_acc = None
        smoothed_loss1 = smoothed_loss2 = smoothed_loss3 = None
        optimizer.zero_grad()

        train_sampler.set_epoch(epoch)

        for i, (clean_img, noisy_img) in enumerate(dataset):

            if clean_img is None:
                continue

            clean_img = clean_img.to(device, non_blocking=True).float() / 255.0
            noisy_img = noisy_img.to(device, non_blocking=True).float() / 255.0

            # NOTE: the datasets with synth (img, noise) pairs create images with different
            # details, high-level frequencies that confuses the model in training
            # solution is to create an image of img = gt + extracted_noise
            with torch.no_grad():
                noisy_img, moire_noise = extract_apply_moire(clean_img, noisy_img, device)

            output = forward_pass(noisy_img.to(dtype), moire_noise, model.module, device, call_loss=True, is_video=is_video)
            loss = output.loss

            loss /= accum_grad

            is_step = ((i + 1) % accum_grad) == 0
            with (model.no_sync() if not is_step else nullcontext()):
                loss.backward()
            if is_step:
                optimizer.step()
                optimizer.zero_grad()

            if smoothed_loss is None:
                smoothed_loss = loss.detach().item() * accum_grad
                smoothed_acc = output.stage1_acc_val
                smoothed_loss1, smoothed_loss2, smoothed_loss3 = output.other_loss[1], output.other_loss[2], output.other_loss[0]
            else:
                smoothed_loss = smoothed_loss * ema_loss + (1 - ema_loss) * loss.detach().item() * accum_grad
                smoothed_acc = smoothed_acc * ema_loss + (1 - ema_loss) * output.stage1_acc_val
                smoothed_loss1 = smoothed_loss1 * ema_loss + (1 - ema_loss) * output.other_loss[1]
                smoothed_loss2 = smoothed_loss2 * ema_loss + (1 - ema_loss) * output.other_loss[2]
                smoothed_loss3 = smoothed_loss3 * ema_loss + (1 - ema_loss) * output.other_loss[0]

        if local_rank == 0:
            other_mean = output.other_mean
            other_depth = output.other_depth
            print(
                f"Epoch {epoch} Complete | Smoothed Loss: {smoothed_loss:.5f} | Stage1 IoU: {smoothed_acc:.5f} | "
                f"Pix Err/Pred Blocks: {other_mean[0]:.5f}/{other_mean[1]:.5f} | "
                f"Stage1 Stats pred/true/peaks: {other_depth[0]:.5f}/{other_depth[1]:.5f}/{other_depth[2]:.5f} | ",
                flush=True
            )
            with torch.no_grad():
                print(f"stage1_bce={smoothed_loss1:.5f} stage2_heatmap={smoothed_loss2:.5f} count_loss={smoothed_loss3:.5f}", flush=True)
        scheduler.step()

        val_loss = 0
        model.eval()
        with torch.no_grad():
            for i, (clean_img, noisy_img) in enumerate(val_dataset):

                if clean_img is None:
                    continue

                clean_img = clean_img.to(device, non_blocking=True).float() / 255.0
                noisy_img = noisy_img.to(device, non_blocking=True).float() / 255.0

                output = forward_pass(noisy_img.to(dtype), None, model.module, device, call_loss=False, is_video=is_video)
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
    train(is_video=False)
