import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import tarfile
import numpy as np
import urllib.request
from soap import SOAP
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch.distributed as dist
from dataclasses import dataclass
import torch.utils.checkpoint as cp
from dataset_synth import MirageDataset
from model import SpectralAttenuationNet
from fourier import extract_apply_moire
from safetensors.torch import save_file, load_file
from fourier import fft2, ifft2, to_log_polar, render_notch_filter

@dataclass
class MirageReturn:
    clean_img: torch.Tensor
    mask_mean: int
    mask_std: int
    loss: torch.Tensor = None

def mirage_loss_function(moire_fft, fft_img_updated, clean_fft, moire_lp, clean_img_lp,
                          raw_model_out, attentuation_mask, ideal_mask, image_shape, dc_protect,
                          alpha_temporal=0.01, is_video=False):
    heatmap, params = raw_model_out
    B, T = image_shape

    # since topk is non-differentiable, this is the only signal that
    # teaches the model where to put the notches
    with torch.no_grad():
        target_heatmap = (moire_lp - clean_img_lp).clamp(min=0.0)
        target_heatmap = target_heatmap.mean(dim=1, keepdim=True)
        target_heatmap = target_heatmap / (target_heatmap.amax(dim=(-2, -1), keepdim=True) + 1e-8)

    heatmap_loss = F.l1_loss(heatmap, target_heatmap)

    with torch.no_grad():
        moire_abs = torch.abs(moire_fft)
        clean_abs = torch.abs(clean_fft)
        excess_mask_cartesian = torch.sigmoid((torch.log1p(moire_abs) - torch.log1p(clean_abs)) * 10.0).mean(dim=1, keepdim=True)

    mask_loss = (torch.abs(attentuation_mask - ideal_mask) * excess_mask_cartesian).sum() / (excess_mask_cartesian.sum() + 1e-8)

    fft_log_diff = torch.log1p(torch.abs(fft_img_updated)) - torch.log1p(torch.abs(clean_fft))
    fft_loss = (torch.abs(fft_log_diff) * (1 - dc_protect)).mean()

    loss = 2.0 * heatmap_loss + mask_loss + fft_loss

    loss_temp = 0.0
    if is_video:
        H_map = heatmap.view(B, T, 1, heatmap.size(-2), heatmap.size(-1))
        P_map = params.view(B, T, 3, params.size(-2), params.size(-1))
        loss_temp = (F.l1_loss(H_map[:, 1:], H_map[:, :-1]) + 
                     F.l1_loss(P_map[:, 1:], P_map[:, :-1])) * alpha_temporal

    return loss + loss_temp

_cache = {}

# protect the dc and low frequencies are moire live in the mid-to-high frequencies
def get_dc_mask(H, W, device):
    cache_key = (H, W, str(device))
    if cache_key not in _cache:
        ys = torch.linspace(-1, 1, H, device=device)
        xs = torch.linspace(-1, 1, W, device=device)
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        pixel_space_r = torch.sqrt((xx * W/2) ** 2 + (yy * H/2) ** 2).unsqueeze(0).unsqueeze(0)
        _cache[cache_key] = pixel_space_r
    return _cache[cache_key]

def forward_pass(moire_batch, clean_batch, model, device, call_loss=True, is_video=False):

    n_r = 128
    n_theta = 128
    K = 16
    ksize = 31

    sigma_min, sigma_max = 4.0, 16.0
    f_min, f_max = 0.01, 0.707
    GLOBAL_MIN = -10.5
    GLOBAL_MAX = 40.0

    if moire_batch.ndim == 4:
        moire_batch = moire_batch.unsqueeze(0)
    if clean_batch.ndim == 4:
        clean_batch = clean_batch.unsqueeze(0)

    B, T, C, H, W = moire_batch.shape
    BT = B * T

    moire_batch = moire_batch.view(BT, C, H, W).to(device)
    clean_batch = clean_batch.view(BT, C, H, W).to(device)

    moire_fft_img = fft2(moire_batch)
    del moire_batch
    
    mag_from_moire = torch.log(torch.abs(moire_fft_img) + 1e-8)

    def spectral_residual(ksize, input):
        pad = ksize // 2    
        mag = F.pad(input, (pad, pad, pad, pad), mode="circular")
        mag_blurred = F.avg_pool2d(mag, kernel_size=ksize, stride=1, padding=0)
        del mag
        return input - mag_blurred

    spectral_residual_mag = spectral_residual(ksize, mag_from_moire).clamp(GLOBAL_MIN, GLOBAL_MAX)
    del mag_from_moire

    moire_fft_mag = (spectral_residual_mag - GLOBAL_MIN) / (GLOBAL_MAX - GLOBAL_MIN)
    del spectral_residual_mag

    dummy = torch.zeros(1, device=device, requires_grad=True)

    def to_log_polar_and_model(moire_fft_mag, dummy):
        moire_lp = to_log_polar(moire_fft_mag, n_r=n_r, n_theta=n_theta, f_min=f_min, f_max=f_max)
        heat, off, par = model(moire_lp)
        return heat, off, par, moire_lp
    
    heatmap, offsets, params, moire_lp = cp.checkpoint(
        to_log_polar_and_model, moire_fft_mag, dummy, use_reentrant=False
    )
    del moire_fft_mag

    log_r_vals = torch.linspace(np.log(f_min), np.log(f_max), n_r, device=device)
    theta_vals = torch.linspace(0, 2 * torch.pi * (1 - (1/n_theta)), n_theta, device=device)
    grid_log_r, grid_theta = torch.meshgrid(log_r_vals, theta_vals, indexing='ij')
    grid_log_r = grid_log_r.reshape(1, 1, n_r, n_theta)
    grid_theta = grid_theta.reshape(1, 1, n_r, n_theta)

    flat_heatmap = heatmap.view(BT, 1, -1)
    _, topk_indices = torch.topk(flat_heatmap, K, dim=2)

    flat_log_r = grid_log_r.reshape(1, 1, -1).expand(BT, 1, -1)
    flat_theta = grid_theta.reshape(1, 1, -1).expand(BT, 1, -1)
    base_log_r = torch.gather(flat_log_r, 2, topk_indices)
    base_theta = torch.gather(flat_theta, 2, topk_indices)

    flat_offsets = offsets.view(BT, 2, -1)
    flat_params = params.view(BT, 3, -1)
    idx_expanded_off = topk_indices.expand(-1, 2, -1)
    idx_expanded_par = topk_indices.expand(-1, 3, -1)
    
    gathered_offsets = torch.gather(flat_offsets, 2, idx_expanded_off)
    gathered_params = torch.gather(flat_params, 2, idx_expanded_par)

    final_log_r = base_log_r.squeeze(1) + gathered_offsets[:, 0, :]
    final_theta = base_theta.squeeze(1) + gathered_offsets[:, 1, :]
    
    notch_params = torch.stack([
        final_log_r, final_theta, gathered_params[:, 0, :], gathered_params[:, 1, :], gathered_params[:, 2, :]  
    ], dim=-1) 

    returned_mask = render_notch_filter(notch_params, (H, W), sigma_range=(sigma_min, sigma_max))

    pixel_space_r = get_dc_mask(H, W, device)
    dc_protect = torch.exp(- (pixel_space_r / 32.0)**2)

    # attentuation_mask is (BT, 1, H, W)
    attentuation_mask = returned_mask * (1 - dc_protect) + dc_protect
    del returned_mask

    # Compute mean/std before expanding to 3 channels
    mean = attentuation_mask.detach().mean().item()
    std = attentuation_mask.detach().abs().std().item()

    fft_clean_img = fft2(clean_batch)
    attentuation_mask_expanded = attentuation_mask.expand(-1, C, -1, -1)

    fft_img_updated_chunks = []
    chunk = 4
    for i in range(0, BT, chunk):
        mask_chunk = attentuation_mask_expanded[i:i+chunk]
        fft_chunk = moire_fft_img[i:i+chunk]
        fft_img_updated_chunks.append(fft_chunk * mask_chunk)
    fft_img_updated = torch.cat(fft_img_updated_chunks, dim=0)
    del fft_img_updated_chunks, attentuation_mask_expanded

    img_updated = ifft2(fft_img_updated)
    if torch.is_complex(img_updated):
        img_updated = img_updated.real

    loss = None
    if call_loss:
        with torch.no_grad():
            clean_img_mag = spectral_residual(ksize, torch.log(torch.abs(fft_clean_img) + 1e-8)).clamp(GLOBAL_MIN, GLOBAL_MAX)
            clean_img_mag = (clean_img_mag - GLOBAL_MIN) / (GLOBAL_MAX - GLOBAL_MIN)
            clean_img_lp = to_log_polar(clean_img_mag, n_r=n_r, n_theta=n_theta, f_min=f_min, f_max=f_max)

        with torch.no_grad():
            eps = 1e-6 * torch.abs(moire_fft_img).mean()
            ideal_mask = (torch.abs(fft_clean_img) / (torch.abs(moire_fft_img) + eps)).clamp(0.0, 1.0)
            ideal_mask = ideal_mask.mean(dim=1, keepdim=True)
            ideal_mask = ideal_mask * (1 - dc_protect) + dc_protect

        loss = mirage_loss_function(
            moire_fft_img, fft_img_updated, fft_clean_img, moire_lp, clean_img_lp,
            (heatmap, params), attentuation_mask, ideal_mask, (B, T), is_video=is_video, dc_protect=dc_protect
        )

        log_sr_raw = gathered_params[:, 0, :]
        log_st_raw = gathered_params[:, 1, :]
        sr = log_sr_raw.exp()
        st = log_st_raw.exp()
        excess_sr = (sr - sigma_max).clamp(min=0) + (sigma_min - sr).clamp(min=0)
        excess_st = (st - sigma_max).clamp(min=0) + (sigma_min - st).clamp(min=0)
        param_reg_loss = (excess_sr**2 + excess_st**2).mean()
        loss = loss + (0.01 * param_reg_loss)

    return MirageReturn(clean_img=img_updated, loss=loss, mask_mean=mean, mask_std=std)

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
    _, ax = plt.subplots(1, 3, figsize=(18, 6))

    if torch.is_complex(cleaned_img):
        cleaned_img = cleaned_img.real

    cleaned_img = torch.clip(cleaned_img, 0, 1)

    ax[0].imshow(cleaned_img[0].squeeze().permute(1, 2, 0).detach().cpu().numpy())
    ax[1].imshow(original_img[0].squeeze().permute(1, 2, 0).detach().cpu().numpy())
    ax[2].imshow(noisy_img[0].squeeze().permute(1, 2, 0).detach().cpu().numpy())

    ax[0].axis("off")
    ax[1].axis("off")
    ax[2].axis("off")

    ax[0].set_title("Cleaned Image")
    ax[1].set_title("Original Clean Image")
    ax[2].set_title("Noisy Image")

    plt.savefig("compare.png")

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

    model = SpectralAttenuationNet(in_ch=3)

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    dtype = torch.float32
    model.to(device).to(dtype)


    ckpt_path = os.path.join("..", "model", "mirage.safetensors")
    if os.path.exists(ckpt_path):
        ckpt = load_file(ckpt_path)
        model.load_state_dict(ckpt)
        print("ckpt loaded")

    model = torch.nn.parallel.DistributedDataParallel(
        model,
        output_device=local_rank,
        device_ids=[local_rank],
        find_unused_parameters=False,
        bucket_cap_mb=100,
        static_graph=False
    )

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
    ema_std = ema_mean = ema_loss = 0.95
    accum_grad = 4

    if local_rank == 0:
        print("started training")
        print(f"model size: {model.module.count_parameters()}")

    for epoch in range(1, num_epochs + 1):
        if local_rank == 0:
            print(f"Epoch: {epoch}")

        smoothed_loss = None
        smoothed_mean = None
        smoothed_std = None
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
                noisy_img = extract_apply_moire(clean_img, noisy_img, device)

            output = forward_pass(noisy_img.to(dtype), clean_img.to(dtype), model, device, call_loss=True, is_video=is_video)
            loss = output.loss

            loss /= accum_grad

            loss.backward()

            if ((i + 1) % accum_grad) == 0:
                optimizer.step()
                optimizer.zero_grad()

            if smoothed_loss is None:
                smoothed_loss = loss.detach().item() * accum_grad
                smoothed_mean = output.mask_mean
                smoothed_std = output.mask_std
            else:
                smoothed_loss = smoothed_loss * ema_loss + (1 - ema_loss) * loss.detach().item() * accum_grad
                smoothed_mean = smoothed_mean * ema_mean + (1 - ema_mean) * output.mask_mean
                smoothed_std = smoothed_std * ema_std + (1 - ema_std) * output.mask_std

        if local_rank == 0:
            print(f"Epoch {epoch} Complete | Smoothed Loss: {smoothed_loss:.5f} | Smoothed Mean: {smoothed_mean:.5f} | Smoothed STD: {smoothed_std:.5f}", flush=True)

        scheduler.step()

        val_loss = 0
        model.eval()
        with torch.no_grad():
            for i, (clean_img, noisy_img) in enumerate(val_dataset):

                if clean_img is None:
                    continue

                clean_img = clean_img.to(device, non_blocking=True).float() / 255.0
                noisy_img = noisy_img.to(device, non_blocking=True).float() / 255.0

                output = forward_pass(noisy_img.to(dtype), clean_img.to(dtype), model, device, call_loss=True, is_video=is_video)
                cleaned_img = output.clean_img

                val_loss += F.l1_loss(cleaned_img.real, clean_img.squeeze(1).to(device=device, dtype=dtype)).item()

                if not noop_calc_done:
                    noop_val_loss += F.l1_loss(noisy_img.to(device), clean_img.to(device)).item()

                if i == num_of_vals:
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

    dist.destroy_process_group()

if __name__ == "__main__":
    train(is_video=False)
