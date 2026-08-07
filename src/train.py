import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import cv2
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
import torch.utils.checkpoint as cp
from dataset_synth import MirageDataset
from safetensors.torch import save_file, load_file
from fourier import fft2, ifft2, extract_apply_moire, render_notch_filter

FFT_SIZE = 1024
GRID_SIZE = 16
BLOCK_SIZE = FFT_SIZE // GRID_SIZE
PATCH_SIZE = 128 # should be patch_size >= BLOCK_SIZE

def stage1_loss(logits, target_idx, pos_weight=50.0):
    B = logits.shape[0]

    # Create a binary target tensor where the true block indices are set to 1 and the rest are 0
    targets = torch.zeros_like(logits.view(B, -1))
    targets.scatter_(1, target_idx, 1.0)    
    targets = targets.view_as(logits)
    
    pos_weight_tensor = torch.tensor([pos_weight], device=logits.device)
    return torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)(logits, targets)

def stage1_iou_accuracy(logits, target_idx):
    # create a binary target tensor where the true block indices are set to 1 and the rest are 0
    target_mask = torch.zeros_like(logits)
    target_mask.scatter_(1, target_idx, 1.0)
    true_counts = target_mask.sum(dim=1).long()
    
    # get the predicted mask by taking the top K predictions
    order = torch.argsort(logits, dim=1, descending=True)
    ranks = torch.argsort(order, dim=1)
    pred_mask = (ranks < true_counts.unsqueeze(1)).float()

    # compute the intersection and union for IoU
    intersection = (pred_mask * target_mask).sum(dim=1)
    union = (pred_mask + target_mask).clamp(0, 1).sum(dim=1)
    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.mean().item()

def stage2_loss(pred_logits, target_gaussians):
    pred = torch.sigmoid(pred_logits)
    return soft_dice_loss(pred, target_gaussians)

def get_stage2_targets(local_true_x, local_true_y, patch_size, sigma, device):
    """Renders Gaussian targets at the exact local coordinates inside the patch."""
    ys = torch.arange(patch_size, device=device).float()
    xs = torch.arange(patch_size, device=device).float()
    yy, xx = torch.meshgrid(ys, xs, indexing='ij')
    
    # Expand for broadcasting: (BT, K, 1, 1)
    cx = local_true_x.unsqueeze(-1).unsqueeze(-1)
    cy = local_true_y.unsqueeze(-1).unsqueeze(-1)
    
    dist2 = (xx.unsqueeze(0).unsqueeze(0) - cx)**2 + (yy.unsqueeze(0).unsqueeze(0) - cy)**2
    gaussian = torch.exp(-0.5 * dist2 / (sigma**2))
    BT, K = local_true_x.shape
    return gaussian.view(BT * K, 1, patch_size, patch_size)

def gaussian_kernel(kernel_size = 11, sigma = 1.5, channels = 3, device = "cpu"):
    k = cv2.getGaussianKernel(kernel_size, sigma)
    k = torch.from_numpy(k @ k.T).float().to(device)
    k = k.expand(channels, 1, kernel_size, kernel_size)
    return k

@dataclass
class MirageReturn:
    clean_img: torch.Tensor
    loss: torch.Tensor = None
    other_loss: tuple = None
    stage1_acc_val: float = None
    other_mean: tuple = None
    other_depth: tuple = None

def soft_dice_loss(pred_mask, target_mask, smooth=1e-6):
    intersection = (pred_mask * target_mask).sum(dim=(-2, -1))
    union = pred_mask.sum(dim=(-2, -1)) + target_mask.sum(dim=(-2, -1))
    dice_score = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice_score.mean()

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

# TODO: video
def forward_pass(moire_batch, moire_noise, clean_batch, model, device, call_loss=True, is_video=False):
    GLOBAL_MIN = -10.5
    GLOBAL_MAX = 40.0

    LOCALIZATION_SIGMA = 4.0
    K = 32
    ksize = 31
    
    B, T, C, H, W = moire_batch.shape
    BT = B * T

    moire_batch = moire_batch.view(BT, C, H, W).to(device)
    clean_batch = clean_batch.view(BT, C, H, W).to(device)

    moire_fft_img = fft2(moire_batch)

    def spectral_residual(ksize, input):
        pad = ksize // 2    
        mag = F.pad(input, (pad, pad, pad, pad), mode="circular")
        mag_blurred = F.avg_pool2d(mag, kernel_size=ksize, stride=1, padding=0)
        del mag
        return input - mag_blurred

    mag_c = torch.log(torch.abs(moire_fft_img) + 1e-8)
    res_c = spectral_residual(ksize, mag_c).clamp(GLOBAL_MIN, GLOBAL_MAX)
    del mag_c

    moire_fft_mag = (res_c - GLOBAL_MIN) / (GLOBAL_MAX - GLOBAL_MIN)

    # hard prior: moire cannot live in DC corners, the JPEG grid band, or near the axes
    with torch.no_grad():
        py = torch.arange(H, device=device).view(H, 1).float()
        px = torch.arange(W, device=device).view(1, W).float()
        pdx = torch.minimum(px, W - px)
        pdy = torch.minimum(py, H - py)
        pgx = torch.minimum(px % 128, 128 - (px % 128))
        pgy = torch.minimum(py % 128, 128 - (py % 128))
        allowed = ((pdx*pdx + pdy*pdy) > 32**2) & ~((pgx <= 3) | (pgy <= 3)) & ~((pdx < 6) | (pdy < 6))
        allowed_f = allowed.float().view(1, 1, H, W)
        # soft per-cell allowed fraction (input cue) + hard block gate (logit penalty)
        prior_cell = F.adaptive_avg_pool2d(allowed_f, (GRID_SIZE, GRID_SIZE)).expand(BT, -1, -1, -1)
        allowed_blocks = F.adaptive_max_pool2d(allowed_f, (GRID_SIZE, GRID_SIZE))

    # stage 1 input: 4 cue channels instead of a single max-pooled map
    rng = GLOBAL_MAX - GLOBAL_MIN
    res_lum = res_c.amax(dim=1, keepdim=True)

    # channel 1+2: impulse detector + crowding cue (top-2 per block)
    cells = res_lum.view(BT, 1, GRID_SIZE, BLOCK_SIZE, GRID_SIZE, BLOCK_SIZE)
    cells = cells.permute(0, 1, 2, 4, 3, 5).reshape(BT, 1, GRID_SIZE, GRID_SIZE, BLOCK_SIZE * BLOCK_SIZE)
    top2 = cells.topk(2, dim=-1).values
    cell_max = (top2[..., 0] - GLOBAL_MIN) / rng
    cell_second = (top2[..., 1] - GLOBAL_MIN) / rng

    # channel 3: chroma dominance (screen moire is colored, content edges are gray)
    chroma = (res_c.max(dim=1).values - res_c.mean(dim=1)).unsqueeze(1)
    chroma_cell = F.adaptive_max_pool2d(chroma, (GRID_SIZE, GRID_SIZE)) / rng

    stage1_input = torch.cat([cell_max, cell_second, chroma_cell, prior_cell], dim=1)
    stage1_logits = model.stage1(stage1_input)
    del res_c, res_lum

    # blocks fully inside excluded zones can never win
    stage1_logits = stage1_logits + torch.log(allowed_blocks.view(1, -1) + 1e-6)

    if call_loss:
        moire_noise = moire_noise.view(BT, C, H, W).to(device)
        noise_fft_img = fft2(moire_noise)
        noise_mag = torch.log(torch.abs(noise_fft_img) + 1e-8)
        noise_mag_raw = spectral_residual(ksize, noise_mag)
        noise_mag_clamped = noise_mag_raw.clamp(GLOBAL_MIN, GLOBAL_MAX)
        del noise_mag, noise_mag_clamped

        # raw residual for thresholding (un-normalized)
        res_raw = noise_mag_raw.amax(dim=1)
        del noise_mag_raw
        
        # create a mask to only search one half-plane and exclude DC, JPEG grid, and axes
        with torch.no_grad():
            y_coords = torch.arange(H, device=device).view(H, 1).float()
            x_coords = torch.arange(W, device=device).view(1, W).float()
            
            # Wrap-aware DC exclusion (protects all 4 corners)
            dx = torch.minimum(x_coords, W - x_coords)
            dy = torch.minimum(y_coords, H - y_coords)
            dc_excluded = (dx*dx + dy*dy) > (32**2)
            
            # Hermitian half-plane:
            # Keep x > 0 and x < W/2 (all y)
            # If x == 0 or x == W/2, only keep y <= H/2
            half_plane_mask = (
                ((x_coords > 0) & (x_coords < W // 2)) | 
                (((x_coords == 0) | (x_coords == W // 2)) & (y_coords <= H // 2))
            )
            
            # Exclude a band around the DCT grid (±3 bins) to prevent JPEG leakage
            gx = torch.minimum(x_coords % 128, 128 - (x_coords % 128))
            gy = torch.minimum(y_coords % 128, 128 - (y_coords % 128))
            is_jpeg_artifact = (gx <= 3) | (gy <= 3)
            
            # Exclude near-axis low-frequency content
            near_axis = (dx < 6) | (dy < 6)
            
            base_mask = half_plane_mask & dc_excluded & ~is_jpeg_artifact & ~near_axis
            
            # Adaptive threshold: 3*MAD, capped at half the strongest candidate
            res_flat = res_raw.view(BT, -1)
            
            med = res_flat.median(dim=1, keepdim=True).values
            mad = (res_flat - med).abs().median(dim=1, keepdim=True).values
            sigma_rob = 1.4826 * mad
            
            res_raw_masked = res_raw.clone()
            res_raw_masked[~base_mask.unsqueeze(0).expand(BT, -1, -1)] = -1e9
            peak_val = res_raw_masked.view(BT, -1).amax(dim=1, keepdim=True)
            
            thr = torch.minimum(med + 3.0 * sigma_rob, 0.5 * peak_val).view(BT, 1, 1)
            
            # Iterative NMS with wrap-aware distance
            true_topk_indices = torch.zeros(BT, K, dtype=torch.long, device=device)
            temp_mag = res_raw_masked
            xx = torch.arange(W, device=device).view(1, 1, W)
            yy = torch.arange(H, device=device).view(1, H, 1)
            
            for k in range(K):
                val, idx = temp_mag.view(BT, -1).max(dim=1)
                
                # Fallback to previous index if below threshold to maintain valid grid blocks
                if k == 0:
                    safe_idx = idx
                else:
                    safe_idx = torch.where(val >= thr.squeeze(-1).squeeze(-1), idx, true_topk_indices[:, k-1])
                    
                true_topk_indices[:, k] = safe_idx
                
                x_idx = (safe_idx % W).view(BT, 1, 1)
                y_idx = (safe_idx // W).view(BT, 1, 1)
                
                dxn = torch.minimum(torch.abs(xx - x_idx), W - torch.abs(xx - x_idx))
                dyn = torch.minimum(torch.abs(yy - y_idx), H - torch.abs(yy - y_idx))
                suppress_mask = (dxn*dxn + dyn*dyn) < (8**2)
                temp_mag[suppress_mask] = -1e9
    
        true_y = (true_topk_indices // W).float()
        true_x = (true_topk_indices % W).float()

        true_block_x = (true_x / BLOCK_SIZE).long().clamp(0, GRID_SIZE - 1)
        true_block_y = (true_y / BLOCK_SIZE).long().clamp(0, GRID_SIZE - 1)
        true_block_idx_1d = (true_block_y * GRID_SIZE + true_block_x).long()

        loss1 = stage1_loss(stage1_logits, true_block_idx_1d)
        stage1_acc_val = stage1_iou_accuracy(stage1_logits, true_block_idx_1d)
        
        # Select K_pos true positives and K_neg random negatives for stage 2
        K_pos = K // 2
        K_neg = K - K_pos
        true_block_idx_pos = true_block_idx_1d[:, :K_pos]

        with torch.no_grad():
            # we sample the highest ranked wrong blocks
            probs = torch.softmax(stage1_logits, dim=1).clone()
            probs.scatter_(1, true_block_idx_1d, -1.0)
            
            # sample 4 times more than needed for variety
            _, candidate_indices = torch.topk(probs, K_neg * 4, dim=1)
            
            # randomly sample K_neg from that pool
            rand_idx = torch.randint(0, K_neg * 4, (BT, K_neg), device=device)
            neg_block_idx = torch.gather(candidate_indices, 1, rand_idx)

        all_crop_indices = torch.cat([true_block_idx_pos, neg_block_idx], dim=1)
    else:
        loss1 = torch.tensor(0.0, device=device)
        stage1_acc_val = 0.0
        with torch.no_grad():
            _, all_crop_indices = torch.topk(stage1_logits, K, dim=1)

    # convert 1D indices back to 2D grid coordinates for cropping
    crop_grid_y = (all_crop_indices // GRID_SIZE).float()
    crop_grid_x = (all_crop_indices % GRID_SIZE).float()
    crop_centers_x = crop_grid_x * BLOCK_SIZE + (BLOCK_SIZE / 2.0)
    crop_centers_y = crop_grid_y * BLOCK_SIZE + (BLOCK_SIZE / 2.0)

    # Crop PATCH_SIZE x PATCH_SIZE patches using grid_sample
    half = PATCH_SIZE // 2
    norm_x = (2.0 * crop_centers_x / (W - 1)) - 1.0
    norm_y = (2.0 * crop_centers_y / (H - 1)) - 1.0
    
    offsets = torch.arange(-half, half, device=device).float()
    grid_y, grid_x = torch.meshgrid(offsets, offsets, indexing='ij')
    scale = 2.0 / (W - 1)
    
    sample_x = norm_x.view(BT, K, 1, 1) + grid_x.view(1, 1, PATCH_SIZE, PATCH_SIZE) * scale
    sample_y = norm_y.view(BT, K, 1, 1) + grid_y.view(1, 1, PATCH_SIZE, PATCH_SIZE) * scale
    
    grid = torch.stack([sample_x, sample_y], dim=-1).view(BT * K, PATCH_SIZE, PATCH_SIZE, 2)
    fft_mag_exp = moire_fft_mag.mean(dim=1, keepdim=True).expand(-1, K, -1, -1).reshape(BT * K, 1, H, W)
    
    patches = F.grid_sample(fft_mag_exp, grid, mode='bilinear', padding_mode='border', align_corners=True)
    del fft_mag_exp, moire_fft_mag

    # stage 2 forward
    chunk_size = 64 
    heatmap_logits_list = []
    depth_logits_list = []    
    for i in range(0, patches.shape[0], chunk_size):
        h, d = cp.checkpoint(model.stage2, patches[i:i+chunk_size], use_reentrant=False)
        heatmap_logits_list.append(h)
        depth_logits_list.append(d)

    heatmap_logits = torch.cat(heatmap_logits_list, dim=0)
    depth_logits = torch.cat(depth_logits_list, dim=0).view(BT, K)
    
    def apply_notches(fft_img, heat_logits, d_logits, c_x, c_y, h_size, w_size, h_h, c_size, dev):
        b_t = fft_img.shape[0]
        k_size = d_logits.shape[1]
        p_size = heat_logits.shape[-1]
        
        NOTCH_SIGMA = torch.full((b_t, k_size), 6.0, device=dev) 
        stage2_probs = torch.sigmoid(heat_logits).view(b_t, k_size, p_size, p_size)
        
        # argmax locks onto the strongest blob instead of the centroid between blobs
        _, am = stage2_probs.view(b_t, k_size, -1).max(dim=-1)
        local_x = (am % p_size).float()
        local_y = (am // p_size).float()
        
        refined_x = (c_x - h_h) + local_x - (w_size / 2.0)
        refined_y = (c_y - h_h) + local_y - (h_size / 2.0)

        # hard gate: false positives must not carve content at all
        # (render_notch_filter must clamp depth min to 0.0 for this to fully switch off)
        depth_probs = torch.sigmoid(d_logits)
        depth = depth_probs * (depth_probs > 0.5)
        
        # self-consistent wrap-aware DC protection
        y_coords = torch.arange(h_size, device=dev).view(h_size, 1).float()
        x_coords = torch.arange(w_size, device=dev).view(1, w_size).float()
        dx = torch.minimum(x_coords, w_size - x_coords)
        dy = torch.minimum(y_coords, h_size - y_coords)
        r2 = dx*dx + dy*dy
        dc_protect = torch.exp(-r2 / (2 * 16.0**2))

        fft_img_updated_chunks = []
        chunk = 4
        for i in range(0, b_t, chunk):
            r_mask = render_notch_filter(
                refined_x[i:i+chunk], 
                refined_y[i:i+chunk], 
                depth[i:i+chunk], 
                (h_size, w_size), dev, 
                sigma=NOTCH_SIGMA[i:i+chunk]
            )
            
            att_mask = r_mask * (1 - dc_protect) + dc_protect
            del r_mask
            
            mask_chunk = att_mask.expand(-1, c_size, -1, -1)
            fft_chunk = fft_img[i:i+chunk]
            fft_img_updated_chunks.append(fft_chunk * mask_chunk)
            
        fft_img_updated = torch.cat(fft_img_updated_chunks, dim=0)
        del fft_img_updated_chunks, fft_img

        img_updated = ifft2(fft_img_updated)

        if torch.is_complex(img_updated):
            img_updated = img_updated.real

        return img_updated

    if call_loss:
        # --- LOSS 2: Localization heatmap ---
        # union of gaussians over ALL true spikes inside each pos crop, so two
        # spikes sharing a block no longer give contradictory single-blob targets
        target_gaussian = torch.zeros(BT * K_pos, 1, PATCH_SIZE, PATCH_SIZE, device=device)
        for k in range(K):
            tx = (true_x[:, k:k+1] - (crop_centers_x[:, :K_pos] - half)).clamp(0, PATCH_SIZE - 1)
            ty = (true_y[:, k:k+1] - (crop_centers_y[:, :K_pos] - half)).clamp(0, PATCH_SIZE - 1)
            inside = ((true_x[:, k:k+1] >= crop_centers_x[:, :K_pos] - half) &
                      (true_x[:, k:k+1] < crop_centers_x[:, :K_pos] + half) &
                      (true_y[:, k:k+1] >= crop_centers_y[:, :K_pos] - half) &
                      (true_y[:, k:k+1] < crop_centers_y[:, :K_pos] + half))
            g = get_stage2_targets(tx, ty, PATCH_SIZE, LOCALIZATION_SIGMA, device)
            g = torch.where(inside.view(BT * K_pos, 1, 1, 1), g, torch.zeros_like(g))
            target_gaussian = torch.maximum(target_gaussian, g)
        
        heatmap_pos = heatmap_logits.view(BT, K, 1, PATCH_SIZE, PATCH_SIZE)[:, :K_pos].reshape(BT * K_pos, 1, PATCH_SIZE, PATCH_SIZE)
        loss2 = stage2_loss(heatmap_pos, target_gaussian)

        with torch.no_grad():
            # predicted coordinates via argmax (locks onto the strongest blob)
            stage2_probs_dbg = torch.sigmoid(heatmap_pos)
            _, am_dbg = stage2_probs_dbg.view(BT * K_pos, -1).max(dim=-1)
            pred_x = (am_dbg % PATCH_SIZE).float()
            pred_y = (am_dbg // PATCH_SIZE).float()
            
            # error against the NEAREST true spike in each crop
            all_tx = true_x.unsqueeze(1) - (crop_centers_x[:, :K_pos].unsqueeze(2) - half)
            all_ty = true_y.unsqueeze(1) - (crop_centers_y[:, :K_pos].unsqueeze(2) - half)
            d2 = (all_tx - pred_x.view(BT, K_pos, 1))**2 + (all_ty - pred_y.view(BT, K_pos, 1))**2
            mean_px_error = torch.sqrt(d2.min(dim=2).values).mean().item()

        target_depth = torch.cat([
            torch.full((BT, K_pos), 0.9, device=device),
            torch.full((BT, K_neg), 0.1, device=device)
        ], dim=1)
        
        loss_depth = F.binary_cross_entropy_with_logits(depth_logits, target_depth)
        
        total_loss = loss1 + loss2 + loss_depth
        other_loss = (loss_depth.item(), loss1.item(), loss2.item())

        with torch.no_grad():
            depth_probs = torch.sigmoid(depth_logits)
            depth_std = depth_probs.std().item()
            depth_pos_mean = depth_probs[:, :K_pos].mean().item()
            depth_neg_mean = depth_probs[:, K_pos:].mean().item()
        
        return MirageReturn(
            clean_img=None,
            loss=total_loss, 
            other_loss=other_loss, 
            stage1_acc_val=stage1_acc_val, 
            other_mean=(mean_px_error, loss_depth.item()),
            other_depth=(depth_pos_mean, depth_neg_mean, depth_std)
        )

    img_updated = apply_notches(moire_fft_img, heatmap_logits, depth_logits, crop_centers_x, crop_centers_y, H, W, half, C, device)    
    return MirageReturn(clean_img=img_updated)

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

            output = forward_pass(noisy_img.to(dtype), moire_noise, clean_img.to(dtype), model.module, device, call_loss=True, is_video=is_video)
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
                f"Epoch {epoch} Complete | Smoothed Loss: {smoothed_loss:.5f} | Stage1 Acc: {smoothed_acc:.5f} |"
                f" Pix Err/Depth: {other_mean[0]:.5f}/{other_mean[1]:.5f} | "
                f"Depth Stats: {other_depth[0]:.5f}/{other_depth[1]:.5f}/{other_depth[2]:.5f} | ",
                flush=True
            )
            with torch.no_grad():
                print(f"raw: loss1={smoothed_loss1:.5f} loss2={smoothed_loss2:.5f} loss3={smoothed_loss3:.5f}", flush=True)

        scheduler.step()

        val_loss = 0
        model.eval()
        with torch.no_grad():
            for i, (clean_img, noisy_img) in enumerate(val_dataset):

                if clean_img is None:
                    continue

                clean_img = clean_img.to(device, non_blocking=True).float() / 255.0
                noisy_img = noisy_img.to(device, non_blocking=True).float() / 255.0

                output = forward_pass(noisy_img.to(dtype), None, clean_img.to(dtype), model.module, device, call_loss=False, is_video=is_video)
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
