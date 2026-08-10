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
import torch.utils.checkpoint as cp
from dataset_synth import MirageDataset
from safetensors.torch import save_file, load_file
from fourier import fft2, ifft2, extract_apply_moire, render_notch_filter

FFT_SIZE = 1024
GRID_SIZE = 16
BLOCK_SIZE = FFT_SIZE // GRID_SIZE
PATCH_SIZE = 128 # should be patch_size >= BLOCK_SIZE

def dynamic_stage1(probs, max_k, min_floor=0.05, max_floor=0.80):

    device = probs.device
    BT = probs.shape[0]

    vals, all_crop_indices = torch.topk(probs, max_k, dim=1)

    # ------------------------------------------------------------
    # Robust per-image background/noise estimate.
    #
    # Most blocks should be background, so median + MAD gives
    # a robust estimate of the non-moire probability floor.
    # ------------------------------------------------------------
    flat_probs = probs.view(BT, -1)

    med = flat_probs.median(dim=1).values
    mad = (flat_probs - med.unsqueeze(1)).abs().median(dim=1).values

    # 1.4826 * MAD is a robust sigma estimate.
    floor = med + 3.0 * 1.4826 * mad

    floor = floor.clamp(min_floor, max_floor).unsqueeze(1)  # (BT, 1)

    soft_count = probs.sum(dim=1).round().long()

    above_floor = vals >= floor
    above_count = above_floor.sum(dim=1).long()

    use_count = torch.maximum(soft_count, above_count)
    use_count = use_count.clamp(0, max_k)

    k_range = torch.arange(max_k, device=device).unsqueeze(0)

    keep_bool = (k_range < use_count.unsqueeze(1)) & above_floor

    denom = (1.0 - floor).clamp(min=1e-6)

    depth = (vals - floor) / denom
    depth = depth.clamp(0.0, 1.0)

    depth = keep_bool.float() * depth

    return all_crop_indices, vals, keep_bool, depth

def make_base_mask(H, W, device):
    y_coords = torch.arange(H, device=device).view(H, 1).float()
    x_coords = torch.arange(W, device=device).view(1, W).float()

    dx = torch.minimum(x_coords, W - x_coords)
    dy = torch.minimum(y_coords, H - y_coords)

    dc_excluded = (dx * dx + dy * dy) > (32 ** 2)

    half_plane_mask = (
        ((x_coords > 0) & (x_coords < W // 2)) |
        (((x_coords == 0) | (x_coords == W // 2)) & (y_coords <= H // 2))
    )

    gx = torch.minimum(x_coords % 128, 128 - (x_coords % 128))
    gy = torch.minimum(y_coords % 128, 128 - (y_coords % 128))
    is_jpeg_artifact = (gx <= 3) | (gy <= 3)

    near_axis = (dx < 6) | (dy < 6)

    base_mask = half_plane_mask & dc_excluded & ~is_jpeg_artifact & ~near_axis
    return base_mask


def stage1_detection_loss(logits, target_mask, pos_weight_max=12.0):
    num_pos = target_mask.sum().clamp(min=1.0)
    num_neg = target_mask.numel() - target_mask.sum()

    pos_weight = (num_neg / num_pos).clamp(1.0, pos_weight_max)
    pos_weight = torch.tensor([pos_weight.item()], device=logits.device)

    return F.binary_cross_entropy_with_logits(
        logits,
        target_mask,
        pos_weight=pos_weight
    )


def stage1_threshold_iou(logits, target_mask, thresh=0.5):
    pred = (torch.sigmoid(logits) >= thresh).float()

    intersection = (pred * target_mask).sum(dim=1)
    union = ((pred + target_mask) > 0).float().sum(dim=1)

    iou = (intersection + 1e-6) / (union + 1e-6)
    return iou.mean().item()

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

@dataclass
class MirageReturn:
    clean_img: torch.Tensor
    loss: torch.Tensor = None
    other_loss: tuple = None
    stage1_acc_val: float = None
    other_mean: tuple = None
    other_depth: tuple = None

# TODO: video
def forward_pass(moire_batch, moire_noise, model, device, call_loss=True, is_video=False):
    GLOBAL_MIN = -10.5
    GLOBAL_MAX = 40.0

    LOCALIZATION_SIGMA = 4.0
    ksize = 31

    STAGE1_THRESHOLD = 0.35

    TRAIN_STAGE2_CROPS = 32
    INFER_STAGE2_CROPS = 64

    # Number of peaks extracted from ground-truth noise during training
    NMS_CANDIDATES = 64

    COUNT_LOSS_WEIGHT = 0.05

    B, T, C, H, W = moire_batch.shape
    BT = B * T

    moire_batch = moire_batch.view(BT, C, H, W).to(device)

    moire_fft_img = fft2(moire_batch)

    def spectral_residual(ksize, input):
        pad = ksize // 2
        mag = F.pad(input, (pad, pad, pad, pad), mode="circular")
        mag_blurred = F.avg_pool2d(mag, kernel_size=ksize, stride=1, padding=0)
        return input - mag_blurred

    mag_c = torch.log(torch.abs(moire_fft_img) + 1e-8)
    res_c = spectral_residual(ksize, mag_c).clamp(GLOBAL_MIN, GLOBAL_MAX)

    moire_fft_mag = (res_c - GLOBAL_MIN) / (GLOBAL_MAX - GLOBAL_MIN)

    # ------------------------------------
    # disallow DC corners, JPEG grid, axes
    # ------------------------------------
    with torch.no_grad():
        py = torch.arange(H, device=device).view(H, 1).float()
        px = torch.arange(W, device=device).view(1, W).float()

        pdx = torch.minimum(px, W - px)
        pdy = torch.minimum(py, H - py)

        pgx = torch.minimum(px % 128, 128 - (px % 128))
        pgy = torch.minimum(py % 128, 128 - (py % 128))

        allowed = (
            ((pdx * pdx + pdy * pdy) > 32 ** 2) &
            ~((pgx <= 3) | (pgy <= 3)) &
            ~((pdx < 6) | (pdy < 6))
        )

        allowed_f = allowed.float().view(1, 1, H, W)

        prior_cell = F.adaptive_avg_pool2d(
            allowed_f,
            (GRID_SIZE, GRID_SIZE)
        ).expand(BT, -1, -1, -1)

        allowed_blocks = F.adaptive_max_pool2d(
            allowed_f,
            (GRID_SIZE, GRID_SIZE)
        )

    # ------------------------------------------------------------
    # Stage-1 input features
    # ------------------------------------------------------------
    rng = GLOBAL_MAX - GLOBAL_MIN
    res_lum = res_c.amax(dim=1, keepdim=True)

    cells = res_lum.view(BT, 1, GRID_SIZE, BLOCK_SIZE, GRID_SIZE, BLOCK_SIZE)
    cells = cells.permute(0, 1, 2, 4, 3, 5).reshape(
        BT, 1, GRID_SIZE, GRID_SIZE, BLOCK_SIZE * BLOCK_SIZE
    )

    top2 = cells.topk(2, dim=-1).values

    cell_max = (top2[..., 0] - GLOBAL_MIN) / rng
    cell_second = (top2[..., 1] - GLOBAL_MIN) / rng

    chroma = (res_c.max(dim=1).values - res_c.mean(dim=1)).unsqueeze(1)
    chroma_cell = F.adaptive_max_pool2d(chroma, (GRID_SIZE, GRID_SIZE)) / rng

    stage1_input = torch.cat(
        [cell_max, cell_second, chroma_cell, prior_cell],
        dim=1
    )
    stage1_logits = model.stage1(stage1_input)

    # Blocks fully inside excluded zones can never win
    stage1_logits = stage1_logits + torch.log(allowed_blocks.view(1, -1) + 1e-6)

    # ------------------------------------------------------------
    # Training: build ground truth from extracted moiré noise
    # ------------------------------------------------------------
    if call_loss:
        K = TRAIN_STAGE2_CROPS

        moire_noise = moire_noise.view(BT, C, H, W).to(device)
        noise_fft_img = fft2(moire_noise)

        noise_mag = torch.log(torch.abs(noise_fft_img) + 1e-8)
        noise_mag_raw = spectral_residual(ksize, noise_mag)

        # Un-normalized residual for robust peak selection
        res_raw = noise_mag_raw.amax(dim=1)

        base_mask = make_base_mask(H, W, device)
        res_raw_masked = res_raw.masked_fill(~base_mask.unsqueeze(0), -1e9)

        # Adaptive robust threshold per image
        thr = torch.full((BT,), 1e9, device=device)

        with torch.no_grad():
            for b in range(BT):
                valid_vals = res_raw[b][base_mask]

                if valid_vals.numel() > 0:
                    med = valid_vals.median()
                    mad = (valid_vals - med).abs().median()
                    sigma_rob = 1.4826 * mad
                    peak_val = valid_vals.max()

                    thr[b] = torch.minimum(
                        med + 3.0 * sigma_rob,
                        0.5 * peak_val
                    )

        # ------------------------------------------------------------
        # NMS on ground-truth noise residual
        # ------------------------------------------------------------
        true_topk_indices = torch.zeros(BT, NMS_CANDIDATES, dtype=torch.long, device=device)
        peak_vals = torch.zeros(BT, NMS_CANDIDATES, device=device)

        temp_mag = res_raw_masked

        xx = torch.arange(W, device=device).view(1, 1, W).float()
        yy = torch.arange(H, device=device).view(1, H, 1).float()

        with torch.no_grad():
            for k in range(NMS_CANDIDATES):
                val, idx = temp_mag.view(BT, -1).max(dim=1)

                peak_vals[:, k] = val
                true_topk_indices[:, k] = idx

                x_idx = (idx % W).view(BT, 1, 1)
                y_idx = (idx // W).view(BT, 1, 1)

                dxn = torch.minimum(torch.abs(xx - x_idx), W - torch.abs(xx - x_idx))
                dyn = torch.minimum(torch.abs(yy - y_idx), H - torch.abs(yy - y_idx))

                suppress_mask = (dxn * dxn + dyn * dyn) < (8 ** 2)

                temp_mag = temp_mag.masked_fill(suppress_mask, -1e9)

        true_y = (true_topk_indices // W).float()
        true_x = (true_topk_indices % W).float()

        valid_peak = (peak_vals >= thr.unsqueeze(1)) & (peak_vals > -1e8)

        true_block_x = (true_x / BLOCK_SIZE).long().clamp(0, GRID_SIZE - 1)
        true_block_y = (true_y / BLOCK_SIZE).long().clamp(0, GRID_SIZE - 1)
        true_block_idx_1d = (true_block_y * GRID_SIZE + true_block_x).long()

        # ------------------------------------------------------------
        # Stage 1 target:
        # block is positive if any valid true peak falls inside it
        # ------------------------------------------------------------
        target_mask = torch.zeros(BT, GRID_SIZE * GRID_SIZE, device=device)

        with torch.no_grad():
            for k in range(NMS_CANDIDATES):
                idx_k = true_block_idx_1d[:, k:k + 1]
                valid_k = valid_peak[:, k:k + 1].float()
                target_mask.scatter_add_(1, idx_k, valid_k)

            target_mask = (target_mask > 0).float()

        # ------------------------------------------------------------
        # Stage 1 loss
        # ------------------------------------------------------------
        loss1_bce = stage1_detection_loss(stage1_logits, target_mask)

        stage1_probs = torch.sigmoid(stage1_logits)

        # Count regularization:
        # predicted number of active blocks should match target count.
        loss_count = F.l1_loss(stage1_probs.sum(dim=1), target_mask.sum(dim=1))

        loss1 = loss1_bce + COUNT_LOSS_WEIGHT * loss_count

        stage1_acc_val = stage1_threshold_iou(stage1_logits, target_mask, thresh=STAGE1_THRESHOLD)

        with torch.no_grad():
            pred_mask_stage1 = (stage1_probs > STAGE1_THRESHOLD).float()

            avg_pred_blocks = pred_mask_stage1.sum(dim=1).mean().item()
            avg_true_blocks = target_mask.sum(dim=1).mean().item()
            avg_valid_peaks = valid_peak.float().sum(dim=1).mean().item()

        # ------------------------------------------------------------
        # Select positive crops for Stage 2
        #
        # Important:
        # Stage 2 only trains on accepted/true moiré crops.
        # It does not train on texture negatives.
        # ------------------------------------------------------------
        all_crop_indices = torch.zeros(BT, K, dtype=torch.long, device=device)
        valid_crop = torch.zeros(BT, K, dtype=torch.bool, device=device)

        with torch.no_grad():
            for b in range(BT):
                valid_idx = true_block_idx_1d[b][valid_peak[b]]

                if valid_idx.numel() == 0:
                    continue

                # Preserve NMS strength order while removing duplicates
                unique_list = []
                seen = set()

                for v in valid_idx.tolist():
                    if v not in seen:
                        seen.add(v)
                        unique_list.append(v)

                unique_idx = torch.tensor(
                    unique_list,
                    device=device,
                    dtype=torch.long
                )

                n = unique_idx.numel()

                if n >= K:
                    selected = unique_idx[:K]
                else:
                    sample_idx = torch.randint(0, n, (K,), device=device)
                    selected = unique_idx[sample_idx]

                all_crop_indices[b] = selected
                valid_crop[b] = True

    else: # inference
        K = INFER_STAGE2_CROPS

        loss1 = torch.tensor(0.0, device=device)
        loss1_bce = torch.tensor(0.0, device=device)
        loss_count = torch.tensor(0.0, device=device)
        stage1_acc_val = 0.0

        avg_pred_blocks = 0.0
        avg_true_blocks = 0.0
        avg_valid_peaks = 0.0

        with torch.no_grad():
            stage1_probs = torch.sigmoid(stage1_logits)

            all_crop_indices, _, keep_bool, keep_infer = dynamic_stage1(
                stage1_probs, max_k=K
            )

            avg_pred_blocks = keep_bool.float().sum(dim=1).mean().item()

    # ------------------------------------------------------------
    # Convert selected block indices to crop centers
    # ------------------------------------------------------------
    crop_grid_y = (all_crop_indices // GRID_SIZE).float()
    crop_grid_x = (all_crop_indices % GRID_SIZE).float()

    crop_centers_x = crop_grid_x * BLOCK_SIZE + (BLOCK_SIZE / 2.0)
    crop_centers_y = crop_grid_y * BLOCK_SIZE + (BLOCK_SIZE / 2.0)

    # ------------------------------------------------------------
    # Crop patches for Stage 2
    # ------------------------------------------------------------
    half = PATCH_SIZE // 2

    norm_x = (2.0 * crop_centers_x / (W - 1)) - 1.0
    norm_y = (2.0 * crop_centers_y / (H - 1)) - 1.0

    offsets = torch.arange(-half, half, device=device).float()
    grid_y, grid_x = torch.meshgrid(offsets, offsets, indexing="ij")

    scale = 2.0 / (W - 1)

    sample_x = norm_x.view(BT, K, 1, 1) + grid_x.view(1, 1, PATCH_SIZE, PATCH_SIZE) * scale
    sample_y = norm_y.view(BT, K, 1, 1) + grid_y.view(1, 1, PATCH_SIZE, PATCH_SIZE) * scale

    grid = torch.stack([sample_x, sample_y], dim=-1).view(BT * K,PATCH_SIZE, PATCH_SIZE, 2)

    fft_mag_exp = moire_fft_mag.mean(dim=1, keepdim=True)
    fft_mag_exp = fft_mag_exp.expand(-1, K, -1, -1).reshape(BT * K, 1, H, W)

    patches = F.grid_sample(
        fft_mag_exp, grid, mode="bilinear", padding_mode="border", align_corners=True
    )

    del fft_mag_exp, moire_fft_mag

    # ------------------------------------------------------------
    # Stage 2 forward
    #
    # Stage 2 predicts heatmap only.
    # Depth head is ignored, but we keep it in the graph for DDP.
    # ------------------------------------------------------------
    heatmap_logits_list = []
    chunk_size = 64

    for i in range(0, patches.shape[0], chunk_size):
        h = cp.checkpoint(model.stage2, patches[i:i + chunk_size], use_reentrant=False)
        heatmap_logits_list.append(h)

    heatmap_logits = torch.cat(heatmap_logits_list, dim=0)

    # ------------------------------------------------------------
    # Inference notch application
    # ------------------------------------------------------------
    def apply_notches(fft_img, heat_logits, c_x, c_y, keep_mask, h_size, w_size, h_h, c_size, dev):
        b_t = fft_img.shape[0]
        k_size = c_x.shape[1]

        if not keep_mask.any():
            img_updated = ifft2(fft_img)
            if torch.is_complex(img_updated):
                img_updated = img_updated.real
            return img_updated

        p_size = heat_logits.shape[-1]

        NOTCH_SIGMA = torch.full((b_t, k_size), 6.0, device=dev)

        stage2_probs = torch.sigmoid(heat_logits).view(b_t, k_size, p_size, p_size)

        _, am = stage2_probs.view(b_t, k_size, -1).max(dim=-1)

        local_x = (am % p_size).float()
        local_y = (am // p_size).float()

        refined_x = (c_x - h_h) + local_x - (w_size / 2.0)
        refined_y = (c_y - h_h) + local_y - (h_size / 2.0)

        # Stage-1 accepted crops become notch depth=1
        depth = keep_mask.float()

        # Hard safety veto
        raw_x = (refined_x + w_size / 2.0) % w_size
        raw_y = (refined_y + h_size / 2.0) % h_size

        vdx = torch.minimum(raw_x, w_size - raw_x)
        vdy = torch.minimum(raw_y, h_size - raw_y)

        vgx = torch.minimum(raw_x % 128, 128 - (raw_x % 128))
        vgy = torch.minimum(raw_y % 128, 128 - (raw_y % 128))

        allowed_notch = (
            ((vdx * vdx + vdy * vdy) > 48 ** 2) &
            ~((vgx <= 3) | (vgy <= 3)) &
            ~((vdx < 8) | (vdy < 8))
        )

        depth = depth * allowed_notch.float()

        # Wide smoothstep DC protection:
        # fully protected up to r=48, smoothly released by r=128.
        y_coords = torch.arange(h_size, device=dev).view(h_size, 1).float()
        x_coords = torch.arange(w_size, device=dev).view(1, w_size).float()

        dx = torch.minimum(x_coords, w_size - x_coords)
        dy = torch.minimum(y_coords, h_size - y_coords)

        r = torch.sqrt(dx * dx + dy * dy)

        p = torch.clamp((128.0 - r) / (128.0 - 48.0), 0.0, 1.0)
        dc_protect = p * p * (3.0 - 2.0 * p)
        dc_protect = dc_protect.view(1, 1, h_size, w_size)

        fft_img_updated_chunks = []
        chunk = 4

        for i in range(0, b_t, chunk):
            r_mask = render_notch_filter(
                refined_x[i:i + chunk],
                refined_y[i:i + chunk],
                depth[i:i + chunk],
                (h_size, w_size),
                dev,
                sigma=NOTCH_SIGMA[i:i + chunk]
            )

            att_mask = r_mask * (1 - dc_protect) + dc_protect

            mask_chunk = att_mask.expand(-1, c_size, -1, -1)
            fft_chunk = fft_img[i:i + chunk]

            fft_img_updated_chunks.append(fft_chunk * mask_chunk)

        fft_img_updated = torch.cat(fft_img_updated_chunks, dim=0)

        img_updated = ifft2(fft_img_updated)

        if torch.is_complex(img_updated):
            img_updated = img_updated.real

        return img_updated

    # training losses
    if call_loss:
        # ------------------------------------------------------------
        # Stage 2 heatmap target:
        # For each accepted crop, render all valid true peaks inside it.
        # ------------------------------------------------------------
        target_gaussian = torch.zeros(BT, K, 1, PATCH_SIZE, PATCH_SIZE, device=device)

        with torch.no_grad():
            for j in range(NMS_CANDIDATES):
                if not valid_peak[:, j].any():
                    continue

                tx = (
                    true_x[:, j:j + 1] - (crop_centers_x - half)
                ).clamp(0, PATCH_SIZE - 1)

                ty = (
                    true_y[:, j:j + 1] - (crop_centers_y - half)
                ).clamp(0, PATCH_SIZE - 1)

                inside = (
                    (true_x[:, j:j + 1] >= crop_centers_x - half) &
                    (true_x[:, j:j + 1] < crop_centers_x + half) &
                    (true_y[:, j:j + 1] >= crop_centers_y - half) &
                    (true_y[:, j:j + 1] < crop_centers_y + half) &
                    valid_peak[:, j:j + 1] &
                    valid_crop
                )

                g = get_stage2_targets(tx, ty, PATCH_SIZE, LOCALIZATION_SIGMA, device)

                g = g.view(BT, K, 1, PATCH_SIZE, PATCH_SIZE)

                g = torch.where(inside.view(BT, K, 1, 1, 1), g, torch.zeros_like(g))

                target_gaussian = torch.maximum(target_gaussian, g)

        heatmap_all = heatmap_logits.view(BT, K, 1, PATCH_SIZE, PATCH_SIZE)

        # ------------------------------------------------------------
        # Weighted heatmap loss
        # Invalid crops receive zero weight.
        # ------------------------------------------------------------
        pred_flat = torch.sigmoid(heatmap_all).view(-1, PATCH_SIZE, PATCH_SIZE)
        target_flat = target_gaussian.view(-1, PATCH_SIZE, PATCH_SIZE)

        intersection = (pred_flat * target_flat).sum(dim=(-2, -1))
        union = pred_flat.sum(dim=(-2, -1)) + target_flat.sum(dim=(-2, -1))  # shape: (N,)

        dice_score = (2.0 * intersection + 1e-6) / (union + 1e-6)
        per_crop_loss = 1.0 - dice_score  # shape: (N,)

        weights = valid_crop.view(-1).float()  # shape: (N,)

        loss2 = (per_crop_loss * weights).sum() / weights.sum().clamp(min=1.0)

        # ------------------------------------------------------------
        # Pixel error metric against nearest valid true peak
        # ------------------------------------------------------------
        with torch.no_grad():
            if weights.sum() > 0:
                stage2_probs_dbg = torch.sigmoid(heatmap_all)

                _, am_dbg = stage2_probs_dbg.view(BT, K, -1).max(dim=-1)

                pred_x = (am_dbg % PATCH_SIZE).float()
                pred_y = (am_dbg // PATCH_SIZE).float()

                all_tx = true_x.unsqueeze(1) - (crop_centers_x.unsqueeze(2) - half)
                all_ty = true_y.unsqueeze(1) - (crop_centers_y.unsqueeze(2) - half)

                d2 = (
                    (all_tx - pred_x.unsqueeze(2)) ** 2 +
                    (all_ty - pred_y.unsqueeze(2)) ** 2
                )

                valid_t = valid_peak.unsqueeze(1).expand(-1, K, -1)
                d2 = d2.masked_fill(~valid_t, 1e9)

                min_d2 = d2.min(dim=2).values

                mean_px_error = torch.sqrt(
                    min_d2.view(-1)[weights.bool()]
                ).mean().item()
            else:
                mean_px_error = 0.0

        total_loss = loss1 + loss2
        other_loss = (loss_count.item(), loss1_bce.item(), loss2.item())

        # other_mean:
        #   [0] = Stage-2 pixel error
        #   [1] = average Stage-1 predicted blocks
        #
        # other_depth:
        #   [0] = avg predicted Stage-1 blocks
        #   [1] = avg true Stage-1 blocks
        #   [2] = avg valid ground-truth peaks
        other_mean = (mean_px_error, avg_pred_blocks)

        other_depth = (avg_pred_blocks, avg_true_blocks, avg_valid_peaks)

        return MirageReturn(
            clean_img=None,
            loss=total_loss,
            other_loss=other_loss,
            stage1_acc_val=stage1_acc_val,
            other_mean=other_mean,
            other_depth=other_depth
        )

    # inference
    cleaned_img = apply_notches(
        moire_fft_img, heatmap_logits, crop_centers_x, crop_centers_y, keep_infer, H, W, half, C, device
    )

    return MirageReturn(clean_img=cleaned_img)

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
