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
GRID_SIZE = 8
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

def ssim(img1, img2, kernel_size=11, sigma=1.5, channels=3, device="cpu", size_average=True):
    p = kernel_size // 2
    kernel = gaussian_kernel(kernel_size, sigma, channels, device)
    mu1 = F.conv2d(img1, kernel, padding=p, groups=channels)
    mu2 = F.conv2d(img2, kernel, padding=p, groups=channels)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, kernel, padding=p, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, kernel, padding=p, groups=channels) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, kernel, padding=p, groups=channels) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean() if size_average else ssim_map.mean((1, 2, 3))

@dataclass
class MirageReturn:
    clean_img: torch.Tensor
    mask_mean: float
    mask_std: float
    loss: torch.Tensor = None
    other_loss: tuple = None
    stage1_acc_val: float = None
    other_mean: tuple = None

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
def forward_pass(moire_batch, moire_noise, clean_batch, model, device, call_loss=True, epoch=0, is_video=False):
    GLOBAL_MIN = -10.5
    GLOBAL_MAX = 40.0

    # define constants for loss and filtering
    LOCALIZATION_SIGMA = 4.0
    NOTCH_SIGMA = 2.0
    SSIM_SIGMA = 1.5
    K = 16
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

    mag_from_moire = torch.log(torch.abs(moire_fft_img) + 1e-8)
    spectral_residual_mag = spectral_residual(ksize, mag_from_moire).clamp(GLOBAL_MIN, GLOBAL_MAX)
    del mag_from_moire

    moire_fft_mag = (spectral_residual_mag - GLOBAL_MIN) / (GLOBAL_MAX - GLOBAL_MIN)
    del spectral_residual_mag

    # stage 1 with cartesian downsample
    def to_cartesian_downsample_and_model(moire_fft_mag):
        # 16x16 gives a 2x2 pixel area per 128x128 block.
        # Max pool preserves the bright spikes without averaging them away like avg_pool.
        stage1_input = F.adaptive_max_pool2d(moire_fft_mag, (16, 16))
        stage1_logits = model.stage1(stage1_input)
        return stage1_logits

    stage1_logits = cp.checkpoint(to_cartesian_downsample_and_model, moire_fft_mag, use_reentrant=False)

    # get the top K predicted moire locations from stage 1
    if call_loss:
        moire_noise = moire_noise.view(BT, C, H, W).to(device)
        noise_fft_img = fft2(moire_noise)
        noise_mag = torch.log(torch.abs(noise_fft_img) + 1e-8)
        noise_mag = spectral_residual(ksize, noise_mag).clamp(GLOBAL_MIN, GLOBAL_MAX)
        noise_fft_mag = (noise_mag - GLOBAL_MIN) / (GLOBAL_MAX - GLOBAL_MIN)
        del noise_mag

        flat_noise_mag = noise_fft_mag.mean(dim=1).view(BT, -1)
        _, true_topk_indices = torch.topk(flat_noise_mag, K, dim=1)
    
        true_y = (true_topk_indices // W).float()
        true_x = (true_topk_indices % W).float()

        # Compute 1D block indices for the loss/metric
        true_block_x = (true_x / BLOCK_SIZE).long().clamp(0, GRID_SIZE - 1)
        true_block_y = (true_y / BLOCK_SIZE).long().clamp(0, GRID_SIZE - 1)
        true_block_idx_1d = (true_block_y * GRID_SIZE + true_block_x).long() # Shape: (BT, K)

        loss1 = stage1_loss(stage1_logits, true_block_idx_1d)
        stage1_acc_val = stage1_iou_accuracy(stage1_logits, true_block_idx_1d)
    else:
        loss1 = torch.tensor(0.0, device=device)
        stage1_acc_val = 0.0

    # patch cropping (Teacher Forcing vs Inference)
    if call_loss:
        # TEACHER FORCING
        K_pos = K // 2  # 8 true spikes
        K_neg = K - K_pos # 8 hard negatives
        
        # Use the first K_pos true 1D indices
        true_block_idx_pos = true_block_idx_1d[:, :K_pos]
        
        # sample hard negatives that don't contain moire in them
                # sample hard negatives that don't contain moire in them
        with torch.no_grad():
            probs = torch.sigmoid(stage1_logits)
            # mask out the true spikes
            probs.scatter_(1, true_block_idx_1d, 0.0)
            
            # Mask out immediate spatial neighbors of true spikes
            # convert 1D true indices to 2D (x, y)
            true_y_2d = true_block_idx_1d // GRID_SIZE
            true_x_2d = true_block_idx_1d % GRID_SIZE
            
            # create a 3x3 grid of neighbors around each true spike
            dy, dx = torch.meshgrid(torch.tensor([-1,0,1], device=device), torch.tensor([-1,0,1], device=device), indexing='ij')
            neighbor_y = (true_y_2d.unsqueeze(-1) + dy.flatten()).clamp(0, GRID_SIZE - 1)
            neighbor_x = (true_x_2d.unsqueeze(-1) + dx.flatten()).clamp(0, GRID_SIZE - 1)
            neighbor_idx_1d = (neighbor_y * GRID_SIZE + neighbor_x).flatten(start_dim=1) # (BT, K*9)
            
            probs.scatter_(1, neighbor_idx_1d, 0.0)
            
            # now we sample the hard negatives
            _, candidate_indices = torch.topk(probs, K_neg * 4, dim=1)
            rand_perm = torch.randperm(K_neg * 4, device=device)[:K_neg]
            hard_neg_indices = candidate_indices[:, rand_perm]
            
            # combine the positive and negative 1D indices
            all_crop_indices = torch.cat([true_block_idx_pos, hard_neg_indices], dim=1) # Shape: (BT, K)
            
            # convert 1D indices back to 2D grid coordinates for cropping
            crop_grid_y = (all_crop_indices // GRID_SIZE).float()
            crop_grid_x = (all_crop_indices % GRID_SIZE).float()
            crop_centers_x = crop_grid_x * BLOCK_SIZE + (BLOCK_SIZE / 2.0)
            crop_centers_y = crop_grid_y * BLOCK_SIZE + (BLOCK_SIZE / 2.0)
    else:
        # INFERENCE: Use Stage 1 predictions to guess where the spikes are
        with torch.no_grad():
            _, pred_topk_indices = torch.topk(stage1_logits, K, dim=1)
            
            crop_grid_y = (pred_topk_indices // GRID_SIZE).float()
            crop_grid_x = (pred_topk_indices % GRID_SIZE).float()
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

    del moire_fft_mag
    
    patches = F.grid_sample(fft_mag_exp, grid, mode='bilinear', padding_mode='border', align_corners=True)

    # stage 2 forward & loss
    stage2_logits, depth_logit = cp.checkpoint(model.stage2, patches, use_reentrant=False)
    depth = torch.sigmoid(depth_logit).view(BT, K)

    if call_loss:
        # compute the local coordinates of the true spikes within the patches
        local_true_x = true_x[:, :K_pos] - (crop_centers_x[:, :K_pos] - half)
        local_true_y = true_y[:, :K_pos] - (crop_centers_y[:, :K_pos] - half)
        local_true_x = local_true_x.clamp(0, PATCH_SIZE - 1)
        local_true_y = local_true_y.clamp(0, PATCH_SIZE - 1)
        
        # generate Gaussians for true spikes. Shape: (BT * K_pos, 1, P, P)
        target_gaussian_pos = get_stage2_targets(local_true_x, local_true_y, PATCH_SIZE, LOCALIZATION_SIGMA, device)
        
        # generate all-zeros for hard negatives. Shape: (BT * K_neg, 1, P, P)
        target_gaussian_neg = torch.zeros(BT * K_neg, 1, PATCH_SIZE, PATCH_SIZE, device=device)
        
        # combine them on dim=0. Final shape: (BT * K, 1, P, P)
        target_gaussian = torch.cat([target_gaussian_pos, target_gaussian_neg], dim=0)
        
        loss2 = stage2_loss(stage2_logits, target_gaussian)
    else:
        loss2 = torch.tensor(0.0, device=device)

    # stage 2 inference to get the refined (x, y) locations of the moire spikes
    stage2_probs = torch.sigmoid(stage2_logits).view(BT, K, PATCH_SIZE, PATCH_SIZE)
    
    coord_x = torch.arange(0, PATCH_SIZE, device=device).float().view(1, 1, 1, PATCH_SIZE)
    coord_y = torch.arange(0, PATCH_SIZE, device=device).float().view(1, 1, PATCH_SIZE, 1)
    
    sum_probs = stage2_probs.sum(dim=(-2, -1)).unsqueeze(-1).unsqueeze(-1) + 1e-8
    
    local_x = (stage2_probs * coord_x).sum(dim=(-2, -1)) / sum_probs.squeeze(-1).squeeze(-1)
    local_y = (stage2_probs * coord_y).sum(dim=(-2, -1)) / sum_probs.squeeze(-1).squeeze(-1)
    
    # refine the global coordinates of the moire spikes using the local offsets predicted by stage 2
    refined_x = (crop_centers_x - half) + local_x
    refined_y = (crop_centers_y - half) + local_y

    # Shift to be centered around 0 for render_notch_filter
    refined_x = refined_x - (W / 2.0)
    refined_y = refined_y - (H / 2.0)

    if call_loss and epoch < 3:
        # force depth=1.0 during warmup so Stage 2 learns to 
        # localize without loss3 interfering and suppressing it.
        depth = torch.ones_like(depth)

    # uncomment at inference time
    #if not call_loss:
    #    depth = torch.where(depth > 0.5, depth, torch.zeros_like(depth))
    returned_mask = render_notch_filter(refined_x, refined_y, depth, (H, W), device, sigma=NOTCH_SIGMA)

    pixel_space_r = get_dc_mask(H, W, device)
    dc_protect = torch.exp(- (pixel_space_r / 32.0)**2)
    attentuation_mask = returned_mask * (1 - dc_protect) + dc_protect
    del returned_mask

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

    total_loss = None
    std = attentuation_mask.detach().abs().std().item()
    other_loss = (None, None, None)

    sample_x = (refined_x + (W / 2.0)).long().clamp(0, W - 1)
    sample_y = (refined_y + (H / 2.0)).long().clamp(0, H - 1)
    
    # gather values at the predicted (x, y) locations from the attentuation_mask
    b_idx = torch.arange(BT, device=device).unsqueeze(1).expand(-1, K)
    # get the depth values at the predicted locations
    target_depths = attentuation_mask.detach()[b_idx, 0, sample_y, sample_x]
    
    # split into Pos and Neg for logging
    mean_at_target_pos = target_depths[:, :K_pos].mean().item()
    mean_at_target_neg = target_depths[:, K_pos:].mean().item()

    # the mean depth at the target locations. 1.0 = doing nothing, 0.0 = full notch.
    mean_at_target = (mean_at_target_pos + mean_at_target_neg) / 2.0
    del attentuation_mask, fft_img_updated, moire_fft_img

    if call_loss:
        if torch.is_complex(img_updated):
            img_updated = img_updated.real

        # to avoid suppression, we only allow loss3 after the third epoch 3
        if epoch < 3:
            loss3_weight = 0.0
        else:
            loss3_weight = min(1.0, (epoch - 2) * 0.5) # Ramp 0.5 -> 1.0
            
        if loss3_weight > 0.0:
            img_updated_clamped = torch.clamp(img_updated, 0.0, 1.0)
            
            ssim_args = {"kernel_size": ksize, "sigma": SSIM_SIGMA, "channels": C, "device": device}
            def run_ssim(img1, img2):
                return ssim(img1, img2, **ssim_args)
    
            ssim_noisy = cp.checkpoint(run_ssim, moire_batch, clean_batch, use_reentrant=False)
            ssim_cleaned = cp.checkpoint(run_ssim, img_updated_clamped, clean_batch, use_reentrant=False)
    
            loss3 = ssim_noisy - ssim_cleaned
        else:
            loss3 = torch.tensor(0.0, device=device)

        total_loss = loss1 + loss2 + (loss3 * loss3_weight)
        other_loss = (loss3.item(), loss1.item(), loss2.item())

    return MirageReturn(
        clean_img=img_updated, loss=total_loss, mask_mean=mean_at_target, mask_std=std,
        other_loss=other_loss, stage1_acc_val=stage1_acc_val, other_mean=(mean_at_target_pos, mean_at_target_neg)
    )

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

    model = MirageNet(grid_size=GRID_SIZE)

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    dtype = torch.float32
    model.to(device).to(dtype)

    ckpt_path = os.path.join("..", "model", "mirage.safetensors")
    if os.path.exists(ckpt_path):
        ckpt = load_file(ckpt_path)
        model.load_state_dict(ckpt)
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
    ema_std = ema_mean = ema_loss = 0.95
    accum_grad = 1

    if local_rank == 0:
        print("started training")
        print(f"model size: {model.module.count_parameters()}")

    start_epoch = 5
    for epoch in range(start_epoch, num_epochs + 1 + start_epoch):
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
                noisy_img, moire_noise = extract_apply_moire(clean_img, noisy_img, device)

            output = forward_pass(noisy_img.to(dtype), moire_noise, clean_img.to(dtype), model.module, device, call_loss=True, epoch=epoch, is_video=is_video)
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
                smoothed_mean = output.mask_mean
                smoothed_std = output.mask_std
            else:
                smoothed_loss = smoothed_loss * ema_loss + (1 - ema_loss) * loss.detach().item() * accum_grad
                smoothed_mean = smoothed_mean * ema_mean + (1 - ema_mean) * output.mask_mean
                smoothed_std = smoothed_std * ema_std + (1 - ema_std) * output.mask_std

        if local_rank == 0:
            stage1_val = output.stage1_acc_val
            print(
                f"Epoch {epoch} Complete | Smoothed Loss: {smoothed_loss:.5f} | Smoothed Mean: {smoothed_mean:.5f}"
                f"| Smoothed STD: {smoothed_std:.5f} | Stage1 Acc: {stage1_val:.5f} | Pos/Neg Mean: {output.other_mean[0]:.5f}/{output.other_mean[1]:.5f}",
                flush=True
            )
            loss3_val, loss1_val, loss2_val = output.other_loss
            with torch.no_grad():
                print(f"raw: loss1={loss1_val:.5f} loss2={loss2_val:.5f} loss3={loss3_val:.5f}", flush=True)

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
