import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import tarfile
import urllib.request
from soap import SOAP
import matplotlib.pyplot as plt
import torch.nn.functional as F
import torch.distributed as dist
from dataclasses import dataclass
from dataset_synth import MirageDataset
from model import SpectralAttenuationNet
from fourier import extract_apply_moire
from safetensors.torch import save_file, load_file
from fourier import fft2, ifft2, to_log_polar, reconstruct_cartesian_mask

@dataclass
class MirageReturn:
    clean_img: torch.Tensor
    mask_mean: int
    mask_std: int
    loss: torch.Tensor = None

def mirage_loss_function(
        restored_fft, clean_fft, moire_fft, raw_lp_mask, moire_lp, clean_img_lp, B, T,
        clean_batch, img_updated, model, alpha_temporal = 0.01, is_video=False
):

    pixel_loss = F.l1_loss(clean_batch, img_updated)

    restored_mag = torch.log(torch.abs(restored_fft) + 1e-8)
    clean_mag = torch.log(torch.abs(clean_fft) + 1e-8)
    moire_mag = torch.log(torch.abs(moire_fft) + 1e-8)

    # excess calculation
    excess_mask = torch.sigmoid((moire_mag - clean_mag) * 10.0) 
    restored_excess = F.relu(restored_mag - clean_mag)
    loss_moire_leftover = (restored_excess * excess_mask).mean()
    
    # suppress calculation
    restored_deficit = F.relu(clean_mag - restored_mag)
    loss_signal_loss = (restored_deficit * (1.0 - excess_mask)).mean()
    
    mag_loss = loss_moire_leftover + loss_signal_loss

    with torch.no_grad():
        log_excess = (moire_lp - clean_img_lp).clamp(min=0.0)
        log_excess = log_excess / (log_excess.amax(dim=(-2, -1), keepdim=True) + 1e-8)

        penalty_mask = (1 - log_excess).clamp(0.0, 1.0).mean(dim=1, keepdim=True)
    
    log_mag = raw_lp_mask[:, 0:1]
    r_mag = torch.exp(torch.clamp(log_mag, max=2.0))
    sparse_loss = (torch.abs(1.0 - r_mag) * penalty_mask).mean()

    log_vars = torch.clamp(model.module.log_vars, min=-10, max=10)
    p1 = torch.exp(-log_vars[0])
    p2 = torch.exp(-log_vars[1])
    p3 = torch.exp(-log_vars[2])

    loss = (
        p1 * 0.5 * pixel_loss + log_vars[0] + 
        p2 * 0.5 * mag_loss + log_vars[1] + 
        p3 * 0.5 * sparse_loss + log_vars[2]
    )

    loss_temp = 0.0
    if is_video:
        dim = moire_lp.size(-1)
        H_mask = raw_lp_mask.view(B, T, 3, dim, dim)
        current_mask = H_mask[:, 1:] # frames: [1, 2]
        prev_mask = H_mask[:, :-1] # frames: [0, 1]
        loss_temp = F.l1_loss(current_mask, prev_mask) * alpha_temporal

    return loss + loss_temp

_cache = {}

# protect the dc and low frequencies are moire live in the mid-to-high frequencies
def get_dc_mask(H, W, device):
    if "dc_mask" not in _cache:
        ys = torch.linspace(-1, 1, H, device=device)
        xs = torch.linspace(-1, 1, W, device=device)
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')
        pixel_space_r = torch.sqrt((xx * W/2) ** 2 + (yy * H/2) ** 2).unsqueeze(0).unsqueeze(0)
        _cache["dc_mask"] = pixel_space_r
    else:
        pixel_space_r = _cache["dc_mask"]
    return pixel_space_r

def forward_pass(moire_batch, clean_batch, model, device, call_loss=True, is_video=False):
    """
    Fourier -> normalization -> log polar -> model -> cartesian -> protect low freq -> loss_fn
    """
    if moire_batch.ndim == 4:
        moire_batch = moire_batch.unsqueeze(0)
    if clean_batch.ndim == 4:
        clean_batch = clean_batch.unsqueeze(0)

    B, T, C, H, W = moire_batch.shape
    BT = B * T

    moire_batch = moire_batch.view(BT, C, H, W).to(device)
    clean_batch = clean_batch.view(BT, C, H, W).to(device)

    moire_fft_img = fft2(moire_batch)

    # normalize using the log norm because of using log polar (min-max)
    mag_from_moire = torch.log(torch.abs(moire_fft_img) + 1e-8)
    min_mag = mag_from_moire.view(BT, C, -1).min(dim = 2).values.view(BT, C, 1, 1).detach()
    max_mag = mag_from_moire.view(BT, C, -1).max(dim = 2).values.view(BT, C, 1, 1).detach()

    moire_fft_mag = (mag_from_moire - min_mag) / (max_mag - min_mag + 1e-8)
    moire_lp = to_log_polar(moire_fft_mag)

    attent_mask_model_out = model(moire_lp)
    returned_mask = reconstruct_cartesian_mask(attent_mask_model_out, image_shape=(H, W))

    # protect the dc mask
    pixel_space_r = get_dc_mask(H, W, device)
    dc_protect = torch.exp(- (pixel_space_r / 32.0)**2)

    complex_mask = returned_mask * (1 - dc_protect) + dc_protect

    # inject hermiterian symmetry for ifft
    complex_mask_sym = torch.conj(torch.flip(complex_mask, dims=[-2, -1]))
    attentuation_mask = 0.5 * (complex_mask + complex_mask_sym)

    attentuation_mask = attentuation_mask.expand(-1, C, -1, -1)
    fft_img_updated = moire_fft_img * attentuation_mask
    fft_clean_img = fft2(clean_batch)
    img_updated = ifft2(fft_img_updated)

    if torch.is_complex(img_updated):
        img_updated = img_updated.real

    loss = None
    if call_loss:
        with torch.no_grad():
            clean_img_mag = torch.log(torch.abs(fft_clean_img) + 1e-8)

            # reuse normalization to be on the same scale
            clean_img_mag = (clean_img_mag - min_mag) / (max_mag - min_mag + 1e-8)
            clean_img_lp = to_log_polar(clean_img_mag)

        loss = mirage_loss_function(
            fft_img_updated, fft_clean_img, moire_fft_img, attent_mask_model_out, moire_lp, 
            clean_img_lp, B, T, clean_batch, img_updated, model, is_video=is_video
        )


    mean = attentuation_mask.detach().mean().item()
    std = attentuation_mask.detach().abs().std().item()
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
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))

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
    decay, no_decay, log_var = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "bias" in name or "norm" in name or "out_conv" in name:
            if "log_var" in name:
                log_var.append(p)
            else:
                no_decay.append(p)
        else:
            decay.append(p)
        
    groups = [
        {"params": decay, "weight_decay": weight_decay, "lr": lr},
        {"params": log_var, "weight_decay": weight_decay, "lr": lr * 0.1},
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
    optimizer = SOAP(split_decay(model, weight_decay=1e-3, lr=5e-4))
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
