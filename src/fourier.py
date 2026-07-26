import torch
import triton
import numpy as np
import triton.language as tl
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from farneback_flow import get_farneback
from anisotropic_interpolation import anisotropic_ewa_triton


def fft2(img):
    # we use fft-shift because the algorithims and code depend on images being in freq domain
    if isinstance(img, np.ndarray):
        img = torch.from_numpy(img)
    
    #batch check
    if img.ndim == 3:
        img = img.unsqueeze(0)
    
    f = torch.fft.fft2(img, dim = (-2, -1))
    f = torch.fft.fftshift(f, dim = (-2, -1))

    return f

def ifft2(img):
    f = torch.fft.ifftshift(img, dim = (-2, -1))
    f = torch.fft.ifft2(f, dim = (-2, -1))
    return f.real


_local_fourier_cache = {}
def get_log_polar_grid(H, W, f_min, f_max, n_r, n_theta, device):
    """
        Create Polar Coords -> Convert Them to Cartesian -> Normalize Them -> Grid Sample
    """
    cache_key = (H, W, f_min, f_max, n_r, n_theta, str(device))
    if cache_key not in _local_fourier_cache:
        min_dim = min(H, W) # should be a square image anyway

        # get the log polar coords
        log_r = torch.linspace(np.log(f_min), np.log(f_max), n_r, device=device)
        # to avoid 0, 2pi representing the same angle (reduantant)
        theta = torch.linspace(0, 2 * torch.pi * (1 - (1 / n_theta)), n_theta, device=device)

        # return them back to cartesian and normalize to [-1, 1]
        R, T = torch.meshgrid(log_r, theta, indexing = 'ij')
        r_polar = torch.exp(R) * min_dim
        x = r_polar * torch.cos(T) + (W / 2.0)
        y = r_polar * torch.sin(T) + (H / 2.0)

        x_norm = (2.0 * x / (W - 1)) - 1.0
        y_norm = (2.0 * y / (H - 1)) - 1.0

        # sampling of the grid
        grid = torch.stack([x_norm, y_norm], dim = -1)
        _local_fourier_cache[cache_key] = grid
    else:
        grid = _local_fourier_cache[cache_key]
    return grid

def to_log_polar(fft_mag, n_r=64, n_theta=64, f_min=1/3840, f_max = 0.707, sigma=0.4, max_radius=20):
    B, _, H, W = fft_mag.shape
    device = fft_mag.device

    grid = get_log_polar_grid(H, W, f_min, f_max, n_r, n_theta, device)

    # use grid_sample to index logpolar[r, theta] = fft_mag[x_float, y_float]
    grid = grid.unsqueeze(0).expand(B, -1, -1, -1)
    return anisotropic_ewa_triton(fft_mag, grid.to(fft_mag.dtype), sigma=sigma, max_radius=max_radius)

class IRRSmoother:
    def __init__(self, alpha=0.8, motion_threshold=0.15, device = "cpu"):
        self.alpha = alpha
        self.motion_threshold = motion_threshold
        self.device = device
        self.predicted_mask = None
        self.previous_image = None
    def __call__(self, current_image, current_mask):

        if self.predicted_mask is None and self.previous_image is None:
            self.predicted_mask = current_mask.clone()
            self.previous_image = current_image.clone()
        
        # Absolute mean squarred difference
        with torch.no_grad():
            frame_changes = torch.mean(torch.abs(current_image - self.previous_image))
        
        # bypass smoothing when the camera motion is too strong
        if frame_changes > self.motion_threshold:
            smoothed_mask = current_mask
        else:
            # to avoid ghosting artifact (previous frame appearing in the current frame)
            # when rapid camera movement happens [implementing IIR filter]
            smoothed_mask = self.alpha * self.predicted_mask + (1 - self.alpha) * current_mask

        self.predicted_mask = smoothed_mask.clone()
        self.previous_image = current_image.clone()

        return smoothed_mask

def extract_apply_moire(gt, moire, device, flow_scale=0.5):
    with torch.no_grad():
        B, T, C, H, W = gt.shape
        moire = moire.view(B * T, C, H, W)
        gt = gt.view(B * T, C, H, W)

        Hs, Ws = int(H * flow_scale), int(W * flow_scale)
        gt_small = F.interpolate(gt, size=(Hs, Ws), mode='bilinear', align_corners=False)
        moire_small = F.interpolate(moire, size=(Hs, Ws), mode='bilinear', align_corners=False)

        gt_gray = 0.299 * gt_small[:, 0] + 0.587 * gt_small[:, 1] + 0.114 * gt_small[:, 2]
        moire_gray = 0.299 * moire_small[:, 0] + 0.587 * moire_small[:, 1] + 0.114 * moire_small[:, 2]

        fb = get_farneback(device, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2)
        flow_small = fb(gt_gray, moire_gray)
        del gt_gray, moire_gray

        # upsample flow to full res, rescale displacement magnitudes to match
        flow = F.interpolate(flow_small, size=(H, W), mode='bilinear', align_corners=False)
        flow[:, 0] *= (W / Ws)
        flow[:, 1] *= (H / Hs)

        gy, gx = fb._get_mesh(H, W)
        grid_x = ((gx + flow[:, 0]) / max(W - 1, 1)) * 2.0 - 1.0
        grid_y = ((gy + flow[:, 1]) / max(H - 1, 1)) * 2.0 - 1.0

        grid = torch.stack([grid_x, grid_y], dim=-1)
        moire_warped = F.grid_sample(moire, grid, mode="bilinear", padding_mode='border', align_corners=True)

        noise = moire_warped - gt
        noise = noise - noise.mean()

        return torch.clip(gt + noise, 0, 1).view(B, T, C, H, W)

# model predicts a notch filter to remove the moire
@triton.jit
def _render_notch_kernel(
    params_ptr, out_ptr,
    H, W, K,
    min_dim, min_radius, sigma_min, sigma_max,
    stride_pb, stride_pk, stride_p5,
    stride_ob, stride_oh, stride_ow,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_w = tl.program_id(2)

    h_idx = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    w_idx = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)

    u = w_idx.to(tl.float32) - (W * 0.5)
    v = h_idx.to(tl.float32) - (H * 0.5)
    uu = u[None, :]
    vv = v[:, None]

    out_off = pid_b * stride_ob + h_idx[:, None] * stride_oh + w_idx[None, :] * stride_ow
    valid = (h_idx[:, None] < H) & (w_idx[None, :] < W)
    base_p = params_ptr + pid_b * stride_pb

    mask = tl.full((BLOCK_H, BLOCK_W), 1.0, dtype=tl.float32)

    for k in range(K):
        p_ptr = base_p + k * stride_pk
        log_r  = tl.load(p_ptr + 0 * stride_p5)
        theta  = tl.load(p_ptr + 1 * stride_p5)
        log_sr = tl.load(p_ptr + 2 * stride_p5)
        log_st = tl.load(p_ptr + 3 * stride_p5)
        depth  = tl.load(p_ptr + 4 * stride_p5)

        r     = tl.maximum(tl.exp(log_r) * min_dim, min_radius)
        cos_t = tl.cos(theta)
        sin_t = tl.sin(theta)
        sr    = tl.minimum(tl.maximum(tl.exp(log_sr), sigma_min), sigma_max)
        st    = tl.minimum(tl.maximum(tl.exp(log_st), sigma_min), sigma_max)
        sig   = 1.0 / (1.0 + tl.exp(-depth))
        d     = tl.minimum(tl.maximum(0.5 + 0.5 * sig, 0.0), 1.0)

        p =  uu * cos_t + vv * sin_t
        q = -uu * sin_t + vv * cos_t

        pmr  = (p - r) / sr
        ppr  = (p + r) / sr
        
        qst  = q / st
        qst2 = qst * qst

        rho2_p = pmr * pmr + qst2
        rho2_m = ppr * ppr + qst2

        g_pair = tl.exp(-0.5 * rho2_p) + tl.exp(-0.5 * rho2_m)
        f = 1.0 - d * g_pair
        f = tl.minimum(tl.maximum(f, 0.0), 1.0)

        mask = mask * f

    tl.store(out_ptr + out_off, mask, mask=valid)

def render_notch_filter(params, image_shape, min_radius=2.0, sigma_range=(0.6, 64.0)):
    H, W = image_shape
    min_dim = float(min(H, W))
    B, K, _ = params.shape
    device = params.device

    params_c = params.contiguous()
    out = torch.empty(B, 1, H, W, device=device, dtype=torch.float32)
    out_flat = out.view(B, H, W)

    BLOCK_H, BLOCK_W = 64, 64
    grid = (B, triton.cdiv(H, BLOCK_H), triton.cdiv(W, BLOCK_W))

    _render_notch_kernel[grid](
        params_c, out_flat, H, W, K,
        min_dim, float(min_radius), float(sigma_range[0]), float(sigma_range[1]),
        params_c.stride(0), params_c.stride(1), params_c.stride(2),
        out_flat.stride(0), out_flat.stride(1), out_flat.stride(2),
        BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, num_warps=4, num_stages=2,
    )
    return out
