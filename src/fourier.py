import torch
import numpy as np
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from farneback_flow import get_farneback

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

        return torch.clip(gt + noise, 0, 1).view(B, T, C, H, W), noise.view(B, T, C, H, W)

# model predicts a notch filter to remove the moire (fixed sigma for guassian)
def render_notch_filter(refined_x, refined_y, depth, image_shape, device, sigma=3.0):
    H, W = image_shape
    BT, K = refined_x.shape

    refined_x = refined_x.view(BT, K, 1, 1)
    refined_y = refined_y.view(BT, K, 1, 1)
    depth = depth.view(BT, K, 1, 1)

    if torch.is_tensor(sigma):
        sigma = sigma.view(BT, K, 1, 1)
    
    v_vals = torch.arange(H, device=device, dtype=torch.float32) - H / 2.0
    u_vals = torch.arange(W, device=device, dtype=torch.float32) - W / 2.0
    
    v_exp = v_vals.view(H, 1)
    u_exp = u_vals.view(1, W)
    
    mask = torch.ones(BT, H, W, device=device)
    
    def step(mask_k, cx, cy, d, sig):
        dist2_pos = (u_exp - cx)**2 + (v_exp - cy)**2
        dist2_neg = (u_exp + cx)**2 + (v_exp + cy)**2
        
        g = torch.exp(-0.5 * dist2_pos / sig**2) + torch.exp(-0.5 * dist2_neg / sig**2)
        return mask_k * (1.0 - d * g).clamp(0.0, 1.0)
    
    for k in range(K):
        cx = refined_x[:, k].view(BT, 1, 1)
        cy = refined_y[:, k].view(BT, 1, 1)
        d = depth[:, k].view(BT, 1, 1).clamp(0.0, 1.0)

        sig = sigma[:, k].view(BT, 1, 1) if torch.is_tensor(sigma) else sigma        
        mask = cp.checkpoint(step, mask, cx, cy, d, sig, use_reentrant=False)
    
    return mask.unsqueeze(1)
