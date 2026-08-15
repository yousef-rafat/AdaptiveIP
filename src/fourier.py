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
