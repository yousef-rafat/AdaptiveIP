import torch
import numpy as np
import torch.nn.functional as F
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
    if "polar_grid" not in _local_fourier_cache:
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
        _local_fourier_cache["polar_grid"] = grid
    else:
        grid = _local_fourier_cache["polar_grid"]
    return grid

def get_inverse_log_polar_grid(H, W, f_min, f_max, device):
    if "inverse_grid" not in _local_fourier_cache:
        min_dim = min(H, W)

        Y, X = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing = 'ij')

        # center the grid because the zero-frequency dc components are in the middle
        # because of the fft shift we did
        Y_center = Y - (H / 2.0)
        X_center = X - (W / 2.0)

        r = torch.sqrt(Y_center ** 2 + X_center ** 2)
        # [-pi, pi] to [0, 2*pi] to match the rest of the codebase
        theta = torch.atan2(Y_center, X_center) % (2 * torch.pi)

        log_r = torch.log(torch.clamp(r / min_dim, min=f_min))
        r_norm = 2.0 * (log_r - np.log(f_min)) / (np.log(f_max) - np.log(f_min)) - 1.0
        r_norm = torch.clamp(r_norm, min=-1.0, max=1.0)

        theta_norm = (theta / torch.pi) - 1.0

        grid = torch.stack([theta_norm, r_norm], dim = -1)
        _local_fourier_cache["inverse_grid"] = grid
    else:
        grid = _local_fourier_cache["inverse_grid"]
    return grid

def to_log_polar(fft_mag, n_r=64, n_theta=64, f_min=1/3840, f_max = 0.707, sigma=0.4, max_radius=20):
    B, _, H, W = fft_mag.shape
    device = fft_mag.device

    grid = get_log_polar_grid(H, W, f_min, f_max, n_r, n_theta, device)

    # use grid_sample to index logpolar[r, theta] = fft_mag[x_float, y_float]
    grid = grid.unsqueeze(0).expand(B, -1, -1, -1)
    return anisotropic_ewa_triton(fft_mag, grid.to(fft_mag.dtype), sigma=sigma, max_radius=max_radius)


def from_log_polar(log_mask, image_shape, f_min = 1/3840, f_max=0.707, sigma=0.4, max_radius=4):
    device = log_mask.device
    B = log_mask.shape[0]
    H, W = image_shape

    grid = get_inverse_log_polar_grid(H, W, f_min, f_max, device)

    grid = grid.unsqueeze(0).expand(B, -1, -1, -1)
    return anisotropic_ewa_triton(log_mask, grid.to(log_mask.dtype), sigma=sigma, max_radius=max_radius)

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

def reconstruct_cartesian_mask(model_output, image_shape):
    out = from_log_polar(model_output, image_shape)

    log_mag = out[:, 0:1]
    sin = out[:, 1:2]
    cos = out[:, 2:3]

    # log-mag -> mag
    r_mag = torch.exp(torch.clamp(log_mag, max=2.0))

    # get the phase
    r_phase = torch.atan2(sin, cos)

    complex_mask = torch.complex(
        r_mag * torch.cos(r_phase), 
        r_mag * torch.sin(r_phase)
    )
    return complex_mask

# model predicts a notch filter to remove the moire
def render_notch_filter(params, image_shape, min_radius=2.0, sigma_range=(0.6, 64.0)):
    """
    params: model output
    returns a (B, 1, H, W) filter to be multiplied aganist a complex FFT
    """
    device = params.device
    H, W = image_shape

    v, u = torch.meshgrid(
        torch.arange(H, device=device, dtype=torch.float32),
        torch.arange(W, device=device, dtype=torch.float32)
    )
    u, v = u.view(1, 1, H, W), v.view(1, 1, H, W)

    confidence, log_r, theta, log_sr, log_st, depth = params.float().unbind(-1)

    r = log_r.exp().clamp(min_radius)
    cos_t, sin_t = torch.cos(theta), torch.sin(theta)
    u0, v0 = r * cos_t, r * sin_t
    sr = log_sr.exp().clamp(*sigma_range)
    st = log_st.exp().clamp(*sigma_range)

    d = torch.sigmoid(depth)
    d = d * confidence.squeeze(-1)
    
    # math for the positive pair
    du_p = u - u0
    dv_p = v - v0

    a_p = du_p * cos_t + dv_p * sin_t
    b_p = -du_p * sin_t + dv_p * cos_t
    rho2_p = (a_p / sr)**2 + (b_p / st)**2

    # math for the negative pair (for hermetrian fft matrix)
    du_m = u + u0
    dv_m = v + v0

    # For the - pair, the radial direction is inverted (-cos_t, -sin_t)
    a_m = du_m * (-cos_t) + dv_m * (-sin_t)
    b_m = -du_m * (-sin_t) + dv_m * (-cos_t)
    rho2_m = (a_m / sr)**2 + (b_m / st)**2
    g_pair = torch.exp(-0.5 * rho2_p) + torch.exp(-0.5 * rho2_m)

    # apply depth
    mask_components = 1.0 - d * g_pair
    
    # multiply all the masks together
    mask = torch.prod(mask_components, dim=1) # (B, H, W)
    
    return mask.unsqueeze(1) # (B, 1, H, W)
