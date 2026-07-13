import torch
import numpy as np
import torch.nn.functional as F
from farneback_flow import get_farneback
from scipy.ndimage import gaussian_filter
from anisotropic_interpolation import anisotropic_ewa_triton
from colour_demosaicing import demosaicing_CFA_Bayer_Malvar2004, demosaicing_CFA_Bayer_bilinear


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

# apply camera subsampling of the moire by the sensor artificially causing how moire happens
# when using a camera (the camera's pixel size (sampling of light) is below Nyquist frequency causing sine wave artifacts)
# ending with recreating the demosaicing artifacts that appear after moire
# the sensor pitch simulate the effects of a further camera
def apply_camera_sampling(display, sensor_pitch=2, blur_sigma=0.0, method="malvar"):
    H, W, _ = display.shape

    blurred = gaussian_filter(display, sigma=(0, blur_sigma, 0))

    sensor_h = H // sensor_pitch
    sensor_w = (W // 3) // sensor_pitch
    
    # crop to the multiple of height and width (after H //)
    H_crop = sensor_h * sensor_pitch
    W_crop = sensor_w * sensor_pitch * 3
    cropped = blurred[:H_crop, :W_crop, :]
    
    # Reshape into a 5D block grid for fast vectorized sampling
    blocks = cropped.reshape(sensor_h, sensor_pitch, sensor_w, sensor_pitch * 3, 3)
    
    # get the bayer subpixels
    raw_r = blocks[:, :, :, 0::3, 0].mean(axis=(1, 3))
    raw_g1 = blocks[:, 0, :, 1::3, 1].mean(axis=-1)
    raw_g2 = blocks[:, 1, :, 1::3, 1].mean(axis=-1)
    raw_b = blocks[:, :, :, 2::3, 2].mean(axis=(1, 3))
    
    # packing into an R_G1_G2_B array
    bayer = np.zeros((sensor_h * sensor_pitch, sensor_w * sensor_pitch), dtype=np.float32)
    bayer[0::2, 0::2] = raw_r
    bayer[0::2, 1::2] = raw_g1
    bayer[1::2, 0::2] = raw_g2
    bayer[1::2, 1::2] = raw_b
    
    if method == 'malvar':
        rgb = demosaicing_CFA_Bayer_Malvar2004(bayer, pattern='RGGB')
    else:
        rgb = demosaicing_CFA_Bayer_bilinear(bayer, pattern='RGGB')
        
    return rgb


def create_subpixel_space(image, subpixel_scale=3):
    H, W, C = image.shape
    return (
        (image[:, :, :, None] * np.eye(subpixel_scale))\
            .reshape(H, W * subpixel_scale, C)
    )

def synthesize_physical_moire(image, subpixel_scale = 3, sensor_pitch=2, blur_sigma=0.8, noise_sigma=0.01):
    img = create_subpixel_space(image, subpixel_scale)
    img = apply_camera_sampling(img, sensor_pitch, blur_sigma)

    # restore the light loss from the subpixel space (using original image brightness)
    current_mean = img.mean()
    if current_mean > 1e-6:
        img = img * (image.mean() / current_mean)

    # add noise for regularization and for simulating camera sensor noise
    normal_noise = np.random.normal(0, noise_sigma, img.shape)
    img = np.clip(normal_noise + img, 0.0, 1.0) # between [0, 1]
    return torch.from_numpy(img).permute(2, 0, 1)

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
    r_mag = torch.exp(torch.clamp(log_mag, max=0.0))

    # get the phase
    r_phase = torch.atan2(sin, cos)

    complex_mask = torch.complex(
        r_mag * torch.cos(r_phase), 
        r_mag * torch.sin(r_phase)
    )
    return complex_mask
