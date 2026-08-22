import os
import cv2
import glob
import torch
import shutil
import turbojpeg
import numpy as np
from numba import prange, njit
import torch.distributed as dist
from concurrent.futures import ThreadPoolExecutor
from turbojpeg import TJFLAG_FASTDCT, TJFLAG_FASTUPSAMPLE


@njit(parallel=True, cache=True)
def rgb_to_gray_fast_int(rgb_img):
    H, W, _ = rgb_img.shape
    gray = np.empty((H, W), dtype=np.uint8)
    for i in prange(H):
        for j in range(W):
            r = np.uint32(rgb_img[i, j, 0])
            g = np.uint32(rgb_img[i, j, 1])
            b = np.uint32(rgb_img[i, j, 2])
            gray[i, j] = np.uint8((r * 77 + g * 150 + b * 29) >> 8)
    return gray

@njit(parallel=True, cache=True)
def _spectral_prominence_rfft(mag, size, min_wavelength, max_wavelength, peak_radius=2, ring_radius=6):
    H, W = mag.shape
    half = size // 2
 
    r_min_sq = (size / max_wavelength) ** 2
    r_max_sq = (size / min_wavelength) ** 2
 
    # per-thread max to make prange reduction safe
    thread_max = np.zeros(H, dtype=np.float64)
 
    for i in prange(H):
        f_row = i if i <= half else i - size
        local_max = 0.0
        for j in range(W):
            f_col = j  # rfft2 columns are already non-negative frequencies
            dist_sq = f_row * f_row + f_col * f_col
            if dist_sq >= r_min_sq and dist_sq <= r_max_sq:
                val = mag[i, j]
                is_peak = True
                for wy in range(-peak_radius, peak_radius + 1):
                    ny = i + wy
                    if ny < 0 or ny >= H:
                        continue
                    for wx in range(-peak_radius, peak_radius + 1):
                        nx = j + wx
                        if nx < 0 or nx >= W:
                            continue
                        if mag[ny, nx] > val:
                            is_peak = False
                            break
                    if not is_peak:
                        break
 
                if is_peak:
                    ring_sum = 0.0
                    ring_count = 0
                    for wy in range(-ring_radius, ring_radius + 1):
                        ny = i + wy
                        if ny < 0 or ny >= H:
                            continue
                        for wx in range(-ring_radius, ring_radius + 1):
                            nx = j + wx
                            if nx < 0 or nx >= W:
                                continue
                            ring_sum += mag[ny, nx]
                            ring_count += 1
                    ring_avg = ring_sum / ring_count
                    ratio = val / (ring_avg + 1e-8)
                    if ratio > local_max:  # noqa: PLR1730
                        local_max = ratio
        thread_max[i] = local_max
 
    return thread_max.max()
 
# replaces np.gradient and returns mag.
@njit(parallel=True, cache=True)
def _grad_mag_numba(clean_gray):
    H, W = clean_gray.shape
    grad_mag = np.zeros((H, W), dtype=np.float32)
    for i in prange(H):
        for j in range(W):
            if j > 0 and j < W - 1:
                gx = (clean_gray[i, j+1] - clean_gray[i, j-1]) * 0.5
            elif j == 0:
                gx = clean_gray[i, 1] - clean_gray[i, 0]
            else:
                gx = clean_gray[i, W-1] - clean_gray[i, W-2]
 
            if i > 0 and i < H - 1:
                gy = (clean_gray[i+1, j] - clean_gray[i-1, j]) * 0.5
            elif i == 0:
                gy = clean_gray[1, j] - clean_gray[0, j]
            else:
                gy = clean_gray[H-1, j] - clean_gray[H-2, j]
 
            grad_mag[i, j] = np.sqrt(gx*gx + gy*gy)
    return grad_mag
 
@njit(parallel=True, cache=True)
def _calc_energy_numba(diff_gray, flat_mask, textured_mask):
    H, W = diff_gray.shape
    flat_sum = 0.0
    textured_sum = 0.0
    flat_count = 0
    textured_count = 0
 
    for i in prange(H):
        for j in range(W):
            val = diff_gray[i, j]
            val_sq = val * val
            if flat_mask[i, j]:
                flat_sum += val_sq
                flat_count += 1
            elif textured_mask[i, j]:
                textured_sum += val_sq
                textured_count += 1
 
    if flat_count < 50 or textured_count < 50:
        return 1.0
 
    flat_energy = flat_sum / flat_count
    textured_energy = textured_sum / textured_count
    return min(flat_energy / (textured_energy + 1e-8), 1.0)
 
 
def _gaussian_blur_matched(arr, sigma=2.0):
    radius = int(4.0 * sigma + 0.5)
    ksize = 2 * radius + 1
    return cv2.GaussianBlur(arr, (ksize, ksize), sigmaX=sigma, sigmaY=sigma,
                             borderType=cv2.BORDER_REFLECT101)
 
 
def _has_enough_moire(clean_rgb, noise_rgb,
                           min_wavelength=4, max_wavelength=40,
                           prom_threshold=6.0,
                           independence_threshold=0.4,
                           percentile_sample_size=20000,
                           _rng=None):
    # uses spectral prominence and indendence ratio with energy calculate
    # and indepedent ratio to calculate if the crop has enough high-energy moire

    if _rng is None:
        _rng = np.random.default_rng(0)
    
    # get gray
    diff = np.abs(noise_rgb.astype(np.int16) - clean_rgb.astype(np.int16)).astype(np.uint8)
    diff_gray = rgb_to_gray_fast_int(diff).astype(np.float32)
    clean_gray = rgb_to_gray_fast_int(clean_rgb).astype(np.float32)
 
    size = min(diff_gray.shape)
    diff_crop = diff_gray[:size, :size]
 
    # rfft2 to compute only half of the spectrum
    fft_r = np.fft.rfft2(diff_crop)
    mag = np.abs(fft_r).astype(np.float32)
 
    prom = _spectral_prominence_rfft(mag, size, min_wavelength, max_wavelength)
    if prom < prom_threshold:
        return False
 
    grad_mag = _grad_mag_numba(clean_gray)
    grad_mag = _gaussian_blur_matched(grad_mag, sigma=2.0)
 
    # sampled percentile
    n = grad_mag.size
    if n > percentile_sample_size:
        idx = _rng.choice(n, size=percentile_sample_size, replace=False)
        sample = grad_mag.flat[idx]
        thresh = np.percentile(sample, 40)
    else:
        thresh = np.percentile(grad_mag, 40)

    flat_mask = grad_mag <= thresh
    textured_mask = ~flat_mask

    ratio = _calc_energy_numba(diff_gray, flat_mask, textured_mask)
    return ratio >= independence_threshold

class MirageDataset(torch.utils.data.Dataset):
    def __init__(self, dir, size=512, is_video=False, seq_len=3, no_moire_percentage=0.15, ram_cache_gigs = 5.0, world_size=1, local_rank=0, agument=True):
        self.dir = dir
        self.size = size
        self.world_size = world_size
        self.local_rank = local_rank
        self.is_video = is_video
        self.seq_len = seq_len
        self.agument = agument
        self.no_moire_percentage = no_moire_percentage
        self._turbo = None

        def _handle_dir_or_file(d):
            if os.path.isdir(d):
                return [os.path.join(d, f) for f in os.listdir(d)]
            return [d]

        # 1-d file-path list regardless of directories or files
        def get_paths(dir):
            return sorted([
                file_path
                for d in glob.glob(os.path.join(dir, "*"))
                for file_path in _handle_dir_or_file(d)
            ])


        #v10000_00000.jpg
        #v10000_00001.jpg
        if is_video:
            clean_path, moire_path = dir
            moire_paths, clean_paths = get_paths(moire_path), get_paths(clean_path)
            pairs = list(zip(clean_paths, moire_paths))
            
            groups, order = {}, []
            for clean_p, moire_p in pairs:
                fname = os.path.basename(moire_p)  # e.g. "v10000_00000.jpg"                
                # "v10000_00000.jpg" -> "10000"
                vid = fname.split("v")[-1].split("_")[0]
                
                if vid not in groups:
                    groups[vid] = []
                    order.append(vid)
                groups[vid].append((clean_p, moire_p))

            def frame_key(pair):
                fname = os.path.basename(pair[1])
                # Extract frame number: "v10000_00000.jpg" -> 00000
                frame_num_str = fname.split("_")[-1].split(".")[0]
                return int(frame_num_str)

            # each item = one video: a time-sorted list of (clean, moire) frame pairs
            self.file_paths = [sorted(groups[v], key=frame_key) for v in order]
        else:
            self.file_paths = get_paths(dir)

        iterator = iter(self.file_paths)
        self.file_paths = list(zip(iterator, iterator))
        self._cache_dir = "/dev/shm/mirage_cache"

        self._crop_coord_dir = "/dev/shm/mirage_crop_coords"
        if self.local_rank == 0:
            os.makedirs(self._crop_coord_dir, exist_ok=True)

        if ram_cache_gigs != 0.0:
            self._create_ram_cache(ram_cache_gigs)

        if dist.is_initialized() and self.world_size > 1:
            dist.barrier()

    def __len__(self):
        return len(self.file_paths)
    
    def _crop_coord_path(self, idx):
        return os.path.join(self._crop_coord_dir, f"{idx}.npy")

    def _load_saved_coords(self, idx):
        path = self._crop_coord_path(idx)
        if os.path.exists(path):
            try:
                return np.load(path)
            except (EOFError, ValueError):
                return None  # partial write from a racing process, ignore
        return None

    def _save_coord(self, idx, x, y):
        path = self._crop_coord_path(idx)
        existing = self._load_saved_coords(idx)
        coords = existing.tolist() if existing is not None else []
        if len(coords) >= 3:
            return
        coords.append([x, y])
        # atomic write: write to temp file then rename, avoids torn reads
        # from other processes reading mid-write
        tmp_path = path + f".tmp{os.getpid()}"
        np.save(tmp_path, np.array(coords, dtype=np.int32))
        os.replace(tmp_path + ".npy" if not tmp_path.endswith(".npy") else tmp_path, path)

    def _create_ram_cache(self, ram_cache_gigs):
        if self.local_rank != 0:
            return
        
        if os.path.exists(self._cache_dir):
            shutil.rmtree(self._cache_dir)
        os.makedirs(self._cache_dir, exist_ok=True)

        limit_ram = int((1024 ** 3) * ram_cache_gigs)

        def process_single(i):
            img, noise = self.file_paths[i]
            try:
                with open(img, "rb") as f1, open(noise, "rb") as f2:
                    img = f1.read()
                    noise = f2.read()
                return img, noise
            except Exception:  # noqa: BLE001
                return None

        with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
            for i, result in enumerate(executor.map(process_single, range(len(self.file_paths)))):
                if result is None:
                    continue
                img, noise = result

                pair_bytes = len(img) + len(noise)

                if pair_bytes < limit_ram:
                    with open(os.path.join(self._cache_dir, f"{i}_1.jpg"), "wb") as f:
                        f.write(img)
                    with open(os.path.join(self._cache_dir, f"{i}_2.jpg"), "wb") as f:
                        f.write(noise)
                    limit_ram -= pair_bytes
                else:
                    break
        print(f"ram cache created with {i} amount of pairs saved")

    def _get_turbo(self):
        if not hasattr(self, '_turbo') or self._turbo is None:
            self._turbo = turbojpeg.TurboJPEG()
        return self._turbo

    def _load_and_crop(self, clean_bytes, noise_bytes, idx=None, crop=True, central_crop: tuple = (512, 1024)):
        turbo_jpeg = self._get_turbo()

        if isinstance(clean_bytes, str):
            with open(clean_bytes, "rb") as f1, open(noise_bytes, "rb") as f2:
                clean_bytes = f1.read()
                noise_bytes = f2.read()

        w, h, _, _ = turbo_jpeg.decode_header(clean_bytes)

        def turbo_decode(img_bytes):
            return turbo_jpeg.decode(img_bytes, pixel_format=turbojpeg.TJPF_RGB,
                                    flags=TJFLAG_FASTDCT | TJFLAG_FASTUPSAMPLE)

        c_np, n_np = None, None

        MCU = 16
        if w >= self.size and h >= self.size and crop:
            found = False
            saved = self._load_saved_coords(idx)

            if saved is not None and len(saved) > 0:
                x, y = saved[np.random.randint(0, len(saved))]
                x, y = int(x), int(y)
                c_np = np.array(turbo_decode(turbo_jpeg.crop(clean_bytes, x, y, self.size, self.size)))
                n_np = np.array(turbo_decode(turbo_jpeg.crop(noise_bytes, x, y, self.size, self.size)))
                found = True
            else:
                for _ in range(8):
                    x = int(torch.randint(0, ((w - self.size) // MCU) + 1, (1,)).item()) * MCU
                    y = int(torch.randint(0, ((h - self.size) // MCU) + 1, (1,)).item()) * MCU
                    c_np = np.array(turbo_decode(turbo_jpeg.crop(clean_bytes, x, y, self.size, self.size)))
                    n_np = np.array(turbo_decode(turbo_jpeg.crop(noise_bytes, x, y, self.size, self.size)))
                    if not _has_enough_moire(n_np, c_np):
                        continue
                    self._save_coord(idx, x, y)
                    found = True
                    break

            if not found:
                x = int(torch.randint(0, ((w - self.size) // MCU) + 1, (1,)).item()) * MCU
                y = int(torch.randint(0, ((h - self.size) // MCU) + 1, (1,)).item()) * MCU
                c_np = np.array(turbo_decode(turbo_jpeg.crop(clean_bytes, x, y, self.size, self.size)))
                n_np = np.array(turbo_decode(turbo_jpeg.crop(noise_bytes, x, y, self.size, self.size)))

        else:
            target_h, target_w = central_crop
            sh = ((h - target_h) // 2 // MCU) * MCU
            sw = ((w - target_w) // 2 // MCU) * MCU
            
            c_np = np.array(turbo_decode(turbo_jpeg.crop(clean_bytes, sw, sh, target_w, target_h)))
            n_np = np.array(turbo_decode(turbo_jpeg.crop(noise_bytes, sw, sh, target_w, target_h)))

        return c_np, n_np

    def _load_and_crop_video(self, idx):
        frames = list(self.file_paths[idx][0])
        
        def load_pair(paths):
            clean_path, moire_path = paths
            c, m = self._load_and_crop(clean_path, moire_path, crop=False)
            return torch.from_numpy(c), torch.from_numpy(m)
        
        # Read all frames in parallel instead of sequentially
        with ThreadPoolExecutor(max_workers=min(8, len(frames))) as pool:
            results = list(pool.map(load_pair, frames))
        
        clean_frames = [r[0] for r in results]
        moire_frames = [r[1] for r in results]
        
        return torch.stack(clean_frames), torch.stack(moire_frames)
    
    def handle_data(self, idx, crop=True):
        if self.is_video:
            img, img2 = self._load_and_crop_video(idx)
            if img is None:
                return None, None
        else:
            p1 = os.path.join(self._cache_dir, f"{idx}_1.jpg")
            p2 = os.path.join(self._cache_dir, f"{idx}_2.jpg")
            if not os.path.exists(p1):
                p1, p2 = self.file_paths[idx]
            
            with open(p1, "rb") as f1, open(p2, "rb") as f2:
                b1 = f1.read()
                b2 = f2.read()
            img, img2 = self._load_and_crop(b1, b2, idx, crop=crop)
            img, img2 = np.expand_dims(img, axis=0), np.expand_dims(img2, axis=0)
        return img, img2

    def __getitem__(self, idx):

        img, noise = self.handle_data(idx, crop=True)

        if img is None:
            return None, None

        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(img)
            noise = torch.from_numpy(noise)

        img = img.permute(0, 3, 1, 2)
        noise = noise.permute(0, 3, 1, 2)
        
        if self.agument:  # noqa: SIM102
            # horizontal flip
            if np.random.rand() > 0.5:
                img = torch.flip(img, dims=[3])
                noise = torch.flip(noise, dims=[3])

        return img, noise
