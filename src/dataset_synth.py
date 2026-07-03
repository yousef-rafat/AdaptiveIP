import av
import os
import glob
import torch
import shutil
import logging
import turbojpeg
import numpy as np
import torch.distributed as dist
from concurrent.futures import ThreadPoolExecutor
from turbojpeg import TJFLAG_FASTDCT, TJFLAG_FASTUPSAMPLE
from fourier import synthesize_physical_moire, extract_apply_moire

def extract_video_av(path):
    container = av.open(path)
    vid = container.streams.video[0]

    frames = []
    for frame in container.decode(vid):
        frames.append(frame.to_ndarray(format="rgb24"))

    container.close()
    return np.stack(frames)

class MirageDataset(torch.utils.data.Dataset):
    def __init__(self, dir, size=512, is_video=False, seq_len=3, no_moire_percentage=0.15, ram_cache_gigs = 5.0, only_load=None, device="cuda", world_size=1, local_rank=0):
        self.dir = dir
        self.size = size
        self.device = device
        self.world_size = world_size
        self.local_rank = local_rank
        self.is_video = is_video
        self.seq_len = seq_len
        self.no_moire_percentage = no_moire_percentage
        self._turbo = None

        def _handle_dir_or_file(d):
            if os.path.isdir(d):
                return [os.path.join(d, f) for f in os.listdir(d)]
            return [d]

        # 1-d file-path list regardless of directories or files
        self.file_paths = sorted([
            file_path
            for d in glob.glob(os.path.join(dir, "*"))
            for file_path in _handle_dir_or_file(d)
        ])

        iterator = iter(self.file_paths)
        self.file_paths = list(zip(iterator, iterator))
        self._cache_dir = "/dev/shm/mirage_cache"

        self._ram_cache = {}
        only_load = only_load if only_load is not None else len(self.file_paths)
        self._create_ram_cache(ram_cache_gigs, only_load)

        if dist.is_initialized() and self.world_size > 1:
            dist.barrier()

    def __len__(self):
        return len(self.file_paths)

    def _create_ram_cache(self, ram_cache_gigs, only_load):
        if self.local_rank != 0:
            return
        
        if os.path.exists(self._cache_dir):
            shutil.rmtree(self._cache_dir)
        os.makedirs(self._cache_dir, exist_ok=True)

        limit_ram = int((1024 ** 3) * ram_cache_gigs)

        def process_single(i):
            img, noise = self.handle_data(i, crop=True)
            if img is None:
                return None
            img = (img * 255).astype(np.uint8)
            noise = (noise * 255).astype(np.uint8)
            return img, noise

        with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
            for i, result in enumerate(executor.map(process_single, range(only_load))):
                if result is None:
                    continue
                img, noise = result

                pair_bytes = img.nbytes + noise.nbytes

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

    def _load_and_crop(self, path, crop=False, dims = None):
        with open(path, "rb") as f:
            img = f.read()

        turbo_jpeg = self._get_turbo()
        w, h, _, _ = turbo_jpeg.decode_header(img)
        if w >= self.size and h >= self.size and crop:
            if dims is None:
                MCU = 16
                x = np.random.randint(0, (w - self.size) // MCU) * MCU
                y = np.random.randint(0, (h - self.size) // MCU) * MCU
            else:
                x, y = dims

            img = turbo_jpeg.crop(img, x, y, self.size, self.size)
            dims = (x, y)

        img = turbo_jpeg.decode(img, pixel_format=turbojpeg.TJPF_RGB, flags=TJFLAG_FASTDCT | TJFLAG_FASTUPSAMPLE)

        return np.array(img), dims
        
    def _load_and_crop_video(self, path, crop=False, dims=None):
        vid = extract_video_av(path)
        vid = vid.float()

        T, H, W, _ = vid.shape
        if T < self.seq_len:
            logging.warning("Video Sequence is shorted than self.seq_len: " + self.seq_len)
            return None
        
        random_start = np.random.randint(0, T - self.seq_len + 1)
        vid = vid[random_start: random_start + self.seq_len]

        if H >= self.size and W >= self.size and crop:
            if dims is None:
                y = np.random.randint(0, H - self.size + 1)
                x = np.random.randint(0, W - self.size + 1)
            else:
                x, y = dims

            dims = (x, y)
            vid = vid[:, y : y + self.size, x : x + self.size, :]

        return vid, dims
    
    def handle_data(self, idx, dims=None, crop=False):
        path1, path2 = self.file_paths[idx]
        if self.is_video:
            img, dims = self._load_and_crop_video(path1, crop=crop, dims=dims)
            img2, _ = self._load_and_crop_video(path2, crop=crop, dims=dims)
            if img is None:
                return None, None
        else:
            img, dims = self._load_and_crop(path1, crop=crop, dims=dims)
            img2, _ = self._load_and_crop(path2, crop=crop, dims=dims)
            img, img2 = np.expand_dims(img, axis=0), np.expand_dims(img2, axis=0)
        return img, img2


    def __getitem__(self, idx):
        # NOTE: outdated code
        img = self.handle_data(idx)

        if img is None:
            return None, None

        no_moire_percentage = np.random.uniform(0.0, 1.0)

        if no_moire_percentage > self.no_moire_percentage:
            noise = torch.stack(
                [
                    synthesize_physical_moire(
                        frame, blur_sigma=np.random.uniform(0.6, 1.0)
                    )
                    for frame in img
                ]
            )
        else:
            noise = torch.from_numpy(img.copy()).permute(0, 3, 1, 2)

        img = torch.from_numpy(img).permute(0, 3, 1, 2)
        return img, noise

# dataset that contains real images with moire and non-moire
class NormalDataset(MirageDataset):
    def __getitem__(self, idx):

        if f"{idx}" in self._ram_cache:
            with open(self._cache_dir, f"{idx}_1.jpg", "rb") as f:
                img = f.read()
            with open(self._cache_dir, f"{idx}_2.jpg", "rb") as f:
                noise = f.read()
        else:
            img, noise = self.handle_data(idx, crop=True)

        # NOTE: the datasets with synth (img, noise) pairs create images with different
        # details, high-level frequencies that confuses the model in training
        # solution is to create an image of img = gt + extracted_noise
        img = extract_apply_moire(img, noise)

        if img is None:
            return None, None

        img = torch.from_numpy(img).permute(0, 3, 1, 2)
        noise = torch.from_numpy(noise).permute(0, 3, 1, 2)
        return img, noise
