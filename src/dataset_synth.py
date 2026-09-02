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

        if ram_cache_gigs != 0.0:
            self._create_ram_cache(ram_cache_gigs)

        if dist.is_initialized() and self.world_size > 1:
            dist.barrier()

    def __len__(self):
        return len(self.file_paths)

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
            x = int(torch.randint(0, ((w - self.size) // MCU) + 1, (1,)).item()) * MCU
            y = int(torch.randint(0, ((h - self.size) // MCU) + 1, (1,)).item()) * MCU
            x, y = int(x), int(y)
            c_np = np.array(turbo_decode(turbo_jpeg.crop(clean_bytes, x, y, self.size, self.size)))
            n_np = np.array(turbo_decode(turbo_jpeg.crop(noise_bytes, x, y, self.size, self.size)))
            found = True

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
        
        if self.agument:
            # horizontal flip
            if np.random.rand() > 0.5:
                img = torch.flip(img, dims=[3])
                noise = torch.flip(noise, dims=[3])

        return img, noise
