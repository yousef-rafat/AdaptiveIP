import io
import av
import os
import glob
import lmdb
import torch
import logging
import numpy as np
from PIL import Image
from fourier import synthesize_physical_moire

def extract_video_av(path):
    container = av.open(path)
    vid = container.streams.video[0]

    frames = []
    for frame in container.decode(vid):
        frames.append(frame.to_ndarray(format="rgb24"))

    container.close()
    return np.stack(frames)

class MirageDataset(torch.utils.data.Dataset):
    def __init__(self, dir, size=512, is_video=False, seq_len=3, no_moire_percentage=0.15, lmdb_path = "./cache_dir"):
        self.dir = dir
        self.size = size
        self.is_video = is_video
        self.seq_len = seq_len
        self.no_moire_percentage = no_moire_percentage
        self.lmdb_path = lmdb_path
        self.env = None # lazy init lmdb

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

        # build the lmdb by caching the files in the lmdb database
        if self.lmdb_path is not None:
            if not os.path.exists(lmdb_path):
                os.makedirs(lmdb_path, exist_ok=True)

            env = lmdb.open(self.lmdb_path, map_size = 1 << 40)
            with env.begin(write=True) as txn:
                for path in self.file_paths:
                    with open(path, "rb") as f:
                        txn.put(path.encode(), f.read())
            env.close()

    def __len__(self):
        return len(self.file_paths)
    
    def _get_env(self):
        if self.env is None:
            self.env = lmdb.open(self.lmdb_path, readonly=True, lock=False, readahead=False, meminit=False)
        return self.env
    
    def _load_and_crop(self, path, crop=False, dims = None):
        # loads and randomly crops the images if crop=True
        if self.lmdb_path is not None:
            with self._get_env().begin(write=False) as txn:
                raw = txn.get(path.encode())
            img = Image.open(io.BytesIO(raw))
        else:
            img = Image.open(path)

        img = img.convert("RGB") 
        w, h = img.size
        if w >= self.size and h >= self.size and crop:
            if dims is None:
                x = np.random.randint(0, w - self.size + 1)
                y = np.random.randint(0, h - self.size + 1)
            else:
                x, y = dims

            dims = (x, y)
            img = img.crop((x, y, x + self.size, y + self.size))

        return np.array(img).astype(np.float32) / 255.0, dims
        
    def _load_and_crop_video(self, path, crop=False, dims=None):
        # TODO: update video with lmdb database handling code
        vid = extract_video_av(path)
        vid = vid.float() / 255.0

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
        path = self.file_paths[idx]
        if self.is_video:
            img, dims = self._load_and_crop_video(path, crop=crop, dims=dims)
            if img is None:
                return None, None
        else:
            img, dims = self._load_and_crop(path, crop=crop, dims=dims)
            img = np.expand_dims(img, axis=0)
        return img, dims


    def __getitem__(self, idx):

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

        if (len(self.file_paths) - 1) < (idx + 1):
            return None, None

        # check for if file have 0000 == 0000 (same number)
        if (
            self.file_paths[idx].split("/")[-1].split("_")[0] 
            != self.file_paths[idx + 1].split("/")[-1].split("_")[0]
        ):
            return None, None
        
        img, dims = self.handle_data(idx, crop=True)
        noise, _ = self.handle_data(idx + 1, dims, crop=True)
    
        if img is None:
            return None, None

        img = torch.from_numpy(img).permute(0, 3, 1, 2)
        noise = torch.from_numpy(noise).permute(0, 3, 1, 2)
        return img, noise
