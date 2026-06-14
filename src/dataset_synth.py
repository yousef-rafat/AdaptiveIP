import av
import os
import glob
import torch
import logging
import numpy as np
from PIL import Image
import torchvision.io as tv_io
from fourier import synthesize_physical_moire

def extract_video_av(path):
    container = av.open(path)
    vid = container.streams.video[0]

    frames = []
    for frame in container.decode(vid):
        frames.append(frame.to_ndarray(format="rgb24"))

    container.close()
    return torch.from_numpy(frames)
class MirageDataset(torch.utils.Dataset):
    def __init__(self, dir, size=512, is_video=False, seq_len=3, no_moire_percentage=0.15):
        self.dir = dir
        self.size = size
        self.is_video = is_video
        self.seq_len = seq_len
        self.no_moire_percentage = no_moire_percentage

        def _handle_dir_or_file(d):
            if os.isdir(d):
                return [os.path.join(dir, f) for f in os.listdir(d)]
            return [os.path.join(dir, d)]

        # 1-d file-path list regardless of directories or files
        self.file_paths = sorted([
            file_path
            for d in glob.glob(os.path.join(dir, "*"))
            for file_path in _handle_dir_or_file(d)
        ])

    def __len__(self):
        return len(self.file_paths)
    
    def _load_and_crop(self, path, crop=False):
        # loads and randomly crops the images if crop=True
        with Image.open(path) as img:
            img = img.convert("RGB") 
            w, h = img.size

            if w >= self.size and h >= self.size and crop:
                x = np.random.randint(0, w - self.size + 1)
                y = np.random.randint(0, h - self.size + 1)
                img = img.crop((x, y, x + self.size, y + self.size))
            else:
                img = img.resize((self.size, self.size), Image.Resampling.LANCZOS)

            return torch.from_numpy(np.array(img).astype(torch.float32) / 255.0).permute(2, 0, 1)
        
    def _load_and_crop_video(self, path, crop=False):
        vid = extract_video_av(path)
        T, H, W, _ = vid.shape
        if T < self.seq_len:
            logging.warning("Video Sequence is shorted than self.seq_len: " + self.seq_len)
            return None
        
        random_start = np.random.randint(0, T - self.seq_len + 1)
        vid = vid[random_start: random_start + self.seq_len]

        if H >= self.size and W >= self.size and crop:
            y = np.random.randint(0, H - self.size + 1)
            x = np.random.randint(0, W - self.size + 1)
            vid = vid[:, y : y + self.size, x : x + self.size, :]
        else:
            vid = torch.nn.functional.interpolate(
                vid.permute(0, 3, 1, 2), 
                size=(self.size, self.size), 
                mode='bilinear', 
                align_corners=False
            ).permute(0, 2, 3, 1) 

        return vid.permute(0, 3, 1, 2)
    
    def __getitem__(self, idx):

        path = self.file_paths[idx]
        if self.is_video:
            img = self._load_and_crop_video(path, crop=True)
            if img is None:
                # TODO: handle none in the training loop
                return None, None
        else:
            img = self._load_and_crop(path, crop=True).unsqueeze(0)

        no_moire_percentage = np.random.uniform(0.0, 1.0)
        if self.is_video:
            clean_images = []
            for t in img:
                # shift by 2 pixels
                img = torch.roll(img, shifts=2*t, dims = 1)
                # random start
                start_idx = np.random.randint(0, img.shape[0])
                clean_images.append(img[start_idx + self.seq_len])
            img = torch.stack(clean_images)

        if no_moire_percentage > self.no_moire_percentage:
            noise = synthesize_physical_moire(img, blur_sigma=np.random.uniform(0.6, 1.0))
        else:
            noise = img.clone()

        return img, noise
