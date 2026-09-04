import os, glob, shutil, tempfile
import torch
import numpy as np
import turbojpeg
import threading
from decord import VideoReader
from datasets import load_dataset
from huggingface_hub import HfFileSystem
from concurrent.futures import ThreadPoolExecutor
from turbojpeg import TJFLAG_FASTDCT, TJFLAG_FASTUPSAMPLE

VIDEO_EXT = (".mp4", ".webm", ".mov", ".mkv", ".avi")
FRAME_EXT = (".jpg", ".jpeg")

def _mp4_clip(vr, size, max_frames, augment):
    T = len(vr)
    if max_frames and T > max_frames:
        t0 = np.random.randint(0, T - max_frames)
        idxs = list(range(t0, t0 + max_frames))
    else:
        idxs = list(range(T))

    h, w = vr.get_batch([0]).asnumpy().shape[1:3]
    if augment and w >= size and h >= size:
        x, y = np.random.randint(0, w - size + 1), np.random.randint(0, h - size + 1)
        s, flip = size, np.random.rand() < 0.5
    else:
        s = min(size, w, h)
        x, y = (w - s) // 2, (h - s) // 2
        flip = False

    clip = vr.get_batch(idxs).asnumpy()[:, y:y + s, x:x + s]
    clip = torch.from_numpy(clip).permute(0, 3, 1, 2)
    if flip:
        clip = torch.flip(clip, dims=[3])
    return clip

class HFStreamingVideos(torch.utils.data.IterableDataset):
    def __init__(self, repo_id, split="train", size=512, max_frames=None,
                 max_videos=None, max_bytes=None, video_key="video",
                 augment=False, token=None):
        self.ds = load_dataset(repo_id, split=split, streaming=True, token=token)
        self.size, self.max_frames, self.augment = size, max_frames, augment
        self.max_videos, self.max_bytes, self.video_key = max_videos, max_bytes, video_key

    def __iter__(self):
        seen, total_bytes = 0, 0
        for sample in self.ds:
            blob = sample[self.video_key]
            data = blob["bytes"] if isinstance(blob, dict) else blob
            total_bytes += len(data)
            seen += 1
            if self.max_videos is not None and seen > self.max_videos:
                return
            if self.max_bytes is not None and total_bytes > self.max_bytes and seen > 1:
                return

            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
                f.write(data)
            try:
                vr = VideoReader(f.name, num_threads=0)
                yield _mp4_clip(vr, self.size, self.max_frames, self.augment)
            finally:
                os.remove(f.name)
