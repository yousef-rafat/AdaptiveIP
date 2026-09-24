import torch
import numpy as np
from decord import VideoReader
from datasets import load_dataset
from huggingface_hub import HfApi
from huggingface_hub import HfFileSystem
from huggingface_hub import hf_hub_download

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
    """mp4s from a hub dataset repo. mode="paths": repo of raw video files
    (DAVIS). mode="rows": parquet rows whose video_key is a repo-relative
    path (LLaVA-Video-178K). files download once via the hub cache."""
    def __init__(self, repo_id, mode="rows", config=None, split="train", size=512,
                 max_frames=None, augment=True, video_key="video",
                 filter_fn=None, token=None, rank=0, world=1):
        self.repo, self.mode, self.split = repo_id, mode, split
        self.size, self.max_frames, self.augment = size, max_frames, augment
        self.video_key, self.filter_fn = video_key, filter_fn
        self.token, self.rank, self.world = token, rank, world
        self.config = config

    def _paths(self):
        if self.mode == "paths":
            for f in HfApi(token=self.token).list_repo_files(self.repo, repo_type="dataset"):
                if f.lower().endswith((".mp4", ".webm")) and \
                   (self.filter_fn is None or self.filter_fn(f)):
                    yield f
        else:
            ds = load_dataset(self.repo, self.config, split=self.split, streaming=True, token=self.token)
            ds = ds.decode(False)
            ds = ds.shuffle(buffer_size=512, seed=0)
            for row in ds:
                yield row[self.video_key]["path"]

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        nw = info.num_workers if info else 1
        wid = info.id if info else 0
        shard, nshards = self.rank * nw + wid, self.world * nw
        for j, path in enumerate(self._paths()):
            if j % nshards != shard:      # row-level sharding: no download on skipped rows
                continue
            try:
                if self.mode == "rows":
                    prefix = f"hf://datasets/{self.repo}"
                    rest = path[len(prefix):].lstrip("/")
            
                    revision = None
                    if rest.startswith("@"):
                        revision, rest = rest[1:].split("/", 1)
            
                    local = hf_hub_download(
                        self.repo, rest, revision=revision,
                        repo_type="dataset", token=self.token,
                    )
                else:
                    local = hf_hub_download(self.repo, path, repo_type="dataset", token=self.token)
            
                vr = VideoReader(local, num_threads=0)
                yield path, _mp4_clip(vr, self.size, self.max_frames, self.augment)
            except Exception as e:
                print(f"Exception: {e}")