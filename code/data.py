"""Video clip dataset. Layout: ROOT/{train,val,test}/{Fight,NonFight}/*.avi (RWF-2000 layout)."""
import glob
import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class VideoFolder(Dataset):
    def __init__(self, root, split, T=16, size=224, train=False, cache=None):
        """cache: optional frame-cache folder from cache_frames.py (same layout, .npy files)."""
        self.cache = cache
        d = os.path.join(cache or root, split)
        self.classes = sorted(c for c in os.listdir(d) if os.path.isdir(os.path.join(d, c)))
        assert len(self.classes) == 2, f"expected 2 class folders in {d}, got {self.classes}"
        # positive (violent) class = the folder not starting with 'non'/'no'
        self.pos = [i for i, c in enumerate(self.classes) if not c.lower().startswith(("non", "no"))][0]
        self.items = [(p, i) for i, c in enumerate(self.classes)
                      for p in sorted(glob.glob(os.path.join(d, c, "*.*")))]
        self.T, self.size, self.train = T, size, train

    def __len__(self):
        return len(self.items)

    def _frames(self, path):
        cap = cv2.VideoCapture(path)
        n = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        seg = n / self.T  # segment sampling: random offset in train, centre in eval
        idx = [min(int(seg * i + (random.random() if self.train else 0.5) * seg), n - 1) for i in range(self.T)]
        out, last = [], None
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
            if not ok and last is None:  # seek failed before any frame was read: fall back to frame 0
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, f = cap.read()
                if not ok:
                    raise RuntimeError(f"cannot decode any frame from {path}")
            last = f if ok else last
            out.append(cv2.cvtColor(last, cv2.COLOR_BGR2RGB))
        cap.release()
        return out

    def _cached(self, path):
        a = np.load(path)  # (K, s, s, 3) uint8 RGB; sample T of K with the same segment rule as _frames
        n = len(a)
        seg = n / self.T
        return [a[min(int(seg * i + (random.random() if self.train else 0.5) * seg), n - 1)] for i in range(self.T)]

    def __getitem__(self, k):
        path, y = self.items[k]
        fr = self._cached(path) if self.cache else self._frames(path)
        s = self.size
        if self.train:
            fr = [cv2.resize(f, (int(s * 1.14), int(s * 1.14))) for f in fr]
            h = fr[0].shape[0]
            oy, ox = random.randint(0, h - s), random.randint(0, h - s)
            fr = [f[oy:oy + s, ox:ox + s] for f in fr]
            if random.random() < 0.5:
                fr = [f[:, ::-1] for f in fr]
            if random.random() < 0.5:   # low-light / exposure variation
                g = random.uniform(0.5, 1.2)
                fr = [np.clip(f.astype(np.float32) * g, 0, 255).astype(np.uint8) for f in fr]
            if random.random() < 0.2:   # blur
                fr = [cv2.GaussianBlur(np.ascontiguousarray(f), (5, 5), 0) for f in fr]
        else:
            fr = [cv2.resize(f, (s, s)) for f in fr]
        x = (np.stack(fr).astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), y
