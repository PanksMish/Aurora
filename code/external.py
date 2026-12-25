"""Register baselines that need their authors' official code (I3D, TSM, TDN, VideoMamba, CUE-Net,
Dual-Branch VideoMamba, Vi-SAFE, ...).

Each entry maps a name to a function f(n_cls) -> nn.Module that takes (B, T, 3, H, W) and returns
logits (B, n_cls). Use the authors' released weights/code and the same train/val/test split and
pre-training policy as the other models. Do not add a model here that you did not actually train.

Example:
    # from tsm_repo.ops.models import TSN as _TSM
    # class TSMWrap(nn.Module):
    #     def __init__(self, n_cls): super().__init__(); self.m = _TSM(n_cls, 16, 'RGB', base_model='resnet50', shift=True)
    #     def forward(self, x): return self.m(x.flatten(1, 2))
    # EXTERNAL['TSM'] = TSMWrap
"""
EXTERNAL = {}


# ---------------------------------------------------------------------------------------------
# Islam-2S: a two-stream SepConvLSTM design IN THE STYLE OF Islam et al. (IJCNN 2021), adapted to our pipeline.
# It is NOT their model. Differences from the paper: they truncate a width-0.35 MobileNetV2 (7x7x56 maps, 64-filter
# SepConvLSTM, 0.33 M params), use LeakyReLU(RGB) x Sigmoid(diff) fusion, background-suppressed frames, an FC head,
# 32 frames and ~150 epochs; this version uses the full-width MobileNetV2 shared with AURORA, plain multiplication,
# a linear head, 16 frames and our 15-epoch recipe. Report it as "Islam-2S, adapted", never as their result.
# ---------------------------------------------------------------------------------------------
import torch
import torch.nn as nn
from models_v3 import Stream


class Islam2S(nn.Module):
    def __init__(self, n_cls=2, d=128, pretrained=True):
        super().__init__()
        self.app = Stream(d, pretrained, separable=True)
        self.mot = Stream(d, pretrained, separable=True)
        self.fc = nn.Linear(d, n_cls)

    def forward(self, x):                      # (B,T,3,H,W)
        diff = x[:, 1:] - x[:, :-1]
        a = self.app(x[:, 1:])                 # (B,d,h,w)
        m = self.mot(diff)
        return self.fc((a * m).mean((2, 3)))


EXTERNAL["Islam-2S"] = Islam2S
