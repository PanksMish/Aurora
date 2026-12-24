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
# Islam-2S: our re-implementation of the efficient two-stream design of Islam et al. (IJCNN 2021),
# "Efficient Two-Stream Network for Violence Detection Using Separable Convolutional LSTM".
# It is written from the paper's description, NOT from the authors' code (none was available to us),
# so report it as "a re-implementation in the style of Islam et al.", never as their official model.
# Design: two ImageNet MobileNetV2 streams (RGB frames; frame differences), each followed by a
# separable ConvLSTM, fused by element-wise multiplication of the two feature maps, global average
# pooling and a linear classifier. Trained with OUR protocol (same splits, 16 frames, 224 px).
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
