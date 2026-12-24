"""AURORA-v2: a redesign of AURORA-Net driven by the Round 1-3 measurements.

What the data said (RWF-2000, 6 GB laptop GPU):
  * the frame-difference (motion) stream is the only component with a clear accuracy effect (+8.3 pts);
  * cross-stream attention (CAF) gave +0.2 pts (noise) and the MC-dropout head gave no accuracy gain;
  * seed-to-seed spread is large (77.5-84.8 % at full protocol); best epochs were often early (4-6 of 15);
  * the sequential ConvLSTM and two full-cost MobileNetV2 streams dominate cost.
So v2 keeps the motion stream and the uncertainty head, and changes the rest for cost and stability:

  lr  low-resolution motion stream: frame differences are fed at half resolution (~4x cheaper for that stream)
  tc  temporal-conv head: pool each frame to a vector, then residual 1-D temporal conv + attention pooling
      (parallel over time, replaces the sequential spatial ConvLSTM)
  gf  gated fusion of the two stream vectors (replaces CAF's attention over every spatial position)
  fb  freeze BatchNorm statistics of the pretrained backbones (TSN "partial BN"; batch 4 is a noisy BN batch)

  build("AURORA-v2")          -> lr + tc + gf + fb   (the proposed v2)
  build("AURORA-v2+lr+tc")    -> exactly the listed switches (for the ablation); "AURORA-v2+none" = none on
Everything else (baselines, AURORA-Net with its Round 2/3 switches) is delegated to models_v3.build.
Each switch is evaluated in the ablation reported in the paper.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

import models_v3
from models_v3 import UHAM, ConvLSTM

V2_FLAGS = {"lr", "tc", "gf", "fb"}


class StreamV2(nn.Module):
    """MobileNetV2 features -> per-clip vector (tc) or the original ConvLSTM map (not tc)."""
    def __init__(self, d, pretrained=True, tc=True):
        super().__init__()
        w = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = mobilenet_v2(weights=w).features
        self.tc = tc
        if tc:
            self.proj = nn.Linear(2 * 1280, d)             # avg + max pooled frame descriptor
            self.tconv = nn.Conv1d(d, d, 3, padding=1)
            self.norm = nn.LayerNorm(d)
            self.att = nn.Linear(d, 1)
        else:
            self.proj = nn.Conv2d(1280, d, 1)
            self.rnn = ConvLSTM(d, d, separable=True)

    def forward(self, x):                                   # (B,T,3,H,W) -> (B,d)
        B, T = x.shape[:2]
        f = self.backbone(x.flatten(0, 1))                  # (BT,1280,h,w)
        if not self.tc:
            f = self.proj(f)
            return self.rnn(f.reshape(B, T, *f.shape[1:])).mean((2, 3))
        v = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)  # (BT,2560)
        v = self.proj(v).reshape(B, T, -1)                  # (B,T,d)
        v = self.norm(v + F.gelu(self.tconv(v.transpose(1, 2)).transpose(1, 2)))
        wt = torch.softmax(self.att(v), 1)                  # (B,T,1)
        return (v * wt).sum(1)


class AuroraV2(nn.Module):
    def __init__(self, d=128, n_cls=2, pretrained=True, flags=V2_FLAGS):
        super().__init__()
        flags = set(flags)
        assert flags <= V2_FLAGS, f"unknown switches {flags - V2_FLAGS}"
        self.lowres, self.gated, self.freeze_bn = "lr" in flags, "gf" in flags, "fb" in flags
        tc = "tc" in flags
        self.app, self.mot = StreamV2(d, pretrained, tc), StreamV2(d, pretrained, tc)
        if self.gated:
            self.gate = nn.Linear(2 * d, d)
        self.head = UHAM(2 * d, n_cls)
        self.aux_logits = None                              # train.py reads this; v2 has no aux losses

    def train(self, mode=True):
        super().train(mode)
        if mode and self.freeze_bn:                         # keep ImageNet BN statistics fixed
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def embed(self, x):                                     # (B,T,3,H,W)
        diff = x[:, 1:] - x[:, :-1]
        if self.lowres:
            B, T = diff.shape[:2]
            diff = F.interpolate(diff.flatten(0, 1), scale_factor=0.5, mode="bilinear", align_corners=False)
            diff = diff.reshape(B, T, *diff.shape[1:])
        a, m = self.app(x[:, 1:]), self.mot(diff)
        if self.gated:
            g = torch.sigmoid(self.gate(torch.cat([a, m], 1)))
            return torch.cat([g * a, (1 - g) * m], 1)
        return torch.cat([a, m], 1)

    def forward(self, x):
        return self.head(self.embed(x))

    @torch.no_grad()
    def predict_uncertain(self, x):
        return self.head.predict_with_uncertainty(self.embed(x))


def build(name, n_cls=2, pretrained=True):
    base, *flags = name.split("+")
    if base == "AURORA-v2":
        fl = V2_FLAGS if not flags else (set() if flags == ["none"] else set(flags))
        return AuroraV2(n_cls=n_cls, pretrained=pretrained, flags=fl)
    return models_v3.build(name, n_cls, pretrained)
