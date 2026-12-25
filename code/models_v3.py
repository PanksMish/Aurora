"""models_v2.py: drop-in superset of models.py. Name 'AURORA-Net' is unchanged; add switches with '+':

  AURORA-Net+ts    temporal shift inside the MobileNetV2 blocks (TSM-style, 0 extra params/FLOPs)
  AURORA-Net+tp    attention pooling over ALL ConvLSTM time steps instead of the last hidden state only
  AURORA-Net+dg    learnable gain on the frame-difference input (differences are tiny after ImageNet norm)
  AURORA-Net+aux   auxiliary classifier on each stream during training (stops one stream dominating)
  AURORA-Net+all   all four.   Combine freely: AURORA-Net+ts+tp

Whether each switch helps is an empirical question; the ablation in the paper reports it. Choose by VAL accuracy.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights, resnet50, ResNet50_Weights
from torchvision.models.mobilenetv2 import InvertedResidual
from torchvision.models.video import r3d_18, R3D_18_Weights, swin3d_t, Swin3D_T_Weights

FAMILY = {
    "C-LSTM": "CNN/Recurrent", "3D-CNN": "CNN/Recurrent", "I3D": "CNN/Recurrent",
    "TSN": "Efficient Temporal", "TSM": "Efficient Temporal", "TDN": "Efficient Temporal",
    "Swin-ViT": "Transformer/SSM", "V-Mamba": "Transformer/SSM", "DB-VideoMamba": "Transformer/SSM",
    "CUE-Net": "Violence-Specific", "Vi-SAFE": "Violence-Specific",
    "AURORA-Net": "Proposed",
}
FLAGS = {"ts", "tp", "dg", "aux", "sg", "cc", "nu"}
ALL = {"ts", "tp", "dg", "aux"}   # what "+all" switches on (the Round-2 upgrades)
# Component-ablation switches (Round 3): sg = appearance stream only; cc = concatenation instead of CAF;
# nu = plain linear head instead of UHAM (no MC dropout, so no uncertainty).


class TemporalShift(nn.Module):
    """Shift 1/8 of channels one step back in time and 1/8 one step forward (zero-padded)."""
    def __init__(self, fold_div=8):
        super().__init__()
        self.T, self.fold_div = 1, fold_div

    def forward(self, x):
        if self.T <= 1:
            return x
        nt, c, h, w = x.shape
        x = x.reshape(nt // self.T, self.T, c, h, w)
        f = c // self.fold_div
        out = torch.zeros_like(x)
        out[:, :-1, :f] = x[:, 1:, :f]
        out[:, 1:, f:2 * f] = x[:, :-1, f:2 * f]
        out[:, :, 2 * f:] = x[:, :, 2 * f:]
        return out.reshape(nt, c, h, w)


class ConvLSTMCell(nn.Module):
    def __init__(self, cin, ch, k=3, separable=True):
        super().__init__()
        c = cin + ch
        if separable:
            self.gates = nn.Sequential(nn.Conv2d(c, c, k, padding=k // 2, groups=c), nn.Conv2d(c, 4 * ch, 1))
        else:
            self.gates = nn.Conv2d(c, 4 * ch, k, padding=k // 2)

    def forward(self, x, state):
        h, c = state
        i, f, o, g = self.gates(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class ConvLSTM(nn.Module):
    def __init__(self, cin, ch, separable=True):
        super().__init__()
        self.ch = ch
        self.cell = ConvLSTMCell(cin, ch, separable=separable)

    def forward(self, x, return_seq=False):  # (B,T,C,H,W)
        B, T, _, H, W = x.shape
        h = x.new_zeros(B, self.ch, H, W)
        c = x.new_zeros(B, self.ch, H, W)
        out = []
        for t in range(T):
            h, c = self.cell(x[:, t], (h, c))
            out.append(h)
        return torch.stack(out, 1) if return_seq else h


class Stream(nn.Module):
    def __init__(self, d, pretrained=True, separable=True, tshift=False, tpool="last"):
        super().__init__()
        w = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = mobilenet_v2(weights=w).features
        self.shifts = []
        if tshift:
            blocks = [m for m in self.backbone.modules() if isinstance(m, InvertedResidual) and m.use_res_connect]
            for m in blocks:  # shift only the residual branch, as in TSM
                s = TemporalShift()
                m.conv = nn.Sequential(s, m.conv)
                self.shifts.append(s)
        self.proj = nn.Conv2d(1280, d, 1)
        self.rnn = ConvLSTM(d, d, separable=separable)
        self.tpool = tpool
        if tpool == "attn":
            self.att = nn.Linear(d, 1)

    def forward(self, x):  # (B,T,3,H,W) -> (B,d,h,w)
        B, T = x.shape[:2]
        for s in self.shifts:
            s.T = T
        f = self.proj(self.backbone(x.flatten(0, 1)))
        f = f.reshape(B, T, *f.shape[1:])
        if self.tpool == "attn":
            seq = self.rnn(f, return_seq=True)                    # (B,T,d,h,w)
            wt = torch.softmax(self.att(seq.mean((3, 4))), 1)     # (B,T,1)
            return (seq * wt[..., None, None]).sum(1)
        return self.rnn(f)


class CAF(nn.Module):
    def __init__(self, d, heads=4):
        super().__init__()
        self.a2m = nn.MultiheadAttention(d, heads, batch_first=True)
        self.m2a = nn.MultiheadAttention(d, heads, batch_first=True)
        self.na, self.nm = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, a, m):
        a, m = a.flatten(2).transpose(1, 2), m.flatten(2).transpose(1, 2)
        a2 = self.na(a + self.a2m(a, m, m, need_weights=False)[0])
        m2 = self.nm(m + self.m2a(m, a, a, need_weights=False)[0])
        return torch.cat([a2.mean(1), m2.mean(1)], 1)


class UHAM(nn.Module):
    def __init__(self, din, n_cls=2, p=0.3, mc=8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, 256), nn.ReLU(), nn.Dropout(p), nn.Linear(256, n_cls))
        self.mc = mc

    def forward(self, z):
        return self.net(z)

    @torch.no_grad()
    def predict_with_uncertainty(self, z):
        was = self.training
        self.train()
        probs = torch.stack([F.softmax(self.net(z).float(), -1) for _ in range(self.mc)])
        self.train(was)
        mean = probs.mean(0)
        return mean, -(mean * mean.clamp_min(1e-8).log()).sum(-1)


class AuroraNet(nn.Module):
    def __init__(self, d=128, n_cls=2, pretrained=True, flags=()):
        super().__init__()
        flags = set(flags)
        assert flags <= FLAGS, f"unknown switches {flags - FLAGS}"
        tp = "attn" if "tp" in flags else "last"
        self.app = Stream(d, pretrained, tshift="ts" in flags, tpool=tp)
        self.single = "sg" in flags
        self.mot = None if self.single else Stream(d, pretrained, tshift="ts" in flags, tpool=tp)
        self.dgain = nn.Parameter(torch.tensor(3.0)) if "dg" in flags else None
        self.concat = "cc" in flags or self.single
        din = d if self.single else 2 * d
        self.caf = None if self.concat else CAF(d)
        self.head = nn.Linear(din, n_cls) if "nu" in flags else UHAM(din, n_cls)
        self.has_uham = "nu" not in flags
        self.aux = "aux" in flags
        if self.aux and not self.single:
            self.aux_a, self.aux_m = nn.Linear(d, n_cls), nn.Linear(d, n_cls)
        self.aux_logits = None  # set in training when +aux; read by train.py

    def embed(self, x):
        diff = x[:, 1:] - x[:, :-1]
        if self.dgain is not None:
            diff = diff * self.dgain
        a = self.app(x[:, 1:])
        if self.single:
            self.aux_logits = None
            return a.mean((2, 3))
        m = self.mot(diff)
        self.aux_logits = (self.aux_a(a.mean((2, 3))), self.aux_m(m.mean((2, 3)))) if (self.aux and self.training) else None
        if self.concat:
            return torch.cat([a.mean((2, 3)), m.mean((2, 3))], 1)
        return self.caf(a, m)

    def forward(self, x):
        return self.head(self.embed(x))

    @torch.no_grad()
    def predict_uncertain(self, x):
        if not self.has_uham:
            raise RuntimeError("this variant has no UHAM head (+nu)")
        return self.head.predict_with_uncertainty(self.embed(x))


class TSN(nn.Module):
    def __init__(self, n_cls=2, pretrained=True):
        super().__init__()
        self.net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.net.fc = nn.Linear(2048, n_cls)

    def forward(self, x):
        B, T = x.shape[:2]
        return self.net(x.flatten(0, 1)).view(B, T, -1).mean(1)


class CLSTM(nn.Module):
    def __init__(self, n_cls=2, d=128, pretrained=True):
        super().__init__()
        self.s = Stream(d, pretrained, separable=False)
        self.fc = nn.Linear(d, n_cls)

    def forward(self, x):
        return self.fc(self.s(x).mean((2, 3)))


class VideoNet(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x.permute(0, 2, 1, 3, 4))


def build(name, n_cls=2, pretrained=True):
    base, *flags = name.split("+")
    if base == "AURORA-Net":
        if flags == ["all"]:
            flags = sorted(ALL)
        return AuroraNet(n_cls=n_cls, pretrained=pretrained, flags=flags)
    if flags:
        raise ValueError(f"switches only apply to AURORA-Net: {name}")
    if base == "TSN":
        return TSN(n_cls, pretrained)
    if base == "C-LSTM":
        return CLSTM(n_cls, pretrained=pretrained)
    if base == "3D-CNN":
        m = r3d_18(weights=R3D_18_Weights.KINETICS400_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_cls)
        return VideoNet(m)
    if base == "Swin-ViT":
        m = swin3d_t(weights=Swin3D_T_Weights.KINETICS400_V1 if pretrained else None)
        m.head = nn.Linear(m.head.in_features, n_cls)
        return VideoNet(m)
    from external import EXTERNAL
    if base in EXTERNAL:
        try:
            return EXTERNAL[base](n_cls, pretrained=pretrained)
        except TypeError:
            return EXTERNAL[base](n_cls)
    raise NotImplementedError(f"{base}: register the official implementation in external.py")
