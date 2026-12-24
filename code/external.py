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
