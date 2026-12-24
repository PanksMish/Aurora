"""Exponential moving average of weights (reduces seed-to-seed variance; evaluate with the EMA copy).

    from ema import ModelEMA
    ema = ModelEMA(model, decay=0.99)          # after the model is on the device, before training
    ... after every optimizer.step():  ema.update(model)
    ... for validation / test / checkpointing use ema.module instead of model
Decay 0.99 suits ~340 steps/epoch x 15 epochs; for the 5-epoch pilot use 0.98.
"""
import copy
import torch


class ModelEMA:
    def __init__(self, model, decay=0.99):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.n = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))      # warm-up so early steps are not stuck at init
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])                                 # e.g. BatchNorm num_batches_tracked
