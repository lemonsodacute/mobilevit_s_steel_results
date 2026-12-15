"""V5 training-only changes on the unchanged MobileViT-S MS+SE architecture."""
from copy import deepcopy
import torch
from torch.nn import functional as F

RECIPE = dict(name="v5_texture_ema", ema_decay=0.995, ema_warmup=10,
              crop_probability=0.55, min_scale=0.80, contrast=0.15,
              flip_horizontal=0.5, flip_vertical=0.5, transpose=0.5,
              selection="EMA validation macro-F1, then lower validation loss")


@torch.no_grad()
def augment(x):
    # Apply the same spatial transform to gray, CLAHE and Sobel. Each row
    # is sampled independently. Keep 45% at native resolution for texture.
    r = torch.rand((7, len(x)), device=x.device)
    def choose(row, p, other):
        return torch.where((r[row] < p)[:, None, None, None], other, x)
    x = choose(0, RECIPE["flip_horizontal"], x.flip(-1))
    x = choose(1, RECIPE["flip_vertical"], x.flip(-2))
    x = choose(2, RECIPE["transpose"], x.transpose(-2, -1))
    margin = r[3] * (1 - RECIPE["min_scale"])
    scale = 1 - margin
    dx, dy = (2 * r[4:6] - 1) * margin
    z = torch.zeros_like(scale)
    theta = torch.stack([scale, z, dx, z, scale, dy], dim=1).reshape(-1, 2, 3)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    crop = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    x = choose(6, RECIPE["crop_probability"], crop)
    gain = 1 + RECIPE["contrast"] * (2 * torch.rand((len(x), 1, 1, 1), device=x.device) - 1)
    avg = x.mean((2, 3), keepdim=True)
    return (x - avg) * gain + avg


class EMA:
    """Smooth all FP32 parameters and BN moments, only after a real optimizer step."""
    def __init__(self, model):
        self.net = deepcopy(model).eval().requires_grad_(False)
        self.steps = 0
        self.live, self.shadow, self.counters = [], [], []
        raw = model.state_dict()
        for name, buf in self.net.state_dict().items():
            if buf.is_floating_point():
                self.live.append(raw[name])
                self.shadow.append(buf)
            else:
                self.counters.append((buf, raw[name]))

    @torch.no_grad()
    def update(self):
        self.steps += 1
        decay = min(RECIPE["ema_decay"], (1 + self.steps) / (RECIPE["ema_warmup"] + self.steps))
        torch._foreach_lerp_(self.shadow, self.live, 1 - decay)

    @torch.no_grad()
    def validation_model(self):
        for buf, current in self.counters:
            buf.copy_(current)
        return self.net

    def restore(self, state):
        self.steps = int(state["ema_steps"])
        if self.steps <= 0:
            raise ValueError("Missing successful EMA updates")
        self.net.load_state_dict(state["ema_state_dict"], strict=True)
