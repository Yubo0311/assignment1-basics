from math import sqrt
from typing import Iterable
import torch
@torch.no_grad()
def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, epsilon = 1e-6):
    params = [p for p in parameters if p.grad is not None]
    l2_norm = sqrt(sum(torch.sum(torch.square(p.grad)) for p in params))
    if l2_norm > max_l2_norm:
            clip_coef = max_l2_norm / (l2_norm + epsilon)
            for p in params:
                p.grad.multiply_(clip_coef)