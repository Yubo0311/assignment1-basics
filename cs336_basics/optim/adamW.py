from torch import sqrt
import math
import torch
from typing import Optional, Callable

class AdamW(torch.optim.Optimizer):
    def __init__(self,params,  lr: float, betas:tuple[float, float], eps: float, weight_decay: float):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"alpha": lr, "beta_1": betas[0], "beta_2" : betas[1], "epsilon":eps, "lambda":weight_decay}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self,  closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            alpha = group["alpha"]
            beta_1 = group["beta_1"]
            beta_2 = group["beta_2"]
            epsilon = group["epsilon"]
            lam = group["lambda"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                m = state.get("m", 0)
                v = state.get("v", 0)
                t = state.get("t", 1)
                alpha_t = alpha*math.sqrt(1-beta_2**t)/(1-beta_1**t)
                p.sub_(p,alpha=alpha*lam)
                m = beta_1*m+(1-beta_1)*grad
                v = beta_2*v+(1-beta_2)*torch.square(grad)
                p.sub_(alpha_t*m/(sqrt(v)+epsilon))
                state["m"] = m
                state["v"] = v
                state["t"] = t+1
        return loss