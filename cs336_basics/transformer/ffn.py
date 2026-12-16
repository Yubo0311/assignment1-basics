from math import ceil
from typing import Optional
import torch
from torch import Tensor, nn
from .linear import Linear

def silu(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)

# TODO(ablation swiglu vs silu): 实现一个普通 SiLU FFN（两层 Linear：
#   d_model -> d_ff -> d_model，中间用 SiLU 激活；注意参数命名要能让 load_state_dict 对齐），
#   供 Transformer_block 在 use_swiglu=False 时使用。
class GLU(nn.Module):
    def __init__(self, d_model:int, d_ff:int, device:Optional[torch.device] = None, dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.d_ff = d_ff
        self.linear1 = Linear(d_model, d_ff, device, dtype)
        self.linear2 = Linear(d_model, d_ff, device, dtype)

    def forward(self, x:Tensor)->Tensor:
        return torch.sigmoid(self.linear1(x)) * self.linear2(x)

class SwiGLU(nn.Module):
    def __init__(self,
                 d_model:int,
                 d_ff:int = -1, 
                 device: Optional[torch.device] = None, 
                 dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.d_model = d_model
        self.d_ff =  ceil(d_model*3/8)*64 if d_ff == -1 else d_ff
        self.w1 = Linear(d_model, self.d_ff, device, dtype)
        self.w2 = Linear(self.d_ff, d_model, device, dtype)
        self.w3 = Linear(d_model, self.d_ff, device, dtype)

    def forward(self, x:Tensor)-> Tensor:
        return self.w2(silu(self.w1(x)) * self.w3(x))

class SiLUFFN(nn.Module):
    def __init__(self,
                 d_model:int,
                 d_ff:int,
                 device: Optional[torch.device] = None,
                 dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w2 = Linear(d_ff, d_model, device, dtype)

    def forward(self, x:Tensor)-> Tensor:
        return self.w2(silu(self.w1(x)))