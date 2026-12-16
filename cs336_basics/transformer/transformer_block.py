from typing import Optional
import torch
from jaxtyping import Float
from torch import nn, Tensor
from .rms_norm import RMSNorm
from .attention import Multihead_self_attention
from .ffn import SwiGLU, SiLUFFN


class Transformer_block(nn.Module):
    def __init__(
            self,
            d_model: int,
            num_heads: int,
            d_ff: int,
            max_seq_len: int,
            theta: float,
            device: Optional[torch.device] = None,
            dtype: Optional[torch.dtype] = None,
            use_rmsnorm: bool = True,
            pre_norm: bool = True,
            use_rope: bool = True,
            use_swiglu: bool = True,
    ):
        super().__init__()
        self.pre_norm = pre_norm
        self.use_rope = use_rope
        # ablation: use_rmsnorm=False -> 用 nn.Identity() 顶掉两个 norm（无参数、无 state_dict key）
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype) if use_rmsnorm else nn.Identity()
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype) if use_rmsnorm else nn.Identity()
        self.attn = Multihead_self_attention(d_model, num_heads, max_seq_len, theta)
        # ablation: use_swiglu=False -> 普通两层 SiLU FFN
        self.ffn = SwiGLU(d_model, d_ff, device, dtype) if use_swiglu else SiLUFFN(d_model, d_ff, device, dtype)

    def forward(self, x: Float[Tensor, "... d_model"]) -> Float[Tensor, "... d_model"]:
        # ablation: use_rope=False (NoPE) -> token_positions 传 None，attention 内部会跳过 RoPE
        token_positions = None
        if self.use_rope:
            len_seq = x.shape[-2]
            token_positions = torch.arange(len_seq, device=x.device)

        if self.pre_norm:
            x = x + self.attn(self.ln1(x), token_positions)
            x = x + self.ffn(self.ln2(x))
        else:
            # ablation: post_norm
            x = self.ln1(x + self.attn(x, token_positions))
            x = self.ln2(x + self.ffn(x))
        return x
