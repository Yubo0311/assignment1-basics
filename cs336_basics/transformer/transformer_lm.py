from torch import Tensor, nn
import torch
from typing import Optional
from jaxtyping import Float, Int
from ..tokenizer import train_bpe, Tokenizer
from ..func import softmax
from . import Embedding, Transformer_block, Linear, RMSNorm
class Transformer_LM(nn.Module):
    def __init__(
            self,
            vocab_size: int,
            context_length: int,
            d_model: int,
            num_layers: int,
            num_heads: int,
            d_ff: int,
            rope_theta: float,
            device:Optional[torch.device]=None,
            dtype:Optional[torch.dtype]=None,
            use_rmsnorm: bool = True,
            pre_norm: bool = True,
            use_rope: bool = True,
            use_swiglu: bool = True,
    ):
        super().__init__()
        # checkpoint 配置校验用：只记录结构超参（不含 device/dtype）
        self.model_config = {
            "vocab_size": vocab_size,
            "context_length": context_length,
            "d_model": d_model,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "d_ff": d_ff,
            "rope_theta": rope_theta,
            "use_rmsnorm": use_rmsnorm,
            "pre_norm": pre_norm,
            "use_rope": use_rope,
            "use_swiglu": use_swiglu,
        }
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, device, dtype)
        self.layers = nn.ModuleList([
            Transformer_block(
                d_model, num_heads, d_ff, context_length, rope_theta, device, dtype,
                use_rmsnorm=use_rmsnorm, pre_norm=pre_norm, use_rope=use_rope, use_swiglu=use_swiglu,
            )
            for i in range(num_layers)
        ])
        self.lm_head = Linear(d_model, vocab_size, device, dtype)
        # ablation: use_rmsnorm=False -> 去掉最后的 norm
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype) if use_rmsnorm else nn.Identity()


    def forward(self, x:Int[Tensor, " batch_size sequence_length"])->Float[Tensor, " batch_size sequence_length vocab_size"]:
        x = self.token_embeddings(x)
        for block in self.layers:
            x = block(x)
        x = self.ln_final(x)
        x = self.lm_head(x)
        return x

        