"""Command-line entry points for the tokenizer / preprocess / train pipeline.

Usage:
    python -m cs336_basics.cli train_tokenizer --config config/dry.toml
    python -m cs336_basics.cli preprocess --config config/dry.toml
    python -m cs336_basics.cli train --config config/dry.toml
"""

import logging

import fire
import torch

from cs336_basics.config import DecodeConfig, TrainConfig, load_config
from cs336_basics.checkpointing import validate_checkpoint_config
from cs336_basics.decode import decode as _decode
from cs336_basics.pipeline import load_tokenizer
from cs336_basics.pipeline import preprocess as _preprocess
from cs336_basics.pipeline import train_tokenizer as _train_tokenizer
from cs336_basics.train import train as _train
from cs336_basics.transformer import Transformer_LM


def _configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def train_tokenizer(config: str) -> None:
    _configure_logging()
    _train_tokenizer(config)


def preprocess(config: str) -> None:
    _configure_logging()
    _preprocess(config)


def train(config: str) -> None:
    _configure_logging()
    _train(config)


def decode(
    config: str,
    prompt: str,
    max_tokens: int | None = None,
    temperature: float | None = None,
    threshold_p: float | None = None,
) -> None:
    decode_cfg = load_config(config, DecodeConfig, section="decode")
    train_cfg = load_config(config, TrainConfig, section="train")
    m = train_cfg.model

    device = torch.device(train_cfg.device) if train_cfg.device else torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = Transformer_LM(
        m.vocab_size, m.context_length, m.d_model, m.num_layers, m.num_heads,
        m.d_ff, m.rope_theta, device,
        use_rmsnorm=m.use_rmsnorm, pre_norm=m.pre_norm,
        use_rope=m.use_rope, use_swiglu=m.use_swiglu,
    )
    checkpoint = torch.load(decode_cfg.checkpoint_path, map_location=device, weights_only=False)
    validate_checkpoint_config(checkpoint, model)
    model.load_state_dict(checkpoint["model"])
    model = model.to(device)
    model.eval()

    tokenizer = load_tokenizer(decode_cfg.tokenizer_path)
    completion = _decode(
        prompt=prompt,
        max_tokens=max_tokens if max_tokens is not None else decode_cfg.max_tokens,
        temperature=temperature if temperature is not None else decode_cfg.temperature,
        threshold_p=threshold_p if threshold_p is not None else decode_cfg.threshold_p,
        tokenizer=tokenizer,
        transformer_LM=model,
    )
    print(prompt + completion)


def main() -> None:
    fire.Fire(
        {
            "train_tokenizer": train_tokenizer,
            "preprocess": preprocess,
            "train": train,
            "decode": decode,
        }
    )


if __name__ == "__main__":
    main()
