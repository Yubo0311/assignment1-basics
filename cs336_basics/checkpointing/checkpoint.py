import torch
import numpy as np
import os
from typing import Any, BinaryIO, IO


class CheckpointConfigMismatch(ValueError):
    """Raised when a checkpoint was saved from a model with a different config."""


def _get_model_config(model: torch.nn.Module) -> dict[str, Any] | None:
    """Model config recorded on the module (Transformer_LM sets `model_config`)."""
    cfg = getattr(model, "model_config", None)
    return dict(cfg) if cfg is not None else None


def validate_checkpoint_config(checkpoint: dict, model: torch.nn.Module, strict_config: bool = True) -> None:
    """Ensure the checkpoint was produced by a model with the same structural config."""
    saved = checkpoint.get("model_config")
    current = _get_model_config(model)

    # generic nn.Module (e.g. toy models in tests) on both sides: nothing to compare
    if saved is None and current is None:
        return

    if saved is None:
        if not strict_config:
            return
        raise CheckpointConfigMismatch(
            "checkpoint 里没有 model_config（旧格式），无法确认与当前模型配置一致；"
            "确认兼容请显式传 strict_config=False，或重新保存一次 checkpoint。"
        )

    if current is None:
        raise CheckpointConfigMismatch(
            f"当前模型没有 model_config，而 checkpoint 记录的配置是 {saved}；拒绝加载。"
        )

    if saved != current:
        missing = object()
        diffs = {
            k: (saved.get(k, missing), current.get(k, missing))
            for k in sorted(set(saved) | set(current))
            if saved.get(k, missing) != current.get(k, missing)
        }
        detail = ", ".join(f"{k}: ckpt={a!r} != model={b!r}" for k, (a, b) in diffs.items())
        raise CheckpointConfigMismatch(f"checkpoint 与当前模型配置不一致 -> {detail}")


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    np_name, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
        "model_config": _get_model_config(model),
        "np_rng_state": (np_name, torch.from_numpy(np_keys.copy()), np_pos, np_has_gauss, np_cached),
        "torch_rng_state": torch.get_rng_state(),
    }
    torch.save(checkpoint, out)
    return

def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    map_location=None,
    strict_config: bool = True,
) -> int:
    checkpoint = torch.load(src, map_location=map_location)
    validate_checkpoint_config(checkpoint, model, strict_config=strict_config)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if "np_rng_state" in checkpoint:
        np_name, np_keys, np_pos, np_has_gauss, np_cached = checkpoint["np_rng_state"]
        np.random.set_state((np_name, np_keys.numpy().astype(np.uint32), np_pos, np_has_gauss, np_cached))
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"])
    return checkpoint["iteration"]
