import torch
import numpy as np
import os
from typing import BinaryIO, IO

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
) -> int:
    checkpoint = torch.load(src, map_location=map_location)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    if "np_rng_state" in checkpoint:
        np_name, np_keys, np_pos, np_has_gauss, np_cached = checkpoint["np_rng_state"]
        np.random.set_state((np_name, np_keys.numpy().astype(np.uint32), np_pos, np_has_gauss, np_cached))
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"])
    return checkpoint["iteration"]