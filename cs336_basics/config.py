from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Type, TypeVar

import tomllib


@dataclass
class TrainTokenizerConfig:
    file_path: str = ""
    vocab_size: int = 10000
    save_model_path: str = "output/tokenizer/v1"
    use_swanlab: bool = False
    swanlab_project: str = "cs336_assignment1"
    swanlab_experiment_name: str = ""
    swanlab_mode: str = "cloud"


@dataclass
class PreprocessConfig:
    tokenizer_path: str = "output/tokenizer/v1"
    vocab_size: int = 10000
    dataset_path: str = ""
    save_data_path: str = "output/dataset/v1"
    validation_dataset_path: str = ""
    validation_save_data_path: str = ""
    use_swanlab: bool = False
    swanlab_project: str = "cs336_assignment1"
    swanlab_experiment_name: str = ""
    swanlab_mode: str = "cloud"


@dataclass
class RandomSeedConfig:
    random_seed: int = 0


@dataclass
class TransformerLMConfig:
    vocab_size: int = 10000
    context_length: int = 256
    d_model: int = 512
    d_ff: int = 1344
    rope_theta: int = 10000
    num_layers: int = 4
    num_heads: int = 16
    # ablation switches: defaults reproduce the normal architecture
    use_rmsnorm: bool = True   # False -> remove RMSNorm
    pre_norm: bool = True      # False -> post-norm Transformer block
    use_rope: bool = True      # False -> NoPE
    use_swiglu: bool = True    # False -> plain SiLU FFN instead of SwiGLU


@dataclass
class OptimizerConfig:
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1


@dataclass
class LRSchedulerConfig:
    max_learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_iters: int = 100
    cosine_cycle_iters: int = 10000


@dataclass
class GradientClippingConfig:
    max_l2_norm: float = 1.0
    eps: float = 1e-6


@dataclass
class DatasetConfig:
    training_set_path: str = ""
    validation_set_path: str = ""


@dataclass
class TrainConfig:
    batch_size: int = 128
    # gradient accumulation: micro-batch = batch_size // grad_accum_steps;
    # batch_size stays the EFFECTIVE batch (tokens per optimizer step)
    grad_accum_steps: int = 1
    max_iters: int = 10000
    out_path: str = "output/checkpoint"
    resume_from: str = ""
    checkpoint_interval: int = 1000
    print_loss_interval: int = 50
    eval_interval: int = 500
    eval_batches: int = 20
    use_swanlab: bool = False
    swanlab_project: str = "cs336_assignment1"
    swanlab_experiment_name: str = ""
    swanlab_mode: str = "cloud"
    device: str | None = None
    dtype: str | None = None
    seed: RandomSeedConfig = field(default_factory=RandomSeedConfig)
    model: TransformerLMConfig = field(default_factory=TransformerLMConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: LRSchedulerConfig = field(default_factory=LRSchedulerConfig)
    grad_clip: GradientClippingConfig = field(default_factory=GradientClippingConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)


@dataclass
class DecodeConfig:
    checkpoint_path: str = "output/checkpoint/tinystories.pt"
    tokenizer_path: str = "output/tokenizer/tinystories"
    max_tokens: int = 100
    temperature: float = 1.0
    threshold_p: float = 0.9


T = TypeVar("T")


def _from_dict(cls: Type[T], data: dict[str, Any]) -> T:
    """Recursively build a (possibly nested) dataclass instance from a dict.

    Only keys that match a dataclass field are used; the rest are ignored, so a
    config file may omit any field to keep its default value.
    """
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        if is_dataclass(f.type) and isinstance(value, dict):
            kwargs[f.name] = _from_dict(f.type, value)
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _load_toml(path: str | Path) -> dict[str, Any]:
    """Load a TOML file, resolving an optional top-level ``extends`` base file first."""
    path = Path(path)
    with open(path, "rb") as f:
        data = tomllib.load(f)
    extends = data.pop("extends", None)
    if extends:
        base_path = (path.parent / extends).resolve()
        data = _deep_merge(_load_toml(base_path), data)
    return data


def load_config(path: str | Path, cls: Type[T], section: str | None = None) -> T:
    """Load a TOML file into a dataclass.

    Args:
        path: Path to the ``.toml`` file.
        cls: The dataclass to build.
        section: Optional top-level table name to load (e.g. ``"train"``). If
            ``None``, the whole file is treated as the dataclass's fields.
    """
    data = _load_toml(path)
    if section is not None:
        data = data[section]
    return _from_dict(cls, data)
