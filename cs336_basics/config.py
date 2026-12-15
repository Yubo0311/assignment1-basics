from dataclasses import dataclass, field
@dataclass
class PreprocessConfig:
    file_path:str
    vocab_size:int
    


@dataclass
class RandomSeedConfig:
    random_seed:int = 0


@dataclass
class TransformerLMConfig:
    vocab_size:int = 10000
    context_length:int = 256
    d_model:int = 512
    d_ff:int = 1344
    rope_theta:int = 10000
    num_layers:int = 4
    num_heads:int = 16

@dataclass
class OptimizerConfig:
    beta1:float = 0.9
    beta2:float = 0.95
    eps:float = 1e-8
    weight_decay:float = 0.1

@dataclass
class LRSchedulerConfig:
    max_learning_rate:float = 3e-4
    min_learning_rate:float = 3e-5
    warmup_iters:int = 100
    cosine_cycle_iters:int = 10000

@dataclass
class GradientClippingConfig:
    max_l2_norm: float = 1.0
    eps: float = 1e-6

@dataclass 
class DatasetConfig:
    training_set_path:str
    validation_set_path:str = ""
    


@dataclass
class TrainConfig:
    batch_size: int = 128
    max_iters: int = 10000
    seed: RandomSeedConfig = field(default_factory=RandomSeedConfig)
    model: TransformerLMConfig = field(default_factory=TransformerLMConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    scheduler: LRSchedulerConfig = field(default_factory=LRSchedulerConfig)
    grad_clip: GradientClippingConfig = field(default_factory=GradientClippingConfig)