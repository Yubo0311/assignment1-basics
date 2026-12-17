from dataclasses import asdict
from functools import partial
import time
import numpy as np
import torch
import swanlab
from pathlib import Path
from tqdm import trange
from cs336_basics import optim, transformer, data_loader, loss, checkpointing
from cs336_basics.config import load_config, TrainConfig


@torch.no_grad()
def evaluate(model, dataset, batch_size: int, context_length: int, device, eval_batches: int) -> float:
    """Average cross-entropy loss over a few randomly sampled batches from `dataset`."""
    model.eval()
    losses = []
    for _ in range(eval_batches):
        x, y = data_loader.get_batch(dataset, batch_size, context_length, device)
        losses.append(loss.cross_entropy(model.forward(x), y).item())
    model.train()
    return sum(losses) / len(losses)


def train(config_path: str):
    cfg = load_config(config_path, TrainConfig, section="train")

    # set random seed
    if cfg.seed.random_seed is not None:
        np.random.seed(cfg.seed.random_seed)
        torch.manual_seed(cfg.seed.random_seed)

    # get device
    if cfg.device is None:
        torch_device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    else:
        torch_device = torch.device(cfg.device)

    # get dtype
    type_aliases = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    torch_dtype = cfg.dtype and type_aliases.get(cfg.dtype)

    m = cfg.model
    o = cfg.optimizer
    s = cfg.scheduler

    # initialize model, optimizer, lr_scheduler
    model = transformer.Transformer_LM(
        m.vocab_size, m.context_length, m.d_model, m.num_layers, m.num_heads,
        m.d_ff, m.rope_theta, torch_device, torch_dtype,
        use_rmsnorm=m.use_rmsnorm, pre_norm=m.pre_norm,
        use_rope=m.use_rope, use_swiglu=m.use_swiglu,
    )
    model = model.to(device=torch_device, dtype=torch_dtype)
    betas = (o.beta1, o.beta2,)
    optimizer = optim.AdamW(model.parameters(), s.max_learning_rate, betas, o.eps, o.weight_decay)
    lr_scheduler = partial(
        optim.get_lr_cosine_schedule,
        max_learning_rate=s.max_learning_rate,
        min_learning_rate=s.min_learning_rate,
        warmup_iters=s.warmup_iters,
        cosine_cycle_iters=s.cosine_cycle_iters,
    )

    # prepare output directory for checkpoints
    Path(cfg.out_path).parent.mkdir(parents=True, exist_ok=True)

    # optionally init swanlab
    if cfg.use_swanlab:
        swanlab.init(
            project=cfg.swanlab_project,
            experiment_name=cfg.swanlab_experiment_name or None,
            config=asdict(cfg),
            mode=cfg.swanlab_mode,
        )

    # load training and (optional) validation datasets
    dataset = np.load(cfg.dataset.training_set_path, mmap_mode="r")
    val_dataset = (
        np.load(cfg.dataset.validation_set_path, mmap_mode="r")
        if cfg.dataset.validation_set_path
        else None
    )

    # optionally resume from a checkpoint
    start_step = 0
    if cfg.resume_from:
        start_step = checkpointing.load_checkpoint(
            cfg.resume_from, model, optimizer, map_location=torch_device
        )

    # start to train!
    accum = cfg.grad_accum_steps
    if accum < 1 or cfg.batch_size % accum != 0:
        raise ValueError(f"batch_size={cfg.batch_size} must be divisible by grad_accum_steps={accum}")
    micro_bs = cfg.batch_size // accum
    tokens_per_step = cfg.batch_size * m.context_length
    interval_loss = 0.0
    interval_steps = 0
    interval_time = 0.0
    with trange(start_step, cfg.max_iters) as pbar:
        for step in pbar:
            step_start = time.perf_counter()
            optimizer.zero_grad()
            micro_loss = 0.0
            for _ in range(accum):
                input, target = data_loader.get_batch(dataset, micro_bs, m.context_length, torch_device)
                loss_val = loss.cross_entropy(model.forward(input), target)
                (loss_val / accum).backward()
                micro_loss += loss_val.item() / accum
            loss_val = micro_loss
            grad_norm = torch.sqrt(
                sum(p.grad.pow(2).sum() for p in model.parameters() if p.grad is not None)
            ).item()
            optim.gradient_clipping(model.parameters(), cfg.grad_clip.max_l2_norm)
            current_lr = lr_scheduler(step)
            for group in optimizer.param_groups:
                group["alpha"] = current_lr
            optimizer.step()
            step_time = time.perf_counter() - step_start

            interval_loss += loss_val
            interval_steps += 1
            interval_time += step_time

            # print loss
            if (step + 1) % cfg.print_loss_interval == 0:
                avg_loss = interval_loss / interval_steps
                tokens_per_sec = tokens_per_step * interval_steps / interval_time
                tokens_seen = (step + 1) * tokens_per_step
                pbar.set_postfix(
                    loss=f"{avg_loss:.4f}",
                    grad_norm=f"{grad_norm:.2f}",
                    tok_s=f"{tokens_per_sec:.0f}",
                    lr=f"{current_lr:.2e}",
                )
                if cfg.use_swanlab:
                    swanlab.log(
                        {
                            "train/loss": avg_loss,
                            "lr": current_lr,
                            "grad_norm": grad_norm,
                            "tokens/sec": tokens_per_sec,
                            "tokens_seen": tokens_seen,
                        },
                        step=step + 1,
                    )
                interval_loss = 0.0
                interval_steps = 0
                interval_time = 0.0

            # validation loss
            if val_dataset is not None and (step + 1) % cfg.eval_interval == 0:
                val_loss = evaluate(model, val_dataset, micro_bs, m.context_length, torch_device, cfg.eval_batches)
                pbar.set_postfix(loss=f"{loss_val:.4f}", val_loss=f"{val_loss:.4f}", lr=f"{current_lr:.2e}")
                if cfg.use_swanlab:
                    swanlab.log({"val/loss": val_loss}, step=step + 1)

            # checkpointing
            if (step + 1) % cfg.checkpoint_interval == 0:
                checkpointing.save_checkpoint(model, optimizer, step + 1, cfg.out_path)

    if cfg.use_swanlab:
        swanlab.finish()
