import wandb
import numpy as np
import yaml
import os
from typing import BinaryIO, IO, Literal, Optional
import cs336_basics
from functools import partial
import torch
import logging
from tqdm import trange
from cs336_basics.typing import DtypeString, DeviceString
from cs336_basics import optim, transformer, data_loader, loss, checkpointing, config


def load_dataset(config.)

def train(
           vocab_size: int,
            context_length: int,
            d_model: int,
            num_layers: int,
            num_heads: int,
            d_ff: int,
            rope_theta: float,
            beta1:float,
            beta2:float,
            eps:float,
            weight_decay:float,
            max_learning_rate: float,
            min_learning_rate: float,
            warmup_iters: int,
            cosine_cycle_iters: int,
            training_set_path: str,
            batch_size:int,
            max_l2_norm:float,
            out_path: str,
            random_seed:Optional[int] = None,
            max_steps:int=5000,
            checkpoint_interval:int=1000,
            print_loss_interval:int=50,
            device:Optional[DeviceString]=None,
            dtype:Optional[DtypeString]=None,
):
    # set random seed
    np.random.seed(random_seed)
    
    # get device
    if device is None:
        torch_device = torch.device(
        "cuda" if torch.cuda.is_available() 
        else "mps" if torch.backends.mps.is_available() 
        else "cpu"
        )
        torch_device = torch.device(torch_device)
    else:
        torch_device = torch.device(device)

    # get dtype
    type_aliases = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    torch_dtype = dtype and type_aliases.get(dtype) 

    # initialize model, optimizer, lr_scheduler
    model = transformer.Transformer_LM(vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta, torch_device, torch_dtype)
    betas = (beta1, beta2,)
    lr = max_learning_rate
    optimizer = optim.AdamW(model.parameters(), lr, betas, eps, weight_decay)
    lr_scheduler_kwargs = {
        "max_learning_rate":max_learning_rate,
        "min_learning_rate":min_learning_rate,
        "warmup_iters":warmup_iters,
        "cosine_cycle_iters":cosine_cycle_iters,
    }
    lr_scheduler = partial(optim.get_lr_cosine_schedule, **lr_scheduler_kwargs)

    # start to train!
    dataset =  np.load(training_set_path, mmap_mode="r")
    with trange(max_steps) as pbar:
        for step in pbar:
            optimizer.zero_grad()
            input, target = data_loader.get_batch(dataset, batch_size, context_length, torch_device)
            loss_val = loss.cross_entropy(model.forward(input), target)
            loss_val.backward()
            optim.gradient_clipping(model.parameters(), max_l2_norm )    
            current_lr = lr_scheduler(step)
            for group in optimizer.param_groups:
                group["alpha"] = current_lr
            optimizer.step()
            # print loss
            if(step+1)%print_loss_interval==0:
                pbar.set_postfix(loss=f"{loss_val.item():.4f}", lr=f"{current_lr:.2e}")

            # checkpointing
            if (step+1)%checkpoint_interval==0:
                checkpointing.save_checkpoint(model, optimizer, step+1, out_path)

