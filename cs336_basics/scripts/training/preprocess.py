import tomllib
from typing import Optional
import fire
from ...tokenizer import train_bpe
from .config import PreprocessConfig
import logging
def preprocess(configpath:str):
    with open(configpath, "rb") as f:
        config = PreprocessConfig(**tomllib.load(f))
        train_bpe(config.text_path, config.vocab_size)