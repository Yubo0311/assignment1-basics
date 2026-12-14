import tomllib
from typing import Optional
import fire
from ... import tokenizer
from .config import PreprocessConfig
def preprocess(configpath:str):
    with open(configpath, "rb") as f:
        config = PreprocessConfig(**tomllib.load(f))