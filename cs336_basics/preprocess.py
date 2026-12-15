import tomllib
from typing import Optional
import fire
from cs336_basics.tokenizer import train_bpe, Tokenizer, SPECIAL_TOKENS
from cs336_basics.config import PreprocessConfig
import logging
logger = logging.getLogger(__name__)
def preprocess(configpath:str):
    with open(configpath, "rb") as f:
        config = PreprocessConfig(**tomllib.load(f))
        vocab, merges = train_bpe(**vars(config),special_tokens=SPECIAL_TOKENS)
        special_tokens_str = [special_token.decode("utf-8") for special_token in SPECIAL_TOKENS]
        tokenizer = Tokenizer(vocab, merges, special_tokens_str)
