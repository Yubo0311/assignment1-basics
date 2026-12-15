"""Glue code: turn a TOML config file into tokenizer training and data preprocessing runs."""

import logging
import pickle
from pathlib import Path

import numpy as np

from cs336_basics.config import PreprocessConfig, TrainTokenizerConfig, load_config
from cs336_basics.tokenizer import SPECIAL_TOKENS, Tokenizer, train_bpe

logger = logging.getLogger(__name__)


def save_tokenizer(
    path: str | Path,
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
) -> None:
    """Pickle a trained tokenizer (vocab + merges + special tokens) to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    special_tokens = [tok.decode("utf-8") for tok in SPECIAL_TOKENS]
    with open(path, "wb") as f:
        pickle.dump({"vocab": vocab, "merges": merges, "special_tokens": special_tokens}, f)


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Rebuild a Tokenizer from a pickle written by ``save_tokenizer``."""
    with open(path, "rb") as f:
        state = pickle.load(f)
    return Tokenizer(state["vocab"], state["merges"], state["special_tokens"])


def train_tokenizer(config_path: str) -> None:
    cfg = load_config(config_path, TrainTokenizerConfig, section="train_tokenizer")
    vocab, merges = train_bpe(cfg.file_path, cfg.vocab_size, special_tokens=SPECIAL_TOKENS)
    save_tokenizer(cfg.save_model_path, vocab, merges)
    logger.info(
        "saved tokenizer to %s (vocab=%d, merges=%d)",
        cfg.save_model_path,
        len(vocab),
        len(merges),
    )


def preprocess(config_path: str) -> None:
    cfg = load_config(config_path, PreprocessConfig, section="preprocess")
    tokenizer = load_tokenizer(cfg.tokenizer_path)

    out_path = Path(cfg.save_data_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    token_ids: list[int] = []
    with open(cfg.dataset_path, "r", encoding="utf-8") as f:
        for line in f:
            token_ids.extend(tokenizer.encode(line))

    arr = np.array(token_ids, dtype=np.uint16)
    np.save(out_path, arr)
    logger.info("saved %d tokens to %s", len(arr), out_path)
