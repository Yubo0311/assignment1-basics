"""Glue code: turn a TOML config file into tokenizer training and data preprocessing runs."""

import logging
import pickle
from array import array
from dataclasses import asdict
from pathlib import Path

import numpy as np
import swanlab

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

    progress_callback = None
    if cfg.use_swanlab:
        swanlab.init(
            project=cfg.swanlab_project,
            experiment_name=cfg.swanlab_experiment_name or None,
            config=asdict(cfg),
            mode=cfg.swanlab_mode,
        )

        def progress_callback(merges_done: int, total_merges: int) -> None:
            logger.info("tokenizer merges: %d/%d", merges_done, total_merges)
            swanlab.log({"tokenizer/merges": merges_done}, step=merges_done)

    vocab, merges = train_bpe(
        cfg.file_path, cfg.vocab_size, special_tokens=SPECIAL_TOKENS, progress_callback=progress_callback
    )
    save_tokenizer(cfg.save_model_path, vocab, merges)
    logger.info(
        "saved tokenizer to %s (vocab=%d, merges=%d)",
        cfg.save_model_path,
        len(vocab),
        len(merges),
    )
    if cfg.use_swanlab:
        swanlab.finish()


def _encode_and_save(
    tokenizer: Tokenizer,
    dataset_path: str,
    save_path: str | Path,
    progress_callback=None,
    log_every: int = 10000,
) -> None:
    """Encode a text file line by line into a uint16 .npy array.

    If progress_callback is given, it is called every `log_every` lines with
    (lines_done, tokens_done).
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    token_ids = array("H")
    with open(dataset_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            token_ids.extend(tokenizer.encode(line))
            if progress_callback is not None and line_no % log_every == 0:
                progress_callback(line_no, len(token_ids))
    arr = np.frombuffer(token_ids, dtype=np.uint16)
    np.save(save_path, arr)
    logger.info("saved %d tokens to %s", len(arr), save_path)


def preprocess(config_path: str) -> None:
    cfg = load_config(config_path, PreprocessConfig, section="preprocess")
    tokenizer = load_tokenizer(cfg.tokenizer_path)

    if cfg.use_swanlab:
        swanlab.init(
            project=cfg.swanlab_project,
            experiment_name=cfg.swanlab_experiment_name or None,
            config=asdict(cfg),
            mode=cfg.swanlab_mode,
        )

    def run(dataset_path: str, save_path: str) -> None:
        stem = Path(save_path).stem
        progress_callback = None
        if cfg.use_swanlab:
            metric = f"preprocess/{stem}_tokens"

            def progress_callback(lines_done: int, tokens_done: int) -> None:
                logger.info("preprocess %s: %d lines, %d tokens", stem, lines_done, tokens_done)
                swanlab.log({metric: tokens_done}, step=lines_done)

        _encode_and_save(tokenizer, dataset_path, save_path, progress_callback=progress_callback)

    run(cfg.dataset_path, cfg.save_data_path)
    if cfg.validation_dataset_path:
        run(cfg.validation_dataset_path, cfg.validation_save_data_path)

    if cfg.use_swanlab:
        swanlab.finish()
