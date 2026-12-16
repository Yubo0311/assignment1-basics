"""Command-line entry points for the tokenizer / preprocess / train pipeline.

Usage:
    python -m cs336_basics.cli train_tokenizer --config config/dry.toml
    python -m cs336_basics.cli preprocess --config config/dry.toml
    python -m cs336_basics.cli train --config config/dry.toml
"""

import logging

import fire

from cs336_basics.pipeline import preprocess as _preprocess
from cs336_basics.pipeline import train_tokenizer as _train_tokenizer
from cs336_basics.train import train as _train


def _configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def train_tokenizer(config: str) -> None:
    _configure_logging()
    _train_tokenizer(config)


def preprocess(config: str) -> None:
    _configure_logging()
    _preprocess(config)


def train(config: str) -> None:
    _configure_logging()
    _train(config)


def main() -> None:
    fire.Fire(
        {
            "train_tokenizer": train_tokenizer,
            "preprocess": preprocess,
            "train": train,
        }
    )


if __name__ == "__main__":
    main()
