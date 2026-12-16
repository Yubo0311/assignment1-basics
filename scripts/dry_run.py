"""Dry-run entry point: tokenizer -> preprocess -> train on config/dry.toml.

Usage:
    python scripts/dry_run.py [all|tokenizer|preprocess|train]
"""

import sys

from cs336_basics.pipeline import train_tokenizer, preprocess
from cs336_basics.train import train

CONFIG = "config/dry.toml"


def main(stage: str = "all"):
    if stage in ("all", "tokenizer"):
        train_tokenizer(CONFIG)
    if stage in ("all", "preprocess"):
        preprocess(CONFIG)
    if stage in ("all", "train"):
        train(CONFIG)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
