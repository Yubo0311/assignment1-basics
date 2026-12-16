#!/usr/bin/env bash
# CPU-only OWT data prep: 32k BPE tokenizer + preprocess (train/valid -> .npy).
# Runs on CPU, so it can go in parallel with GPU training.
set -euo pipefail
cd "$(dirname "$0")/.."

LOG=logs/sweep/owt_data.log
mkdir -p logs/sweep
PY=.venv/bin/python

{
  echo "[$(date -Is)] start: train_tokenizer (owt, vocab 32000)"
  $PY -m cs336_basics.cli train_tokenizer --config config/owt.toml
  echo "[$(date -Is)] done: train_tokenizer"
  echo "[$(date -Is)] start: preprocess (owt train+valid)"
  $PY -m cs336_basics.cli preprocess --config config/owt.toml
  echo "[$(date -Is)] done: owt data ready"
} >> "$LOG" 2>&1
