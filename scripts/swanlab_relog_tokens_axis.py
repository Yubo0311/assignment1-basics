"""Re-upload the batch-size sweep metrics with a custom SwanLab x-axis (tokens_seen).

Why: SwanLab binds a chart's x-axis at *logging* time via `define_metric(...,
x_axis=...)`, and the binding is project-wide & first-definition-effective, so the
existing runs (logged on `step`) cannot be switched to a tokens axis afterwards.
This script replays the already-recorded metric series (no retraining) into a new
project, where every chart is bound to `tokens_seen`.

Data source: logs/sweep/bs_vs_tokens.json (produced by scripts/plot_bs_vs_tokens.py).

Usage:
    python scripts/swanlab_relog_tokens_axis.py --dry-run
    python scripts/swanlab_relog_tokens_axis.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import swanlab

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "logs" / "sweep" / "bs_vs_tokens.json"
PROJECT = "cs336_assignment1_tokens"
KEYS = ["train/loss", "val/loss", "lr", "grad_norm", "tokens/sec"]
X_AXIS = "tokens_seen"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--project", default=PROJECT)
    args = ap.parse_args()

    data = json.loads(CACHE.read_text())
    for label, series in data.items():
        rows: dict[float, dict[str, float]] = {}
        for key, pts in series.items():
            for x, v in pts:
                rows.setdefault(x, {})[key] = v
        xs = sorted(rows)
        print(f"{label:28s} -> {len(xs):5d} points (x: {xs[0]:.0f} .. {xs[-1]:.0f})")
        if args.dry_run:
            continue

        swanlab.init(
            project=args.project,
            experiment_name=label,
            config={"reconstructed_from": "logs/sweep/bs_vs_tokens.json", "x_axis": X_AXIS},
            mode="cloud",
        )
        for key in KEYS:
            swanlab.define_metric(key, x_axis=X_AXIS)
        for x in xs:
            rec = {"tokens_seen": x}
            rec.update(rows[x])
            swanlab.log(rec)
        swanlab.finish()


if __name__ == "__main__":
    main()
