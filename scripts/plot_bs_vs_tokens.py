"""Plot the batch-size sweep against `tokens_seen` instead of `step` (no retraining).

All runs processed the same 40.96M tokens but with different batch sizes, so
`step` axes have wildly different scales (bs=1 has 160k steps, bs=128 has 1.25k).
The cloud query API can re-index existing metrics against any logged scalar
column, here `tokens_seen` (logged every print_loss_interval steps).

Usage:
    python scripts/plot_bs_vs_tokens.py                 # fetch + plot
    python scripts/plot_bs_vs_tokens.py --data file.json  # re-plot from cache
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "logs" / "sweep" / "bs_vs_tokens.json"
OUT = ROOT / "output" / "figures" / "bs_sweep_vs_tokens.png"

# label -> swanlab run path (bs-32 == baseline tinystories run)
RUNS = {
    "bs=1": "Yubo0311/cs336_assignment1/cnh376jo",
    "bs=16": "Yubo0311/cs336_assignment1/alq13tks",
    "bs=32 (baseline)": "Yubo0311/cs336_assignment1/hom7wpb8",
    "bs=64": "Yubo0311/cs336_assignment1/ei87g09s",
    "bs=128 (grad accum 4x32)": "Yubo0311/cs336_assignment1/7bkks1cb",
}
KEYS = ["train/loss", "val/loss", "lr", "grad_norm", "tokens/sec"]
X_AXIS = "tokens_seen"


def fetch_all() -> dict:
    from swanlab.api import Api

    api = Api()
    out: dict[str, dict[str, list[list[float]]]] = {}
    for label, path in RUNS.items():
        exp = api.run(path)
        out[label] = {}
        for key in KEYS:
            data = exp.metrics(keys=[key], x_axis=X_AXIS)
            pts = data["list"][0]["metrics"]
            out[label][key] = [[p["index"], p["data"]] for p in pts]
        print(f"{label:28s} train={len(out[label]['train/loss']):5d} val={len(out[label]['val/loss']):3d}")
    return out


def plot(data: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

    for label, series in data.items():
        tr = series.get("train/loss", [])
        va = series.get("val/loss", [])
        if tr:
            x = [p[0] / 1e6 for p in tr]
            y = [p[1] for p in tr]
            axes[0].plot(x, y, label=label, linewidth=1.3, alpha=0.9)
        if va:
            x = [p[0] / 1e6 for p in va]
            y = [p[1] for p in va]
            axes[1].plot(x, y, label=label, linewidth=1.5, marker="o", markersize=3)

    axes[0].set_title("train loss vs tokens seen")
    axes[1].set_title("val loss vs tokens seen")
    for ax in axes:
        ax.set_xlabel("tokens seen (M)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("loss")
    axes[0].legend(fontsize=8)
    fig.suptitle("Batch-size sweep, x-axis = tokens_seen (all runs: 40.96M tokens)")
    fig.tight_layout()
    fig.savefig(OUT, dpi=150)
    print(f"saved {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="", help="plot from cached JSON instead of fetching")
    args = ap.parse_args()

    if args.data:
        data = json.loads(Path(args.data).read_text())
    else:
        data = fetch_all()
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        CACHE.write_text(json.dumps(data))
        print(f"cached {CACHE}")
    plot(data)


if __name__ == "__main__":
    main()
