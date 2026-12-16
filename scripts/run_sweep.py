"""Sequential sweep runner for the CS336 A1 experiments.

Runs every experiment config in order, skipping runs whose checkpoint already
exists, writing one log per run and a machine-readable summary.

Usage (from repo root):
    python scripts/run_sweep.py --dry-run          # print plan + ETA only
    python scripts/run_sweep.py                    # run everything remaining
    python scripts/run_sweep.py --groups ablations,lr
    python scripts/run_sweep.py --exclude owt,bs_1 # skip expensive ones
    python scripts/run_sweep.py --force bs_32      # rerun specific configs
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cs336_basics.config import TrainConfig, load_config  # noqa: E402

LOG_DIR = ROOT / "logs" / "sweep"
SUMMARY_TSV = LOG_DIR / "summary.tsv"

# Measured on this machine: baseline tiny (fp32, bs=32, ctx=256) = 0.173 s/step
# = 5.14e12 achieved FLOPs/s.  Used only for the ETA estimate.
MEASURED_FLOPS_PER_SEC = 5.14e12
# bs=1: tiny matmuls -> per-step kernel/python overhead dominates. Rough factor.
BS1_SLOWDOWN = 4.0

# (group, name, config path, note)
EXPERIMENTS: list[tuple[str, str, str, str]] = [
    ("baseline", "tinystories", "config/tinystories.toml", "base 3e-4, 40.96M tok"),
    ("ablations", "ablation_silu", "config/experiments/ablation_silu.toml", "SwiGLU -> SiLU FFN (d_ff=2048)"),
    ("ablations", "ablation_nope", "config/experiments/ablation_nope.toml", "RoPE -> NoPE"),
    ("ablations", "ablation_post_norm", "config/experiments/ablation_post_norm.toml", "pre-norm -> post-norm"),
    ("ablations", "ablation_no_rmsnorm", "config/experiments/ablation_no_rmsnorm.toml", "remove RMSNorm"),
    ("lr", "lr_1e-4", "config/experiments/lr_1e-4.toml", "lr sweep"),
    ("lr", "lr_3e-4", "config/experiments/lr_3e-4.toml", "lr sweep (= baseline)"),
    ("lr", "lr_1e-3", "config/experiments/lr_1e-3.toml", "lr sweep"),
    ("lr", "lr_3e-3", "config/experiments/lr_3e-3.toml", "lr sweep"),
    ("lr", "lr_1e-2", "config/experiments/lr_1e-2.toml", "lr sweep (expect divergence)"),
    ("bs", "bs_16", "config/experiments/bs_16.toml", "bs sweep, same 40.96M tokens"),
    ("bs", "bs_32", "config/experiments/bs_32.toml", "bs sweep (= baseline)"),
    ("bs", "bs_64", "config/experiments/bs_64.toml", "bs sweep, same 40.96M tokens"),
    ("bs", "bs_128", "config/experiments/bs_128.toml", "bs sweep, same 40.96M tokens"),
    ("bs", "bs_1", "config/experiments/bs_1.toml", "bs sweep, 160k steps (slow)"),
    ("owt", "owt", "config/owt.toml", "main experiment on OWT (32k vocab)"),
]


@dataclass
class Run:
    group: str
    name: str
    config: str
    note: str
    cfg: TrainConfig
    out_path: Path
    tokens: float
    est_seconds: float

    def missing_inputs(self) -> list[str]:
        """Input files this run needs that do not exist yet (e.g. owt .npy)."""
        missing = []
        for p in (self.cfg.dataset.training_set_path, self.cfg.dataset.validation_set_path):
            if not p:
                continue
            full = Path(p) if Path(p).is_absolute() else ROOT / p
            if not full.exists():
                missing.append(str(p))
        return missing

    @property
    def done(self) -> bool:
        return self.out_path.exists()


def flops_per_token(cfg: TrainConfig) -> float:
    """~6 * N_matmul (fwd+bwd) + attention score/AV term, per token."""
    m = cfg.model
    d, d_ff, n_layers = m.d_model, m.d_ff, m.num_layers
    ffn = (3 if m.use_swiglu else 2) * d * d_ff
    layer_mm = 4 * d * d + ffn
    n_mm = n_layers * layer_mm + d * m.vocab_size
    attn = 6 * n_layers * m.context_length * d
    return 6.0 * n_mm + attn


def build_runs() -> list[Run]:
    runs = []
    for group, name, config, note in EXPERIMENTS:
        cfg = load_config(ROOT / config, TrainConfig, section="train")
        out_path = Path(cfg.out_path)
        if not out_path.is_absolute():
            out_path = ROOT / out_path
        tokens = cfg.batch_size * cfg.model.context_length * cfg.max_iters
        est = tokens * flops_per_token(cfg) / MEASURED_FLOPS_PER_SEC
        if cfg.batch_size == 1:
            est *= BS1_SLOWDOWN
        runs.append(Run(group, name, config, note, cfg, out_path, tokens, est))
    return runs


def fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def print_plan(runs: list[Run], force: set[str]) -> float:
    print(f"{'group':10s} {'name':22s} {'bs':>4s} {'iters':>7s} {'tokens':>9s} "
          f"{'est':>8s}  {'state':8s} note")
    print("-" * 110)
    total = 0.0
    for r in runs:
        if r.name in force or not r.done:
            state = "RUN"
            total += r.est_seconds
        else:
            state = "skip(ckpt)"
        print(f"{r.group:10s} {r.name:22s} {r.cfg.batch_size:4d} {r.cfg.max_iters:7d} "
              f"{r.tokens / 1e6:8.2f}M {fmt_duration(r.est_seconds):>8s}  {state:8s} {r.note}")
    print("-" * 110)
    print(f"planned wall time (sequential, est): {fmt_duration(total)}")
    return total


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="only print the plan")
    ap.add_argument("--groups", default="", help="comma separated groups to include (default: all)")
    ap.add_argument("--exclude", default="", help="comma separated experiment names to skip")
    ap.add_argument("--force", default="", help="comma separated experiment names to rerun even if ckpt exists")
    ap.add_argument("--stop-on-fail", action="store_true")
    args = ap.parse_args()

    groups = {g.strip() for g in args.groups.split(",") if g.strip()}
    exclude = {n.strip() for n in args.exclude.split(",") if n.strip()}
    force = {n.strip() for n in args.force.split(",") if n.strip()}

    runs = build_runs()
    if groups:
        runs = [r for r in runs if r.group in groups]
    runs = [r for r in runs if r.name not in exclude]
    runs = [r for r in runs if r.name in force or not r.done]

    print_plan(runs, force)
    if args.dry_run or not runs:
        return 0

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if not SUMMARY_TSV.exists():
        SUMMARY_TSV.write_text("name\tgroup\tstart\tend\tduration_s\texit_code\tnan\tconfig\n")

    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")

    t_all = time.time()
    for r in runs:
        missing = r.missing_inputs()
        if missing:
            print(f"[skip] {r.name}: missing input data {missing} "
                  f"(run scripts/run_owt_data.sh first)", flush=True)
            continue
        log_path = LOG_DIR / f"{r.name}.log"
        start = dt.datetime.now().isoformat(timespec="seconds")
        t0 = time.time()
        print(f"\n[run] {r.name} ({r.config}) -> {log_path}", flush=True)
        with open(log_path, "w") as log_f:
            proc = subprocess.run(
                [sys.executable, "-m", "cs336_basics.cli", "train", "--config", r.config],
                cwd=ROOT, stdout=log_f, stderr=subprocess.STDOUT, env=env,
            )
        duration = time.time() - t0
        end = dt.datetime.now().isoformat(timespec="seconds")
        log_text = log_path.read_text(errors="replace").lower()
        has_nan = "nan" in log_text
        code = proc.returncode
        with open(SUMMARY_TSV, "a") as f:
            f.write(f"{r.name}\t{r.group}\t{start}\t{end}\t{duration:.1f}\t{code}\t{has_nan}\t{r.config}\n")
        status = "ok" if code == 0 else f"FAILED(code={code})"
        note = " [nan detected]" if has_nan else ""
        print(f"[done] {r.name}: {status} in {fmt_duration(duration)}{note} "
              f"(est was {fmt_duration(r.est_seconds)}) elapsed total {fmt_duration(time.time() - t_all)}",
              flush=True)
        if code != 0 and args.stop_on_fail:
            print("stopping on first failure (--stop-on-fail)")
            return code

    print(f"\nall done in {fmt_duration(time.time() - t_all)}; summary -> {SUMMARY_TSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
