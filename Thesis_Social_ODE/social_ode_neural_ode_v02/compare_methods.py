"""Runs direct and adjoint from the same seed and prints a small comparison."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=220)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    metrics = {}
    for method in ("direct", "adjoint"):
        out = root / "results" / method
        cmd = [sys.executable, str(root / "neural_ode_demo.py"),
               "--gradient", method, "--epochs", str(args.epochs),
               "--seed", str(args.seed), "--device", args.device,
               "--output", str(out)]
        print(f"\n*** Running {method} ***", flush=True)
        subprocess.run(cmd, check=True)
        metrics[method] = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    print("\nMETHOD COMPARISON (same seed/config; separate training runs)")
    print(f"{'Method':<10} {'Time(s)':>12} {'Train MSE':>14} {'Future ADE':>14} {'GPU MB':>10}")
    for method in ("direct", "adjoint"):
        m = metrics[method]
        gpu = "N/A (CPU)" if m["peak_gpu_memory_mb"] is None else f'{m["peak_gpu_memory_mb"]:.1f}'
        print(f'{method:<10} {m["training_seconds"]:>12.2f} '
              f'{m["final_train_mse"]:>14.6f} '
              f'{m["heldout_ade_extrapolation"]:>14.5f} {gpu:>10}')
    print("Results: results/direct and results/adjoint")
    print("Note: time/memory comparison depends on hardware, solver and settings.")


if __name__ == "__main__":
    main()
