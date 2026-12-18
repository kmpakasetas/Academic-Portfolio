"""Train/validation/test diagnostic for v03-social versus v04-full.

Source models and synthetic generator are copied UNMODIFIED from the controlled
v0.4.1 benchmark. All training seeds share EXACTLY the same fixed dataset.
Test is evaluated once per run, after the best validation ADE checkpoint is chosen.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from controlled_models import make_model, parameter_count, VARIANTS
from social_model_v03 import rk4_fixed
from synthetic_data import GroundTruthField, sample_scenes
from complex_synthetic_data import generate_dataset, ALL_MOTIONS

MODELS = tuple(VARIANTS)
HISTORY_COUNT = 6  # 0, 0.4, ... 2.0 s


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Seven unchanged Social ODE variants on more complex motion and more agents")
    p.add_argument("--epochs", type=int, default=180)
    p.add_argument("--seeds", type=str, default="42,43,44", help="Training random seeds only")
    p.add_argument("--data-seed", type=int, default=20261127, help="One common synthetic dataset for every training seed")
    p.add_argument("--models", type=str, default=",".join(MODELS))
    p.add_argument("--motion", choices=ALL_MOTIONS, default="baseline")
    p.add_argument("--density-mode", choices=("fixed-area", "fixed-density"), default="fixed-area")
    p.add_argument("--train-scenes", type=int, default=48)
    p.add_argument("--val-scenes", type=int, default=12)
    p.add_argument("--test-scenes", type=int, default=12)
    p.add_argument("--agents", type=int, default=3)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--step", type=float, default=0.2)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--latent", type=int, default=16)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--kl-weight", type=float, default=0.001)
    p.add_argument("--gradient", choices=("direct", "adjoint"), default="direct")
    p.add_argument("--patience", type=int, default=0, help="Stop after N epochs without val ADE improvement; 0 disables early stopping (recommended for diagnosis)")
    p.add_argument("--min-delta", type=float, default=0.0, help="Required reduction in validation ADE to count as improvement")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--output", type=Path, default=Path("results_complex"))
    p.add_argument("--no-show-plots", action="store_true", help="Save validation curves without opening Matplotlib windows")
    return p.parse_args(argv)


def validate_args(a):
    models = [x.strip() for x in a.models.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in a.seeds.split(",") if x.strip()]
    if not models or not seeds or len(set(models)) != len(models) or len(set(seeds)) != len(seeds):
        raise ValueError("Models/seeds must be nonempty and unique")
    if any(m not in MODELS for m in models):
        raise ValueError("Unknown variant: " + str([m for m in models if m not in MODELS]))
    if min(a.epochs, a.train_scenes, a.val_scenes, a.test_scenes, a.agents, a.threads) < 1:
        raise ValueError("All counts must be positive")
    if a.agents < 2 or a.lr <= 0 or a.step <= 0 or a.width < 4 or a.latent < 2 or a.heads < 1 or a.width % a.heads:
        raise ValueError("Invalid architecture or optimizer configuration")
    if not math.isclose(.4 / a.step, round(.4 / a.step), abs_tol=1e-7):
        raise ValueError("--step must divide 0.4 exactly")
    if a.kl_weight < 0 or a.patience < 0 or a.min_delta < 0:
        raise ValueError("KL weight, patience and min_delta must be nonnegative")
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no CUDA-enabled PyTorch/GPU was detected")
    return models, seeds


def seed_training(seed: int, device: torch.device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def fixed_dataset(a, device: torch.device):
    """One fixed, disjoint train/val/test set per (motion, N, data seed).

    This is generated ONCE and reused by all seven models and all training seeds.
    The baseline generator uses the exact previous first-order field.
    """
    times = torch.linspace(0, 4, 11, device=device)
    total = a.train_scenes + a.val_scenes + a.test_scenes
    with torch.no_grad():
        trajectories = generate_dataset(
            motion=a.motion, count=total, n_agents=a.agents,
            seed=a.data_seed, times=times, step=a.step, device=device,
            density_mode=a.density_mode,
        )
    n, v = a.train_scenes, a.val_scenes
    splits = {
        "train": trajectories[:, :n].contiguous(),
        "val": trajectories[:, n:n+v].contiguous(),
        "test": trajectories[:, n+v:].contiguous(),
    }
    if any(s.shape != (11, k, a.agents, 2)
           for s, k in zip(splits.values(), (n, v, a.test_scenes))):
        raise RuntimeError("Unexpected scene shape")
    for name, split in splits.items():
        if not torch.isfinite(split).all():
            raise RuntimeError(f"Non-finite {name} trajectories")
    checksums = {
        name: hashlib.sha256(data.detach().cpu().numpy().tobytes()).hexdigest()
        for name, data in splits.items()
    }
    return splits, times[HISTORY_COUNT - 1:], checksums


def predict_stats(model, trajectories, times, a):
    """Deterministic posterior-mean eval, identical for train/val/test."""
    history = trajectories[:HISTORY_COUNT]
    true = trajectories[HISTORY_COUNT-1:]
    predicted, _kl, _ = model(history, times, step=a.step, gradient="direct", sample=False)
    if predicted.shape != true.shape:
        raise RuntimeError(f"Shape mismatch predicted={predicted.shape}, true={true.shape}")
    error = predicted[1:] - true[1:]  # exclude known anchor (2.0 s)
    mse = error.square().mean()
    distances = torch.linalg.vector_norm(error, dim=-1)
    ade = distances.mean()
    fde = distances[-1].mean()
    return {"future_mse": float(mse), "ade": float(ade), "fde": float(fde)}


def save_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def train_one(a, name, seed, splits, times, device, outdir, checksum):
    seed_training(seed, device)
    model = make_model(name, width=a.width, latent=a.latent, heads=a.heads).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a.lr)
    run_path = outdir / name / f"seed_{seed}"
    run_path.mkdir(parents=True, exist_ok=True)
    n_params = parameter_count(model)
    history = splits["train"][:HISTORY_COUNT]
    target = splits["train"][HISTORY_COUNT-1:]

    best_val_ade = math.inf
    best_epoch = None
    best_val = None
    best_path = run_path / "best_model.pt"
    no_improve = 0
    logs = []
    started = time.perf_counter()
    for epoch in range(1, a.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        predictions, kl, _ = model(history, times, step=a.step, gradient=a.gradient, sample=True)
        mse_stochastic = (predictions[1:] - target[1:]).square().mean()
        objective = mse_stochastic + (a.kl_weight * kl if name.startswith("v04-") else 0.0)
        if not torch.isfinite(objective):
            raise RuntimeError(f"Non-finite objective ({name}, seed={seed}, epoch={epoch})")
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            train_eval = predict_stats(model, splits["train"], times, a)
            val_eval = predict_stats(model, splits["val"], times, a)
        record = {
            "epoch": epoch,
            "train_objective": float(objective.detach()),
            "train_stochastic_future_mse": float(mse_stochastic.detach()),
            "vae_kl": float(kl.detach()),
            "train_future_mse": train_eval["future_mse"],
            "val_future_mse": val_eval["future_mse"],
            "train_ade": train_eval["ade"],
            "val_ade": val_eval["ade"],
            "train_fde": train_eval["fde"],
            "val_fde": val_eval["fde"],
        }
        logs.append(record)

        # Save *best on validation only*. Test is intentionally not accessed here.
        if val_eval["ade"] < best_val_ade - a.min_delta:
            best_val_ade = val_eval["ade"]
            best_epoch = epoch
            best_val = dict(val_eval)
            no_improve = 0
            torch.save({"model_name": name, "seed": seed, "best_epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "hyperparameters": {"width": a.width, "latent": a.latent, "heads": a.heads},
                        "data_checksums": checksum}, best_path)
        else:
            no_improve += 1

        if epoch == 1 or epoch == a.epochs or epoch % max(1, a.epochs // 10) == 0:
            print(f"{name:<12} seed={seed:<4} epoch={epoch:>3}/{a.epochs} "
                  f"trainMSE={record['train_future_mse']:.5f} valMSE={record['val_future_mse']:.5f} "
                  f"valADE={record['val_ade']:.5f} bestEpoch={best_epoch}", flush=True)
        if a.patience and no_improve >= a.patience:
            print(f"Early stopping: {name}, seed={seed}, epoch={epoch}; best epoch={best_epoch}", flush=True)
            break

    # Restore best checkpoint BEFORE accessing test for the first and only time.
    best_weights = torch.load(best_path, map_location=device, weights_only=True)
    model.load_state_dict(best_weights["model_state_dict"])
    model.eval()
    with torch.no_grad():
        final_train = predict_stats(model, splits["train"], times, a)
        final_val = predict_stats(model, splits["val"], times, a)
        final_test = predict_stats(model, splits["test"], times, a)
    elapsed = time.perf_counter() - started

    save_csv(run_path / "learning_curves.csv", list(logs[0].keys()), logs)
    result = {"model": name, "seed": seed, "parameters": n_params,
              "epochs_run": len(logs), "best_epoch": best_epoch,
              "best_train_mse": final_train["future_mse"],
              "best_val_mse": final_val["future_mse"],
              "best_val_ade": final_val["ade"], "best_val_fde": final_val["fde"],
              "test_mse": final_test["future_mse"],
              "test_ade": final_test["ade"], "test_fde": final_test["fde"],
              "train_seconds": elapsed, "dataset_sha256": checksum["train"]}
    (run_path / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f">>> BEST {name} seed={seed}: at epoch {best_epoch}/{len(logs)} "
          f"validation ADE={best_val_ade:.5f}; final TEST ADE={final_test['ade']:.5f}, "
          f"FDE={final_test['fde']:.5f}", flush=True)
    make_curves(logs, name, seed, run_path / "validation_curves.png")
    return result


def make_curves(logs, name, seed, path):
    import matplotlib.pyplot as plt
    steps = [r["epoch"] for r in logs]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, tr, va, title in zip(
        axes,
        ("train_future_mse", "train_ade", "train_fde"),
        ("val_future_mse", "val_ade", "val_fde"),
        ("Future MSE", "ADE", "FDE"),
    ):
        ax.plot(steps, [r[tr] for r in logs], label="Training", linewidth=1.7)
        ax.plot(steps, [r[va] for r in logs], label="Validation", linewidth=1.7)
        ax.set(title=title, xlabel="Epoch", ylabel=f"{title} (lower is better)")
        ax.grid(alpha=.25)
        ax.legend()
    best = min(logs, key=lambda r: r["val_ade"])
    for ax in axes:
        ax.axvline(best["epoch"], linestyle="--", linewidth=1.2,
                   color="grey", alpha=.8, label="Best validation ADE epoch")
    fig.suptitle(f"{name}  |  training seed {seed}  |  fixed dataset  |  best val epoch {best['epoch']}")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def make_summary(rows, outdir):
    if not rows:
        return
    fields = list(rows[0].keys())
    save_csv(outdir / "run_results.csv", fields, rows)
    metrics = []
    for model in MODELS:
        subset = [r for r in rows if r["model"] == model]
        if not subset:
            continue
        entry = {"model": model, "n_seeds": len(subset),
                 "mean_best_epoch": float(np.mean([x["best_epoch"] for x in subset]))}
        for key in ("best_train_mse", "best_val_mse", "best_val_ade", "best_val_fde",
                    "test_mse", "test_ade", "test_fde"):
            vals = np.array([r[key] for r in subset])
            entry[key + "_mean"] = float(vals.mean())
            entry[key + "_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else float("nan")
        metrics.append(entry)
    save_csv(outdir / "summary.csv", list(metrics[0]), metrics)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    for ax, key, title in zip(axes, ("test_ade", "test_fde"), ("Final test ADE", "Final test FDE")):
        means = [x[key + "_mean"] for x in metrics]
        errs = [0 if math.isnan(x[key + "_std"]) else x[key + "_std"] for x in metrics]
        ax.bar(range(len(metrics)), means, yerr=errs, capsize=5)
        ax.set_xticks(range(len(metrics)))
        ax.set_xticklabels([x["model"] for x in metrics], rotation=36, ha="right", fontsize=8)
        ax.set(title=title, ylabel="Synthetic coordinate units (lower is better)")
        ax.grid(alpha=.2, axis="y")
    fig.suptitle("Fixed train/val/test split — best validation epoch, test evaluated once")
    fig.tight_layout()
    fig.savefig(outdir / "test_comparison.png", dpi=160)
    plt.close(fig)

    print("\nFINAL RESULTS (best checkpoint chosen on VALIDATION only):")
    for m in metrics:
        print(f"{m['model']:<12} test ADE={m['test_ade_mean']:.5f} +/- {m['test_ade_std']:.5f} "
              f"test FDE={m['test_fde_mean']:.5f} +/- {m['test_fde_std']:.5f} "
              f"mean best epoch={m['mean_best_epoch']:.1f}")


def main(argv=None):
    a = parse_args(argv)
    models, seeds = validate_args(a)
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    outdir = a.output
    outdir.mkdir(parents=True, exist_ok=True)
    splits, times, checksum = fixed_dataset(a, device)
    # Save the actual dataset so no one needs to infer it from seeds alone.
    np.savez_compressed(outdir / "fixed_splits.npz", **{k: v.cpu().numpy() for k, v in splits.items()})
    config = dict(vars(a))
    config["output"] = str(outdir)
    config["dataset_checksums_sha256"] = checksum
    config["history_times_s"] = [0, .4, .8, 1.2, 1.6, 2.0]
    config["future_times_s"] = [2.4, 2.8, 3.2, 3.6, 4.0]
    config["notes"] = [
        "Models copied UNMODIFIED from the controlled v0.4.1 benchmark / validation_v02",
        "Motion generator baseline uses prior dynamics; turning/accelerating/mixed are NEW second-order dynamics",
        "The network parameter count is constant across agent counts for each model",
        "Same fixed train/validation/test scenes for all 7 architectures and all training seeds within a condition",
        "Train/validation curves evaluated deterministically after each optimizer step",
        "V03: future MSE; ALL V04 variants: future MSE + KL; comparison not a causal architecture-only test",
        "Selection by validation ADE only; test used once after checkpoint selection",
        "These are 2D synthetic dynamics, NOT real highD/inD/rounD",
    ]
    (outdir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"FIXED DATASET motion={a.motion} density={a.density_mode}: seed={a.data_seed}, train={a.train_scenes}, val={a.val_scenes}, "
          f"test={a.test_scenes}, n_agents={a.agents}", flush=True)
    print(f"Train split checksum sha256={checksum['train'][:16]} (same for EVERY training seed)")
    print(f"Running: {models} x training seeds {seeds}; epochs={a.epochs}; patience={a.patience}", flush=True)
    results = []
    for seed in seeds:
        for name in models:
            result = train_one(a, name, seed, splits, times, device, outdir, checksum)
            results.append(result)
            save_csv(outdir / "partial_results.csv", list(results[0]), results)
    make_summary(results, outdir)
    # Original plotting utility only supports v03-social and v04-full.
    # The seven-model grid plot is generated by run_grid.py; do not confuse
    # the partial two-model curves with a seven-model comparison.
    print("Per-run learning_curves.csv and validation_curves.png saved.")
    print(f"\nSaved results in: {outdir.resolve()}")
    return results


if __name__ == "__main__":
    main()
