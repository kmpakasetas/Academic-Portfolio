import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


EPS = 1e-8


def find_learning_curve_files(results_dir: Path):
    return list(results_dir.rglob("learning_curves.csv"))


def safe_col(df, candidates, required=True):
    for c in candidates:
        if c in df.columns:
            return c
    if required:
        raise ValueError(f"Δεν βρέθηκε καμία από τις στήλες: {candidates}\nΥπάρχουν: {list(df.columns)}")
    return None


def load_all_runs(results_dir: Path):
    files = find_learning_curve_files(results_dir)
    if not files:
        raise FileNotFoundError(f"Δεν βρέθηκαν learning_curves.csv μέσα στο: {results_dir}")

    runs = []

    for f in files:
        df = pd.read_csv(f)

        epoch_col = safe_col(df, ["epoch", "Epoch"])
        train_mse_col = safe_col(df, ["train_future_mse", "train_mse", "future_mse_train"])
        val_mse_col = safe_col(df, ["val_future_mse", "valid_future_mse", "validation_future_mse", "val_mse"])
        val_ade_col = safe_col(df, ["val_ade", "valid_ade", "validation_ade"])
        val_fde_col = safe_col(df, ["val_fde", "valid_fde", "validation_fde"])

        # Μοντέλο και seed από το path
        # π.χ. results_validation/v03-social/seed_42/learning_curves.csv
        parts = f.parts
        model_name = "unknown_model"
        seed_name = "unknown_seed"

        for i, p in enumerate(parts):
            if p.startswith("seed_"):
                seed_name = p
                if i - 1 >= 0:
                    model_name = parts[i - 1]
                break

        run_df = pd.DataFrame({
            "epoch": df[epoch_col].astype(int),
            "train_future_mse": df[train_mse_col].astype(float).clip(lower=EPS),
            "val_future_mse": df[val_mse_col].astype(float).clip(lower=EPS),
            "val_ade": df[val_ade_col].astype(float).clip(lower=EPS),
            "val_fde": df[val_fde_col].astype(float).clip(lower=EPS),
            "model": model_name,
            "seed": seed_name
        })

        runs.append(run_df)

    return pd.concat(runs, ignore_index=True)


def aggregate_metric(df, value_col):
    grouped = df.groupby(["model", "epoch"])[value_col].agg(["mean", "std"]).reset_index()
    grouped["std"] = grouped["std"].fillna(0.0)
    return grouped


def plot_with_band(ax, subdf, ycol_mean="mean", ycol_std="std", label=None):
    x = subdf["epoch"].to_numpy()
    y = subdf[ycol_mean].to_numpy()
    s = subdf[ycol_std].to_numpy()

    ax.plot(x, y, label=label)
    lower = np.clip(y - s, EPS, None)
    upper = np.clip(y + s, EPS, None)
    ax.fill_between(x, lower, upper, alpha=0.15)


def make_overview_plot(all_df, out_path: Path):
    agg_train = aggregate_metric(all_df, "train_future_mse")
    agg_val_mse = aggregate_metric(all_df, "val_future_mse")
    agg_val_ade = aggregate_metric(all_df, "val_ade")
    agg_val_fde = aggregate_metric(all_df, "val_fde")

    models = sorted(all_df["model"].unique())

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # Train Future MSE
    ax = axes[0, 0]
    for m in models:
        plot_with_band(ax, agg_train[agg_train["model"] == m], label=m)
    ax.set_title("Training Future MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Validation Future MSE
    ax = axes[0, 1]
    for m in models:
        plot_with_band(ax, agg_val_mse[agg_val_mse["model"] == m], label=m)
    ax.set_title("Validation Future MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Validation ADE
    ax = axes[1, 0]
    for m in models:
        plot_with_band(ax, agg_val_ade[agg_val_ade["model"] == m], label=m)
    ax.set_title("Validation ADE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ADE")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Validation FDE
    ax = axes[1, 1]
    for m in models:
        plot_with_band(ax, agg_val_fde[agg_val_fde["model"] == m], label=m)
    ax.set_title("Validation FDE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("FDE")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.suptitle("Validation overview (log scale)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_last_epochs_plot(all_df, out_path: Path, last_n=40):
    max_epoch = int(all_df["epoch"].max())
    min_epoch = max(1, max_epoch - last_n + 1)
    df = all_df[all_df["epoch"] >= min_epoch].copy()

    agg_train = aggregate_metric(df, "train_future_mse")
    agg_val_mse = aggregate_metric(df, "val_future_mse")
    agg_val_ade = aggregate_metric(df, "val_ade")
    agg_val_fde = aggregate_metric(df, "val_fde")

    models = sorted(df["model"].unique())

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    ax = axes[0, 0]
    for m in models:
        plot_with_band(ax, agg_train[agg_train["model"] == m], label=m)
    ax.set_title(f"Training Future MSE (last {last_n} epochs)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[0, 1]
    for m in models:
        plot_with_band(ax, agg_val_mse[agg_val_mse["model"] == m], label=m)
    ax.set_title(f"Validation Future MSE (last {last_n} epochs)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 0]
    for m in models:
        plot_with_band(ax, agg_val_ade[agg_val_ade["model"] == m], label=m)
    ax.set_title(f"Validation ADE (last {last_n} epochs)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("ADE")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1, 1]
    for m in models:
        plot_with_band(ax, agg_val_fde[agg_val_fde["model"] == m], label=m)
    ax.set_title(f"Validation FDE (last {last_n} epochs)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("FDE")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.suptitle("Validation last epochs (log scale)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=str, default="results_validation", help="Path to results folder")
    parser.add_argument("--last-n", type=int, default=40, help="How many last epochs to zoom in")
    args = parser.parse_args()

    results_dir = Path(args.results)
    if not results_dir.exists():
        raise FileNotFoundError(f"Δεν υπάρχει ο φάκελος: {results_dir}")

    all_df = load_all_runs(results_dir)

    overview_path = results_dir / "validation_overview_log.png"
    last_epochs_path = results_dir / "validation_last_epochs_log.png"

    make_overview_plot(all_df, overview_path)
    make_last_epochs_plot(all_df, last_epochs_path, last_n=args.last_n)

    print(f"Saved: {overview_path}")
    print(f"Saved: {last_epochs_path}")


if __name__ == "__main__":
    main()

os.startfile("results_validation/validation_overview_log.png")
os.startfile("results_validation/validation_last_epochs_log.png")