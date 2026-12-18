"""Show training/validation curves without repeating training.

Usage (Windows CMD/PowerShell, from project folder):
    py show_validation_curves.py --results results_validation
    py show_validation_curves.py --results results_validation --seed 42
    py show_validation_curves.py --results results_validation --no-show

Reads CSV files saved by validation_experiment.py. Saves overview and late-epoch
plots, and opens interactive Matplotlib windows by default if a GUI is available.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

# A GUI-less Linux environment cannot open a desktop plotting window.
if sys.platform.startswith('linux') and not (os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')):
    import matplotlib
    matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np

MODELS = ('v03-social', 'v04-full')
METRICS = (
    ('future_mse', 'Future MSE'),
    ('ade', 'ADE'),
    ('fde', 'FDE'),
)


def load_curves(results: Path, model: str, seed: int | None = None):
    root = results / model
    paths = sorted(root.glob('seed_*/learning_curves.csv'))
    if seed is not None:
        paths = [p for p in paths if p.parent.name == f'seed_{seed}']
    series = []
    for p in paths:
        with p.open(newline='', encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue
        required = ('epoch',) + tuple(f'{split}_{key}' for key, _ in METRICS for split in ('train', 'val'))
        missing = [key for key in required if key not in rows[0]]
        if missing:
            raise ValueError(f'Missing CSV columns in {p}: {missing}')
        values = {key: np.array([float(r[key]) for r in rows]) for key in required}
        if not all(np.all(np.isfinite(arr)) for arr in values.values()):
            raise ValueError(f'Non-finite curve values in {p}')
        series.append((p.parent.name, values))
    return series


def draw_panel(ax, curves, key: str, label: str, late: bool):
    # Align seeds on common epochs (early stopping can leave unequal runs).
    common = set(int(e) for e in curves[0][1]['epoch'])
    for _, data in curves[1:]:
        common &= set(int(e) for e in data['epoch'])
    epochs = np.array(sorted(common), dtype=int)
    if not len(epochs):
        raise ValueError('The selected runs have no common epochs.')
    if late:
        # Show the last ~1/3 of the epochs; at least 1/2 of short smoke tests.
        start = max(1, int(round(epochs[-1] * (2 / 3)))) if epochs[-1] >= 6 else 1
        epochs = epochs[epochs >= start]
    for split, name in (('train', 'Training'), ('val', 'Validation')):
        matrix = []
        for _, data in curves:
            lookup = dict(zip(data['epoch'].astype(int), data[f'{split}_{key}']))
            matrix.append([lookup[int(e)] for e in epochs])
        values = np.array(matrix, dtype=float)
        mean = values.mean(axis=0)
        std = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros_like(mean)
        line, = ax.plot(epochs, mean, linewidth=1.9, label=name)
        if len(values) > 1:
            ax.fill_between(epochs, np.maximum(0, mean - std), mean + std,
                            color=line.get_color(), alpha=.12)
    ax.set(xlabel='Epoch', ylabel=label)
    ax.grid(alpha=.22)
    ax.legend(fontsize=9)
    if not late and key == 'future_mse' and len(epochs) >= 10:
        ax.set_yscale('log')
    if late:
        ax.set_xlim(left=int(epochs[0]), right=int(epochs[-1]) + .5)


def plot_curves(results: Path, *, seed: int | None = None, show: bool = True):
    results = Path(results)
    curves_by_model = {m: load_curves(results, m, seed) for m in MODELS}
    missing = [m for m, curves in curves_by_model.items() if not curves]
    if missing:
        example = results / missing[0] / 'seed_42' / 'learning_curves.csv'
        raise FileNotFoundError(
            f'No learning_curves.csv found for {missing} in {results.resolve()}\n'
            f'Expected a file like: {example}\n'
            'Check --results, or finish running validation_experiment.py first.'
        )
    results.mkdir(parents=True, exist_ok=True)
    output_paths = []
    for late in (False, True):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
        for row, model in enumerate(MODELS):
            for col, (key, label) in enumerate(METRICS):
                ax = axes[row, col]
                draw_panel(ax, curves_by_model[model], key, label, late=late)
                ax.set_title(f'{model} — {label}')
        mode = (f'seed {seed}' if seed is not None else 'mean ± SD across available seeds')
        window = 'last third of training' if late else 'all epochs'
        fig.suptitle(f'Social ODE | Training vs Validation | {mode} | {window}', fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, .958))
        name = ('validation_last_epochs' if late else 'validation_overview')
        if seed is not None:
            name += f'_seed_{seed}'
        output = results / f'{name}.png'
        fig.savefig(output, dpi=160)
        output_paths.append(output)
        print(f'Saved: {output.resolve()}', flush=True)
        if not show:
            plt.close(fig)

    if show:
        backend = plt.get_backend().lower()
        if 'agg' in backend or 'pdf' in backend or 'svg' in backend:
            print('No interactive plotting window is available in this environment. '
                  'The PNG figures were saved; open them directly.', flush=True)
            plt.close('all')
        else:
            print('Opening validation plots. Close both windows to return to CMD.', flush=True)
            plt.show()
    return output_paths


def main():
    p = argparse.ArgumentParser(description='Show training vs validation curves from saved CSV files')
    p.add_argument('--results', type=Path, default=Path('results_validation'))
    p.add_argument('--seed', type=int, help='Plot a specific seed instead of the mean across all seeds')
    p.add_argument('--no-show', action='store_true', help='Save PNGs only (do not open plot windows)')
    a = p.parse_args()
    plot_curves(a.results, seed=a.seed, show=not a.no_show)


if __name__ == '__main__':
    main()
    import os

os.startfile("results_validation/validation_overview.png")
os.startfile("results_validation/validation_last_epochs.png")
