"""Plot mean held-out ADE/FDE from an EXISTING controlled experiment.

Does not train anything.  Examples (Windows):
  py plot_means.py --results results --show
  py plot_means.py --results "results/controlled_direct_ep180_s42-43-44_..." --show
"""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path


def find_summary(results: Path) -> Path:
    """Accept summary.csv, its run directory, or parent results directory."""
    if results.is_file():
        if results.name != 'summary.csv':
            raise ValueError('Expected an existing summary.csv, not another file.')
        return results
    if not results.is_dir():
        raise FileNotFoundError(f'Results path does not exist: {results}')
    direct = results / 'summary.csv'
    if direct.exists():
        return direct
    matches = sorted(results.glob('*/summary.csv'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not matches:
        raise FileNotFoundError(f'No summary.csv found inside {results}')
    print(f'Using the most recently modified result folder: {matches[0].parent}')
    return matches[0]


def read_summary(path: Path) -> list[dict]:
    with path.open(newline='', encoding='utf-8-sig') as f:
        raw = list(csv.DictReader(f))
    required = {'model','n_seeds','ade_mean','ade_std','fde_mean','fde_std'}
    if not raw or not required.issubset(raw[0]):
        raise ValueError(f'Missing summary columns in {path}. Expected: {sorted(required)}')
    results = []
    for r in raw:
        row = {'model': r['model'], 'n_seeds': int(r['n_seeds'])}
        for k in ('ade_mean','ade_std','fde_mean','fde_std'):
            row[k] = float(r[k])
        if row['n_seeds'] <= 0 or not all(math.isfinite(row[k]) for k in ('ade_mean', 'fde_mean')):
            raise ValueError(f'Invalid summary row for {row["model"]}')
        results.append(row)
    return results


def render_mean_chart(stats: list[dict], path: Path, show: bool = False) -> None:
    """A single annotated grouped bar chart of mean ADE/FDE and sample std."""
    import matplotlib.pyplot as plt
    import numpy as np
    if not stats:
        raise ValueError('No rows to plot')
    labels = [r['model'] for r in stats]
    x = np.arange(len(stats))
    width = 0.37
    fig, ax = plt.subplots(figsize=(max(11, 1.8*len(labels)), 6.3))
    values_max = max(max(r['ade_mean'], r['fde_mean']) for r in stats)
    top = max(0.01, values_max * 1.34)
    for metric, shift, name in [('ade', -width/2, 'Mean ADE'), ('fde', width/2, 'Mean FDE')]:
        vals = [r[f'{metric}_mean'] for r in stats]
        errs = [r[f'{metric}_std'] if math.isfinite(r[f'{metric}_std']) else 0.0 for r in stats]
        bars = ax.bar(x + shift, vals, width, yerr=errs, capsize=4, label=name)
        for bar, val, err in zip(bars, vals, errs):
            ax.text(bar.get_x() + bar.get_width()/2, val+err+top*0.014,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=9, rotation=0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha='right')
    ax.set_ylabel('Held-out future displacement error (lower is better)')
    ax.set_title('Mean ADE / FDE across seeds — Controlled Social ODE ablation')
    ax.set_ylim(bottom=0, top=max(top, max(r['fde_mean'] for r in stats)*1.25))
    ax.legend()
    ax.grid(axis='y', alpha=.2)
    ax.set_axisbelow(True)
    n_text=', '.join(f'{r["model"]}: {r["n_seeds"]}' for r in stats)
    fig.text(.5, .015, 'Bars = mean; error bars = sample standard deviation (when n>1).  Seeds per model: '+n_text,
             ha='center', va='bottom', fontsize=8)
    fig.tight_layout(rect=(0,.05,1,1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches='tight')
    print(f'Saved mean-values chart: {path.resolve()}')
    if any(r['n_seeds'] < 2 for r in stats):
        print('WARNING: At least one model has only one seed; its error bar is unavailable.')
    if show:
        plt.show()  # Displays on a Windows desktop, without retraining.
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Plot the average ADE/FDE results without retraining')
    parser.add_argument('--results', type=Path, default=Path('results'),
                        help='An experiment folder, summary.csv, or parent results folder')
    parser.add_argument('--show', action='store_true',
                        help='Open chart window (requires a graphical desktop)')
    args = parser.parse_args(argv)
    summary = find_summary(args.results)
    render_mean_chart(read_summary(summary), summary.parent / 'mean_ade_fde.png', show=args.show)

if __name__ == '__main__':
    main()
