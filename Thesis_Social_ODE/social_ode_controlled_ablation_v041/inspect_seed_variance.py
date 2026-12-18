"""Inspect per-seed held-out ADE/FDE of the existing Social ODE ablation.

No training; no changes to any model/checkpoints.

Windows examples (from the original project folder):
  py inspect_seed_variance.py --results results --show
  py inspect_seed_variance.py --results "results\\controlled_direct_ep180_s42-43-44_..." --show
  py inspect_seed_variance.py --results "C:\\path\\to\\raw_results.csv" --show

Creates seed_values.csv and seed_variation.png next to raw_results.csv.
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path


def find_raw_results(path: Path) -> Path:
    if path.is_file():
        if path.name.lower() != 'raw_results.csv':
            raise ValueError(f'Please specify raw_results.csv, not: {path.name}')
        return path
    if not path.is_dir():
        raise FileNotFoundError(f'Results folder does not exist: {path}')
    direct = path / 'raw_results.csv'
    if direct.is_file():
        return direct
    candidates = sorted(path.glob('*/raw_results.csv'), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        raise FileNotFoundError(f'No raw_results.csv in {path} or its immediate subfolders.')
    print('Using latest experiment:', candidates[0].parent)
    return candidates[0]


def load_rows(path: Path) -> list[dict]:
    with path.open('r', newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        required = {'model', 'seed', 'future_ade', 'future_fde'}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f'Missing columns in {path}: {sorted(required)}')
        rows = []
        keys = set()
        for line_number, row in enumerate(reader, start=2):
            model = row['model'].strip()
            seed = int(row['seed'])
            ade = float(row['future_ade'])
            fde = float(row['future_fde'])
            if not model or not math.isfinite(ade) or not math.isfinite(fde):
                raise ValueError(f'Invalid metrics at CSV line {line_number}')
            if (model, seed) in keys:
                raise ValueError(f'Duplicate model/seed: {model}, {seed}')
            keys.add((model, seed))
            rows.append(dict(model=model, seed=seed, ade=ade, fde=fde))
    if not rows:
        raise ValueError('raw_results.csv has no result rows')
    return rows


def write_table(rows: list[dict], output: Path) -> None:
    with output.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['model', 'seed', 'future_ade', 'future_fde'])
        for r in rows:
            w.writerow([r['model'], r['seed'], f'{r["ade"]:.8f}', f'{r["fde"]:.8f}'])


def report(rows: list[dict]):
    names = list(dict.fromkeys(r['model'] for r in rows))
    for name in names:
        group = sorted((r for r in rows if r['model'] == name), key=lambda r: r['seed'])
        print('\n' + name + '  (' + str(len(group)) + ' seeds)')
        print(f'  {"seed":>6} {"ADE":>12} {"FDE":>12}')
        for r in group:
            print(f'  {r["seed"]:>6} {r["ade"]:>12.5f} {r["fde"]:>12.5f}')
        for m in ('ade', 'fde'):
            values = [r[m] for r in group]
            sd = statistics.stdev(values) if len(values) >= 2 else float('nan')
            print(f'  {m.upper()} mean={statistics.mean(values):.5f}, '
                  f'std={sd:.5f}, min={min(values):.5f}, max={max(values):.5f}')
    return names


def make_plot(rows: list[dict], names: list[str], output: Path, show: bool = False) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    seeds = sorted(set(r['seed'] for r in rows))
    # Horizontal offsets make all seed points readable even for close values.
    offsets = {seed: (j-(len(seeds)-1)/2)*min(0.17, 0.55/max(1, len(seeds)))
               for j, seed in enumerate(seeds)}
    palette = plt.get_cmap('tab10')
    seed_color = {seed: palette(j % 10) for j, seed in enumerate(seeds)}
    fig, axes = plt.subplots(1, 2, figsize=(max(13, 2.3*len(names)), 6.3))
    for ax, metric, title in zip(axes, ('ade', 'fde'), ('Held-out Future ADE', 'Held-out Future FDE')):
        all_vals = [r[metric] for r in rows]
        span = max(max(all_vals) - min(all_vals), max(all_vals)*0.2, 0.01)
        for i, name in enumerate(names):
            group = [r for r in rows if r['model'] == name]
            vals = [r[metric] for r in group]
            mean = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) >= 2 else 0
            # Mean and the same +/- sample std used by original comparison.
            ax.errorbar(i, mean, yerr=sd, fmt='D', markersize=5, color='black',
                        elinewidth=1.5, capsize=4, zorder=2)
            for r in group:
                x = i + offsets[r['seed']]
                ax.scatter(x, r[metric], color=seed_color[r['seed']], s=43,
                           edgecolors='white', linewidths=0.7, zorder=3)
                ax.annotate(f'{r[metric]:.4f}', (x, r[metric]), xytext=(0, 5),
                            textcoords='offset points', fontsize=7, ha='center', va='bottom')
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=37, ha='right')
        ax.set_title(title)
        ax.set_ylabel('Synthetic distance (lower is better)')
        ax.set_xlim(-0.5, len(names)-0.5)
        ax.set_ylim(bottom=0, top=max(all_vals) + span*0.25)
        ax.grid(axis='y', alpha=0.25)
        ax.set_axisbelow(True)
    legend = [Line2D([], [], marker='o', linestyle='None', color=seed_color[s],
                     markersize=7, label=f'seed {s}') for s in seeds]
    legend.append(Line2D([], [], marker='D', linestyle='None', color='black',
                         markersize=6, label='mean +/- sample std'))
    fig.legend(handles=legend, loc='upper center', ncol=min(len(legend), 6),
               bbox_to_anchor=(0.5, 0.96))
    fig.suptitle('Per-seed held-out errors — Controlled Social ODE ablation', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(output, dpi=180, bbox_inches='tight')
    print('\nSaved plot:', output.resolve())
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='See the actual ADE/FDE by seed, and why error bars are large')
    parser.add_argument('--results', type=Path, default=Path('results'),
                        help='raw_results.csv, its run directory, or the parent results directory')
    parser.add_argument('--show', action='store_true', help='Open the new chart in a window')
    args = parser.parse_args()
    source = find_raw_results(args.results)
    print('Reading:', source.resolve())
    rows = load_rows(source)
    names = report(rows)
    out_csv = source.parent / 'seed_values.csv'
    out_png = source.parent / 'seed_variation.png'
    write_table(rows, out_csv)
    print('\nSaved per-seed values:', out_csv.resolve())
    make_plot(rows, names, out_png, show=args.show)
    print('NOTE: The variance is std**2; plotted error bars show sample std.')
    print('IMPORTANT: Different seeds may include different generated held-out scenes,')
    print('so variation can include both training randomness and dataset differences.')


if __name__ == '__main__':
    main()
