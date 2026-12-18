"""Diagnose existing Controlled Social ODE training WITHOUT retraining.

Examples from your project directory (where 'results' lives):
  py plot_training_diagnostics.py --results results --show
  py plot_training_diagnostics.py --results results --baseline-results "..\\social_ode_controlled_v04\\results\\YOUR_RUN" --show

Looks for v0.4 training.csv inside the selected completed experiment, and
for reused v0.3 training.csv in its referenced earlier controlled experiment.
It never mixes unrelated training runs silently.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FOCUS_MODELS = ("v03-social", "v04-full")
SEED_COLORS = {42: "#1f77b4", 43: "#ff7f0e", 44: "#2ca02c"}


def locate_experiment(value: Path) -> Path:
    """Allow --results to be the run itself or a parent results directory."""
    folder = value.resolve()
    if not folder.exists():
        raise FileNotFoundError(f"Ο φάκελος δεν υπάρχει: {folder}")
    if folder.is_file():
        folder = folder.parent
    if (folder / 'study_config.json').is_file() and (folder / 'raw_results.csv').is_file():
        return folder
    runs = [p.parent for p in folder.rglob('study_config.json')
            if (p.parent / 'raw_results.csv').is_file()]
    # Favor the run with the fullest v0.4 training, then number of distinct
    # seeds, then most recently edited. This avoids selecting a 1-epoch smoke run.
    if not runs:
        raise FileNotFoundError(f"Δεν βρήκα ολοκληρωμένο πείραμα (study_config.json + raw_results.csv) μέσα στο {folder}")
    def rank(run: Path):
        v04 = list(run.glob('v04-*/seed_*/training.csv'))
        max_epochs = 0
        for path in v04:
            with path.open(encoding='utf-8-sig', newline='') as fh:
                max_epochs = max(max_epochs, sum(1 for _ in fh) - 1)
        seeds = {path.parent.name for path in v04}
        return (max_epochs, len(seeds), len(v04), (run / 'raw_results.csv').stat().st_mtime)
    return max(runs, key=rank)


def try_find_old_run(new_run: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Δεν βρέθηκε το προηγούμενο run: {explicit}")
        return locate_experiment(explicit)
    config = json.loads((new_run / 'study_config.json').read_text(encoding='utf-8'))
    stored = config.get('baseline_results')
    if not stored or stored == 'None':
        return None
    # The existing benchmark.py records the user-supplied path, possibly
    # relative to the directory where the original command was executed.
    p = Path(stored)
    candidates = [p] if p.is_absolute() else [Path.cwd() / p,
        new_run.parent.parent / p, new_run / p]
    for candidate in candidates:
        if candidate.exists():
            return locate_experiment(candidate)
    return None


def read_training(path: Path) -> dict[int, dict[str, float]]:
    rows = {}
    with path.open(newline='', encoding='utf-8-sig') as fh:
        reader = csv.DictReader(fh)
        needed = {'epoch', 'future_mse', 'loss'}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"Λείπουν στήλες {needed} στο {path}")
        for item in reader:
            ep = int(item['epoch'])
            val = {k: float(item[k]) for k in ('future_mse','loss')}
            val['vae_kl'] = float(item.get('vae_kl') or 0)
            if any(not math.isfinite(v) for v in val.values()):
                raise ValueError(f"Μη πεπερασμένη τιμή στο {path}, epoch {ep}")
            rows[ep] = val
    if not rows:
        raise ValueError(f"Κενό training.csv: {path}")
    return dict(sorted(rows.items()))


def read_run(run: Path, wanted: set[str] | None = None) -> dict[str, dict[int, dict[int, dict[str, float]]]]:
    result = defaultdict(dict)
    for f in sorted(run.glob('*/seed_*/training.csv')):
        model = f.parent.parent.name
        if wanted is not None and model not in wanted:
            continue
        try:
            seed = int(f.parent.name.removeprefix('seed_'))
        except ValueError:
            continue
        result[model][seed] = read_training(f)
    return dict(result)


def mean_curve(seed_data: dict[int, dict[int, dict[str, float]]], metric: str):
    common_epochs = sorted(set.intersection(*(set(v) for v in seed_data.values())))
    if not common_epochs:
        raise ValueError('Δεν υπάρχουν κοινά epochs ανάμεσα στα seeds')
    matrix = np.array([[seed_data[s][ep][metric] for ep in common_epochs]
                       for s in sorted(seed_data)], dtype=float)
    std = matrix.std(axis=0, ddof=1) if len(matrix)>1 else np.zeros(matrix.shape[1])
    return np.array(common_epochs), matrix.mean(axis=0), std


def load_heldout(main_run: Path) -> dict[tuple[str,int],tuple[float,float]]:
    values = {}
    with (main_run / 'raw_results.csv').open(newline='', encoding='utf-8-sig') as fh:
        for row in csv.DictReader(fh):
            values[(row['model'], int(row['seed']))] = (float(row['future_ade']), float(row['future_fde']))
    return values


def run() -> None:
    ap = argparse.ArgumentParser(description='Social ODE: existing training Future MSE across seeds')
    ap.add_argument('--results', type=Path, default=Path('results'), help='Results folder or specific run folder')
    ap.add_argument('--baseline-results', type=Path, default=None, help='Older controlled v0.3 results folder or raw_results.csv (optional if auto-detected)')
    ap.add_argument('--show', action='store_true', help='Open plots after saving')
    args = ap.parse_args()
    main_run = locate_experiment(args.results)
    old_run = try_find_old_run(main_run, args.baseline_results)
    data = read_run(main_run)
    if old_run is not None:
        baselines = read_run(old_run, wanted={'v03-social','v03-none-matched'})
        if baselines:
            data.update(baselines)
    print(f'\nControlled v0.4.1 results: {main_run}')
    print(f'Old v0.3 results: {old_run or "Δεν βρέθηκαν — σχεδιάζω μόνο όσα υπάρχουν"}')
    if 'v04-full' not in data:
        raise FileNotFoundError('Δεν βρέθηκε v04-full/seed_*/training.csv στο επιλεγμένο πείραμα.')
    if 'v03-social' not in data:
        print('ΠΡΟΣΟΧΗ: Δεν εντοπίστηκε training.csv του v03-social. Για κοινή καμπύλη, δώσε --baseline-results')
    heldout = load_heldout(main_run)
    print('\n=== ΑΝΑΛΥΣΗ ΠΡΑΓΜΑΤΙΚΩΝ training.csv (όχι test loss) ===')
    print(f'{"Model":<23} {"Seed":>5} {"Epochs":>6} {"FutureMSE final":>16} {"Last20 mean":>13} {"ADE test":>10} {"FDE test":>10}')
    records = []
    for model in sorted(data):
        for seed, curve in sorted(data[model].items()):
            epochs = sorted(curve)
            last = curve[epochs[-1]]['future_mse']
            tail = np.mean([curve[e]['future_mse'] for e in epochs[-20:]])
            ade, fde = heldout.get((model, seed), (float('nan'), float('nan')))
            print(f'{model:<23} {seed:>5} {len(epochs):>6} {last:>16.8f} {tail:>13.8f} {ade:>10.5f} {fde:>10.5f}')
            records.append({'model':model,'seed':seed,'epochs':len(epochs),
                'final_train_future_mse':last,'last20_train_future_mse_mean':tail,
                'heldout_future_ade':ade,'heldout_future_fde':fde})
    with (main_run/'training_diagnostic_summary.csv').open('w', newline='', encoding='utf-8-sig') as fh:
        writer=csv.DictWriter(fh, fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)

    # 1: per-seed comparison, and mean +/- std on the same target (Future MSE).
    present = [m for m in FOCUS_MODELS if m in data]
    seeds = sorted(set().union(*(data[m].keys() for m in present)))
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8), sharex=False)
    axes_flat = axes.ravel()
    for idx, seed in enumerate(seeds[:3]):
        ax=axes_flat[idx]
        for model in present:
            if seed not in data[model]:
                continue
            curve=data[model][seed]
            ep=np.array(sorted(curve))
            y=np.array([curve[e]['future_mse'] for e in ep])
            ax.plot(ep,y,label=model,linewidth=1.7)
        ax.set_title(f'Seed {seed} — Training Future MSE')
        ax.set(xlabel='Epoch',ylabel='Future MSE (training)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=9)
    ax=axes_flat[3]
    for model in present:
        ep,avg,std=mean_curve(data[model],'future_mse')
        ax.plot(ep,avg,label=f'{model} mean',linewidth=2)
        ax.fill_between(ep,np.maximum(0,avg-std),avg+std,alpha=.14)
    ax.set_title('Mean across available seeds ± sample STD')
    ax.set(xlabel='Epoch',ylabel='Future MSE (training)')
    ax.grid(alpha=.2);ax.legend(fontsize=9)
    fig.suptitle('Social ODE: training curves (Future MSE ONLY, not mixed training losses)', fontsize=13)
    fig.tight_layout(rect=(0,0,1,.96))
    path1=main_run/'training_v03_vs_v04.png'
    fig.savefig(path1,dpi=170)

    # 2: all v0.4 variants, on the same training metric.
    fig2,ax2=plt.subplots(figsize=(12,6))
    for model in sorted(data):
        ep,avg,std=mean_curve(data[model],'future_mse')
        width=2.1 if model in FOCUS_MODELS else 1.4
        alpha=1.0 if model in FOCUS_MODELS else .75
        line,=ax2.plot(ep,avg,label=f'{model} (n={len(data[model])})',linewidth=width,alpha=alpha)
        ax2.fill_between(ep,np.maximum(0,avg-std),avg+std,
            color=line.get_color(),alpha=.10)
    ax2.set(xlabel='Epoch',ylabel='Future MSE (training)',title='All available models — mean training Future MSE ± STD')
    ax2.grid(alpha=.2);ax2.legend(fontsize=8,loc='best')
    fig2.tight_layout()
    path2=main_run/'training_all_models.png'
    fig2.savefig(path2,dpi=170)
    print(f'\nΑποθηκεύτηκαν:\n  {path1}\n  {path2}\n  {main_run/"training_diagnostic_summary.csv"}')
    print('Σημείωση: το Future MSE είναι κοινή μετρική training. Το συνολικό loss των v0.4 περιλαμβάνει και VAE KL, ενώ του v0.3 όχι.')
    print('Τα ADE/FDE στον πίνακα είναι από held-out scenes, όχι από τα training curves.')
    if args.show:
        plt.show()
    else:
        plt.close('all')


if __name__=='__main__':
    run()
