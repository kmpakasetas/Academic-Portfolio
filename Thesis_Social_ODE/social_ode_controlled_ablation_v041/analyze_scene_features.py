"""Controlled Social ODE: examine why v03-social and v04-full differ by scene.

Uses SAVED per_scene.csv (already measured from checkpoints) and reconstructs
unchanged held-out synthetic ground-truth trajectories using synthetic_data.py.
NO retraining, NO modification of model weights and NO checkpoint needed.

From old v0.4.1 project folder (next to benchmark.py / synthetic_data.py):
    py analyze_scene_features.py --results results --show
Or, provide the actual CSV explicitly:
    py analyze_scene_features.py --per-scene "results\\RUN\\detailed_prediction_diagnostics\\per_scene.csv" --show

Output folder: scene_feature_analysis beside the per_scene.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from synthetic_data import GroundTruthField, make_dataset

MODELS = ("v03-social", "v04-full")
FEATURES = {
    "history_turn_deg": "Mean past turning angle (degrees)",
    "history_speed": "Mean past speed (coordinate units/s)",
    "history_speed_change": "Mean past absolute change of speed",
    "history_min_agent_distance": "Minimum past separation between agents",
    "history_oracle_social_magnitude": "Mean magnitude of true social term (past)",
    "future_turn_deg": "Mean future turning angle (degrees)",
    "future_min_agent_distance": "Minimum future separation (diagnostic only)",
}


def find_per_scene(results: Path) -> Path:
    results = results.expanduser().resolve()
    if results.is_file():
        return results
    if not results.exists():
        raise FileNotFoundError(f"Path does not exist: {results}")
    matches = [p for p in results.rglob("per_scene.csv")
               if "detailed_prediction_diagnostics" in p.parts]
    if not matches:
        matches = list(results.rglob("per_scene.csv"))
    if not matches:
        raise FileNotFoundError(
            "No per_scene.csv found. Run analyze_social_ode_predictions.py first "
            "or use --per-scene to specify the existing CSV.")
    matches = sorted(matches, key=lambda p: p.stat().st_mtime, reverse=True)
    if len(matches) > 1:
        print(f"Multiple per_scene.csv files found ({len(matches)}). Using newest: {matches[0]}")
        print("If this is not your controlled 180-epoch run, use --per-scene explicitly.")
    return matches[0]


def read_paired_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        raw = list(csv.DictReader(f))
    index = {}
    for r in raw:
        model = r.get("model")
        if model not in MODELS:
            continue
        try:
            seed, scene = int(r["seed"]), int(r["scene"])
            ade, fde = float(r["ade"]), float(r["fde"])
        except (KeyError, ValueError) as e:
            raise ValueError(f"Malformed row in {path}: {r}") from e
        if not all(np.isfinite([ade, fde])):
            raise ValueError(f"Nonfinite ADE/FDE for {(model, seed, scene)}")
        key = (model, seed, scene)
        if key in index:
            raise ValueError(f"Duplicate metric row for {key}")
        index[key] = (ade, fde)
    keys3 = {(s, c) for m, s, c in index if m == "v03-social"}
    keys4 = {(s, c) for m, s, c in index if m == "v04-full"}
    if not keys3 or keys3 != keys4:
        raise ValueError(f"Model/scene pairing mismatch: missing in FULL={keys3-keys4}, missing in v03={keys4-keys3}")
    result = []
    for seed, scene in sorted(keys3):
        v3_ade, v3_fde = index[("v03-social", seed, scene)]
        v4_ade, v4_fde = index[("v04-full", seed, scene)]
        result.append(dict(seed=seed, scene=scene, v03_ade=v3_ade, v04_ade=v4_ade,
                           delta_ade=v4_ade-v3_ade, v03_fde=v3_fde,
                           v04_fde=v4_fde, delta_fde=v4_fde-v3_fde))
    return result


def mean_turn_deg(positions: np.ndarray) -> float:
    # positions: [time, agents, 2]. Angle between consecutive steps,
    # a proxy for turning, NOT geometric curvature or turning rate.
    displacement = np.diff(positions, axis=0)
    before, after = displacement[:-1], displacement[1:]
    dot = (before*after).sum(axis=-1)
    norm = np.linalg.norm(before, axis=-1)*np.linalg.norm(after, axis=-1)
    ratio = np.clip(dot/np.maximum(norm, 1e-12), -1.0, 1.0)
    return float(np.degrees(np.arccos(ratio)).mean())


def pairwise_min_distance(positions: np.ndarray) -> float:
    # Do NOT include diagonal; a self-distance of zero would bias the measure.
    n = positions.shape[1]
    ii, jj = np.triu_indices(n, 1)
    return float(np.linalg.norm(positions[:, ii, :] - positions[:, jj, :], axis=-1).min())


def extract_features(test_trajectory: np.ndarray) -> dict:
    # The reference time grid is 0, 0.4, ..., 4.0 seconds.
    # Past: 0..2.0s (6 samples); future diagnostics: 2.0..4.0s.
    past, future = test_trajectory[:6], test_trajectory[5:]
    v = np.diff(past, axis=0)/0.4
    speeds = np.linalg.norm(v, axis=-1)
    return dict(
        history_turn_deg=mean_turn_deg(past),
        history_speed=float(speeds.mean()),
        history_speed_change=float(np.abs(np.diff(speeds, axis=0)).mean()),
        history_min_agent_distance=pairwise_min_distance(past),
        future_turn_deg=mean_turn_deg(future),
        future_min_agent_distance=pairwise_min_distance(future),
    )


def reconstruct_features(rows: list[dict], n_train: int, n_agents: int, step: float) -> None:
    oracle = GroundTruthField().eval()
    times = torch.linspace(0, 4, 11)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    for seed in sorted({r["seed"] for r in rows}):
        instances = [r for r in rows if r["seed"] == seed]
        n_test = max(r["scene"] for r in instances)
        if {r["scene"] for r in instances} != set(range(1, n_test+1)):
            raise ValueError(f"Seed {seed} has incomplete/gapped scene numbering; cannot align ground truth")
        (_, _), (_, test) = make_dataset(n_train, n_test, n_agents, times,
                                          step, seed, torch.device("cpu"))
        test = test.detach().cpu()
        # Generator's GroundTruthField expects [batch, n_agents, 2], not [time,batch,n_agents,2].
        flat_past = test[:6].reshape(-1, n_agents, 2)
        with torch.no_grad():
            full_vector_field = oracle(torch.tensor(0.), flat_past)
        x, y = flat_past[..., 0], flat_past[..., 1]
        base = torch.stack((-0.10*x - 0.72*y, 0.72*x - 0.10*y), dim=-1)
        social_magnitude = torch.linalg.vector_norm(full_vector_field-base, dim=-1)
        social_magnitude = social_magnitude.reshape(6, n_test, n_agents).numpy()
        for r in instances:
            i = r["scene"]-1
            r.update(extract_features(test[:, i].numpy()))
            r["history_oracle_social_magnitude"] = float(social_magnitude[:, i].mean())


def ranks(arr: np.ndarray) -> np.ndarray:
    # Average ranks for ties (like scipy.stats.rankdata)
    order = np.argsort(arr, kind="mergesort")
    out = np.empty(arr.size, dtype=float)
    sorted_arr = arr[order]
    j = 0
    while j < arr.size:
        k = j+1
        while k < arr.size and sorted_arr[k] == sorted_arr[j]:
            k += 1
        out[order[j:k]] = (j+k-1)/2+1
        j = k
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    r1, r2 = ranks(a), ranks(b)
    if np.std(r1)==0 or np.std(r2)==0:
        return float("nan")
    return float(np.corrcoef(r1,r2)[0,1])


def csv_write(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def correlations(rows: list[dict]) -> list[dict]:
    delta = np.array([r["delta_ade"] for r in rows])
    corrs = []
    for col, label in FEATURES.items():
        values = np.array([r[col] for r in rows])
        corrs.append(dict(feature=col, description=label,
                          spearman_rho=spearman(values, delta),
                          n_scenes=len(rows), min_value=float(values.min()),
                          max_value=float(values.max()),
                          metric="v04 ADE minus v03 ADE"))
    return corrs


def save_plot_correlations(corrs: list[dict], out: Path) -> None:
    labels = [d["description"] for d in corrs]
    vals = [d["spearman_rho"] for d in corrs]
    fig, ax = plt.subplots(figsize=(10,5))
    y = np.arange(len(labels))
    ax.barh(y, vals)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlim(-0.5,0.5)
    ax.set_xlabel("Spearman rho with (ADE full - ADE v03)")
    ax.set_title("Exploratory scene-feature correlations (36 paired scenes)")
    for yi, r in zip(y,vals):
        ax.text(r + (0.012 if r>=0 else -0.012), yi, f"{r:+.3f}", va="center", ha="left" if r>=0 else "right", fontsize=9)
    ax.grid(axis="x",alpha=.18)
    fig.tight_layout()
    fig.savefig(out/"feature_correlations.png", dpi=180, bbox_inches="tight")
    return fig


def save_plot_scatter(rows: list[dict], feature: str, label: str, out: Path) -> None:
    fig,ax=plt.subplots(figsize=(8,5))
    for seed in sorted({r["seed"] for r in rows}):
        group=[r for r in rows if r["seed"]==seed]
        ax.scatter([r[feature] for r in group],[r["delta_ade"] for r in group],
                   s=45,alpha=.85,label=f"seed {seed}")
    rho=spearman(np.array([r[feature] for r in rows]),
                 np.array([r["delta_ade"] for r in rows]))
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xlabel(label)
    ax.set_ylabel("ADE full - ADE v03 (positive: v03 better)")
    ax.set_title(f"Error advantage versus scene feature — rho={rho:+.3f}")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/f"gap_vs_{feature}.png", dpi=180, bbox_inches="tight")
    return fig


def write_report(out: Path, csv_path: Path, rows: list[dict], corrs: list[dict],
                 n_train: int, n_agents: int, step:float) -> None:
    x=np.array([r["delta_ade"] for r in rows]);seeds=sorted({r["seed"] for r in rows})
    lines=[
        "Controlled Social ODE: exploratory scene characteristics vs paired ADE difference",
        f"Input: {csv_path}",
        f"N={len(rows)} paired scenes; seeds={seeds}; train scenes/seed={n_train}; agents={n_agents}; RK4 step={step}",
        "The same held-out ground-truth trajectories are generated from synthetic_data.make_dataset.",
        "Only per_scene.csv ADE/FDE are read; no prediction, training, or checkpoint modifications.",
        "",
        f"Mean ADE difference FULL - v03: {x.mean():+.6f}",
        f"Scene wins: v03={int((x>0).sum())}, FULL={int((x<0).sum())}, ties={int((x==0).sum())}",
        "Paired differences by seed:",
    ]
    for seed in seeds:
        vals=np.array([r["delta_ade"] for r in rows if r["seed"]==seed])
        lines.append(f"  seed {seed}: mean={vals.mean():+.6f}, v03 wins={(vals>0).sum()}/{len(vals)}")
    lines.extend(["", "Spearman correlations between scene features and ADE gap (EXPLORATORY):"])
    for c in corrs:
        lines.append(f"  {c['feature']:36} rho={c['spearman_rho']:+.3f}")
    lines.extend(["", "Top 5 scenes favoring v03 (positive Δ):"])
    for r in sorted(rows,key=lambda z:z["delta_ade"],reverse=True)[:5]:
        lines.append(f"  seed {r['seed']} scene {r['scene']}: ΔADE={r['delta_ade']:+.6f}, past_turn={r['history_turn_deg']:.2f}deg, min_sep={r['history_min_agent_distance']:.4f}")
    lines.extend(["", "Top 5 scenes favoring FULL (negative Δ):"])
    for r in sorted(rows,key=lambda z:z["delta_ade"])[:5]:
        lines.append(f"  seed {r['seed']} scene {r['scene']}: ΔADE={r['delta_ade']:+.6f}, past_turn={r['history_turn_deg']:.2f}deg, min_sep={r['history_min_agent_distance']:.4f}")
    lines.extend(["", "CAVEATS:",
       "- 36 scene-seed combinations are few observations and feature tests are exploratory.",
       "- All x/y/velocity values use synthetic coordinate units, not measured meters.",
       "- Turning angle is not physical curvature; it is the angle between sampled displacements.",
       "- Future features describe the ground truth for diagnosis only; no look-ahead in predictions.",
       "- The generator is a deterministic first-order position-only ODE (rotation + damping + repulsion).",
       "  Full current position configuration is sufficient for its future under known dynamics.",
       "- Seeds also change training and test data; correlations do not prove architectural causation.",
       "- Feature associations do not isolate the Transformer vs VAE vs training loss effects.",
    ])
    (out/"feature_report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path("results"))
    parser.add_argument("--per-scene",type=Path,default=None)
    parser.add_argument("--train-scenes",type=int,default=48)
    parser.add_argument("--agents",type=int,default=3)
    parser.add_argument("--step",type=float,default=0.2)
    parser.add_argument("--show",action="store_true")
    args=parser.parse_args()
    csv_path=find_per_scene(args.per_scene or args.results)
    print(f"Reading paired ADE/FDE from: {csv_path}")
    rows=read_paired_csv(csv_path)
    # Import exact settings from this saved run if available; fail on incompatible horizon.
    run_dir=csv_path.parent.parent if csv_path.parent.name=="detailed_prediction_diagnostics" else csv_path.parent
    cfg_path=run_dir/"study_config.json"
    ntrain,nagents,step=args.train_scenes,args.agents,args.step
    if cfg_path.is_file():
        cfg=json.loads(cfg_path.read_text(encoding="utf-8"))
        ntrain=int(cfg.get("train_scenes",ntrain));nagents=int(cfg.get("agents",nagents));step=float(cfg.get("step",step))
        if cfg.get("history_times_s",[0,.4,.8,1.2,1.6,2.0]) != [0,.4,.8,1.2,1.6,2.0]:
            raise ValueError("Non-standard history times; stop instead of misaligning scenes")
        if cfg.get("future_times_s",[2.4,2.8,3.2,3.6,4.0]) != [2.4,2.8,3.2,3.6,4.0]:
            raise ValueError("Non-standard future times; stop instead of misaligning scenes")
    reconstruct_features(rows,ntrain,nagents,step)
    out=csv_path.parent/"scene_feature_analysis"
    out.mkdir(exist_ok=True)
    csv_write(out/"scene_features.csv",rows)
    corrs=correlations(rows)
    csv_write(out/"feature_correlations.csv",corrs)
    figs=[save_plot_correlations(corrs,out)]
    for feature in ("history_turn_deg","history_min_agent_distance","history_oracle_social_magnitude"):
        figs.append(save_plot_scatter(rows,feature,FEATURES[feature],out))
    write_report(out,csv_path,rows,corrs,ntrain,nagents,step)
    print(f"\nFiles saved under {out}:")
    for f in sorted(out.iterdir()): print("  "+f.name)
    if args.show: plt.show()
    else:
        for fig in figs: plt.close(fig)

if __name__=="__main__": main()
