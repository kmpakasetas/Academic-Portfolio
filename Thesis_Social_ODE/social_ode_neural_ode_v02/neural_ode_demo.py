"""Educational *single-agent* Neural ODE with direct / adjoint gradients.

This is a learning milestone for Social ODE, NOT a reproduction of the
multi-agent encoder/decoder/VAE/latent-social terms from ECCV 2022.

Train: 24 synthetic trajectories, observed only on t=[0,3].
Test:  one held-out initial state, evaluated on t=[0,6].
ODE:   dh/dt = f_theta(h), h=(x,y); f_theta is a small neural network.

Usage:
    py neural_ode_demo.py --gradient adjoint
    py neural_ode_demo.py --gradient direct --output results/direct
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")  # Save figures reliably in Windows/headless environments.
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

# Toy dynamical system: a damped planar rotation. Units are arbitrary.
DAMPING = 0.12
ANGULAR_SPEED = 1.15


class NeuralVectorField(nn.Module):
    """Learns the derivative dh/dt. This is a NON-LATENT, single-agent demo."""

    def __init__(self, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 2),
        )

    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        # torchdiffeq needs signature f(t, h); autonomous system does not use t.
        return self.net(h)


def make_initial_states(n: int, seed: int) -> torch.Tensor:
    """Several radii and directions prevent memorizing one example trajectory."""
    if n < 2:
        raise ValueError("Need at least 2 trajectories: training + held-out test.")
    rng = np.random.default_rng(seed)
    angles = rng.uniform(-math.pi, math.pi, n)
    radii = rng.uniform(0.7, 1.6, n)
    xy = np.column_stack([radii * np.cos(angles), radii * np.sin(angles)])
    return torch.from_numpy(xy.astype(np.float32))


def true_trajectory(h0: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
    """Exact damped-rotation solution; [T, N, 2], no neural network involved."""
    tt = times.reshape(-1, 1)
    c = torch.cos(ANGULAR_SPEED * tt)
    s = torch.sin(ANGULAR_SPEED * tt)
    d = torch.exp(-DAMPING * tt)
    x0, y0 = h0[:, 0][None, :], h0[:, 1][None, :]
    x = d * (c * x0 - s * y0)
    y = d * (s * x0 + c * y0)
    return torch.stack((x, y), dim=-1)


def solve_ode(
    field: NeuralVectorField,
    h0: torch.Tensor,
    times: torch.Tensor,
    gradient: str,
    step: float,
) -> torch.Tensor:
    """Same RK4 forward integrator, different backward gradient computation."""
    try:
        from torchdiffeq import odeint, odeint_adjoint
    except ImportError as exc:
        raise RuntimeError(
            "Missing torchdiffeq. Install with: py -m pip install -r requirements.txt"
        ) from exc

    options = {"step_size": step}
    if gradient == "adjoint":
        return odeint_adjoint(
            field, h0, times, method="rk4", options=options,
            adjoint_method="rk4", adjoint_options={"step_size": step},
        )
    if gradient == "direct":
        return odeint(field, h0, times, method="rk4", options=options)
    raise ValueError(f"Unsupported gradient method: {gradient}")


def save_plots(
    output: Path,
    eval_times: np.ndarray,
    actual: np.ndarray,
    predicted: np.ndarray,
    losses: list[float],
    train_until: float,
) -> None:
    """Plot only a HELD-OUT trajectory, never a training example."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(actual[:, 0], actual[:, 1], label="Ground truth", linewidth=2.4)
    axes[0].plot(predicted[:, 0], predicted[:, 1], "--", label="Neural ODE prediction", linewidth=2)
    axes[0].scatter(*actual[0], marker="o", s=58, label="Start")
    axes[0].scatter(*actual[-1], marker="x", s=70, label="True end")
    axes[0].axis("equal")
    axes[0].grid(alpha=0.25)
    axes[0].set(xlabel="x (synthetic units)", ylabel="y (synthetic units)",
                title="New initial state (not seen during training)")
    axes[0].legend(fontsize=8)

    axes[1].plot(eval_times, actual[:, 0], label="True x")
    axes[1].plot(eval_times, predicted[:, 0], "--", label="Predicted x")
    axes[1].plot(eval_times, actual[:, 1], label="True y")
    axes[1].plot(eval_times, predicted[:, 1], "--", label="Predicted y")
    axes[1].axvline(train_until, linestyle=":", color="gray", label="Training time cutoff")
    axes[1].set(xlabel="Time (s)", ylabel="Coordinate (synthetic units)",
                title="Time series and extrapolation")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Neural ODE — held-out trajectory")
    fig.tight_layout()
    fig.savefig(output / "trajectory.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(losses) + 1), losses)
    ax.set(xlabel="Epoch", ylabel="Training MSE", title="Neural ODE training loss")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "training_loss.png", dpi=170)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict:
    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1")
    if args.n_train < 2:
        raise ValueError("--n-train must be >= 2")
    if args.step <= 0:
        raise ValueError("--step must be positive")
    if args.train_until <= 0 or args.eval_until <= args.train_until:
        raise ValueError("Need 0 < --train-until < --eval-until")
    if args.hidden < 2:
        raise ValueError("--hidden must be >= 2")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    # Small neural network + small batches: avoid unnecessary thread overhead.
    torch.set_num_threads(min(4, torch.get_num_threads()))

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; use --device cpu.")
    output = Path(args.output or f"results/{args.gradient}")
    output.mkdir(parents=True, exist_ok=True)

    # Include both endpoint times despite possible floating point rounding.
    n_train_steps = int(round(args.train_until / args.step))
    n_eval_steps = int(round(args.eval_until / args.step))
    if not math.isclose(n_train_steps * args.step, args.train_until, abs_tol=1e-6):
        raise ValueError("--train-until must be divisible by --step")
    if not math.isclose(n_eval_steps * args.step, args.eval_until, abs_tol=1e-6):
        raise ValueError("--eval-until must be divisible by --step")
    train_t = torch.linspace(0.0, args.train_until, n_train_steps + 1, device=device)
    eval_t = torch.linspace(0.0, args.eval_until, n_eval_steps + 1, device=device)

    initial_states = make_initial_states(args.n_train + 1, args.seed).to(device)
    train_x0 = initial_states[:args.n_train]
    heldout_x0 = initial_states[args.n_train:]
    train_target = true_trajectory(train_x0, train_t)
    eval_target = true_trajectory(heldout_x0, eval_t)

    field = NeuralVectorField(hidden=args.hidden).to(device)
    optimizer = torch.optim.Adam(field.parameters(), lr=args.lr)
    losses: list[float] = []
    print(f"Training with {args.gradient.upper()} gradients on {device} ...", flush=True)
    print(f"Train: {args.n_train} trajectories, t=0..{args.train_until}s; "
          f"hold-out: 1 new initial state, t=0..{args.eval_until}s", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        predictions = solve_ode(field, train_x0, train_t, args.gradient, args.step)
        loss = torch.mean((predictions - train_target) ** 2)
        if not torch.isfinite(loss):
            raise RuntimeError("Training loss is NaN/Inf; try a lower --lr.")
        loss.backward()  # odeint_adjoint invokes its custom adjoint backward here.
        torch.nn.utils.clip_grad_norm_(field.parameters(), max_norm=10.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if epoch == 1 or epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            print(f"Epoch {epoch:4d}/{args.epochs} | MSE={losses[-1]:.7f}", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_seconds = time.perf_counter() - start
    peak_gpu_memory_mb = (
        torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda" else None
    )

    # Inference never uses the supervised target or an encoder; starts from h(0).
    field.eval()
    with torch.no_grad():
        forecast = solve_ode(field, heldout_x0, eval_t, "direct", args.step)

    error = torch.linalg.vector_norm(forecast - eval_target, dim=-1)[:, 0]
    train_mask = eval_t <= args.train_until + 1e-6
    future_mask = eval_t > args.train_until + 1e-6
    heldout_observed_ade = float(error[train_mask].mean().cpu())
    heldout_future_ade = float(error[future_mask].mean().cpu())
    heldout_future_fde = float(error[-1].cpu())
    # These metrics are in synthetic units, not meters, and not inD/highD/rounD scores.
    metrics = {
        "gradient": args.gradient,
        "model": "single_agent_2d_mlp_neural_ode_no_encoder",
        "note": "Not the multi-agent Social ODE from ECCV 2022",
        "seed": args.seed,
        "epochs": args.epochs,
        "n_train": args.n_train,
        "hidden": args.hidden,
        "train_time_seconds": args.train_until,
        "eval_time_seconds": args.eval_until,
        "integration_step_seconds": args.step,
        "training_seconds": round(training_seconds, 3),
        "peak_gpu_memory_mb": (
            round(peak_gpu_memory_mb, 3) if peak_gpu_memory_mb is not None else None
        ),
        "final_train_mse": losses[-1],
        "heldout_ade_t0_to_train_end": heldout_observed_ade,
        "heldout_ade_extrapolation": heldout_future_ade,
        "heldout_fde_at_eval_end": heldout_future_fde,
        "metric_units": "synthetic coordinate units",
    }
    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    torch.save({"state_dict": field.state_dict(), "hidden": args.hidden,
                "seed": args.seed}, output / "neural_ode_weights.pt")

    eval_np = eval_t.detach().cpu().numpy()
    target_np = eval_target[:, 0].detach().cpu().numpy()
    pred_np = forecast[:, 0].detach().cpu().numpy()
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("time_s", "true_x", "true_y", "pred_x", "pred_y", "phase"))
        for t, gt, pr in zip(eval_np, target_np, pred_np):
            writer.writerow((float(t), float(gt[0]), float(gt[1]), float(pr[0]),
                             float(pr[1]), "extrapolation" if t > args.train_until + 1e-6 else "interpolation_range"))
    save_plots(output, eval_np, target_np, pred_np, losses, args.train_until)
    print("\nCompleted!", flush=True)
    print(f"Training seconds: {training_seconds:.2f}", flush=True)
    print(f"Held-out ADE on extrapolation: {heldout_future_ade:.5f} synthetic units", flush=True)
    print(f"Held-out FDE at t={args.eval_until}: {heldout_future_fde:.5f} synthetic units", flush=True)
    print(f"Results saved to: {output.resolve()}", flush=True)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Single-agent Neural ODE with adjoint/direct gradients")
    p.add_argument("--gradient", choices=("adjoint", "direct"), default="adjoint")
    p.add_argument("--epochs", type=int, default=220)
    p.add_argument("--n-train", type=int, default=24)
    p.add_argument("--hidden", type=int, default=48)
    p.add_argument("--lr", type=float, default=0.015)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-until", type=float, default=3.0)
    p.add_argument("--eval-until", type=float, default=6.0)
    p.add_argument("--step", type=float, default=0.2)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", default=None)
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())
