"""NEW motion scenarios for the EXISTING seven Social ODE architectures.

Baseline is the exact original first-order ground-truth field. Other motions use
second-order inertial dynamics with per-scene latent velocity/turn-rate/acceleration.
The learner sees only xy history (first six frames); no hidden parameters leak.
Everything is deterministic given (seed, motion, N, density_mode).
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn

from synthetic_data import GroundTruthField, sample_scenes
from social_model_v03 import rk4_fixed

ALL_MOTIONS = ("baseline", "turning", "accelerating", "mixed")


class SecondOrderField(nn.Module):
    """dx/dt=v, dv/dt = drag + turning + acceleration + social repulsion.

    Parameters in [B,N,1] are FIXED properties of synthetic agents, sampled
    before integration. They are NOT supplied to the learned predictors.
    """
    def __init__(self, omega, accel, phase, steering, social_strength):
        super().__init__()
        self.register_buffer("omega", omega)
        self.register_buffer("accel", accel)
        self.register_buffer("phase", phase)
        self.register_buffer("steering", steering)
        self.social_strength = float(social_strength)

    def forward(self, t, state):
        p, v = state[..., :2], state[..., 2:]
        vrot = torch.stack((-v[..., 1], v[..., 0]), dim=-1)
        # Smooth, continuous acceleration/steering. Stronger curvature means
        # higher omega. Initial/desired directions vary by agent/scene.
        sin_force = self.accel * torch.sin(1.7 * t + self.phase) * self.steering
        acc = -0.15 * v + self.omega * vrot + sin_force
        n = p.shape[1]
        diff = p.unsqueeze(2) - p.unsqueeze(1)
        dist2 = (diff * diff).sum(-1, keepdim=True)
        # Repulsion has a localized interaction kernel and is averaged over N-1.
        repulsion = self.social_strength * torch.exp(-dist2 / (2 * 0.65 ** 2)) * diff / (dist2 + 0.09)
        eye = torch.eye(n, device=state.device, dtype=state.dtype).view(1, n, n, 1)
        acc = acc + (repulsion * (1-eye)).sum(2) / max(n-1, 1)
        return torch.cat([v, acc], dim=-1)


def generate_dataset(motion: str, count: int, n_agents: int, seed: int,
                     times: torch.Tensor, step: float, device: torch.device,
                     density_mode: str = "fixed-area") -> torch.Tensor:
    if motion not in ALL_MOTIONS:
        raise ValueError(f"Unknown motion {motion}")
    if density_mode not in ("fixed-area", "fixed-density"):
        raise ValueError("density-mode must be fixed-area or fixed-density")
    if count < 1 or n_agents < 2:
        raise ValueError("count >=1, n_agents >=2 required")
    p0 = sample_scenes(count, n_agents, seed).to(device)
    if density_mode == "fixed-density":
        # Pairwise initial separation approximately increases with scene area.
        p0 = p0 * math.sqrt(n_agents / 3)
    if motion == "baseline":
        return rk4_fixed(GroundTruthField().to(device), p0, times, step)

    rng = np.random.default_rng(seed + 31031)
    angles = rng.uniform(-np.pi, np.pi, (count, n_agents, 1)).astype('float32')
    speeds = rng.uniform(0.25, 0.65, (count, n_agents, 1)).astype('float32')
    v0_np = np.concatenate((np.cos(angles), np.sin(angles)), axis=-1) * speeds
    steering_np = np.concatenate((np.cos(angles), np.sin(angles)), axis=-1)
    phase_np = rng.uniform(-np.pi, np.pi, (count, n_agents, 1)).astype('float32')
    if motion == 'turning':
        turn_np = rng.uniform(0.60, 1.15, (count, n_agents, 1)).astype('float32')
        turn_np *= rng.choice([-1., 1.], size=turn_np.shape)
        accel_np = np.zeros_like(turn_np)
        social_strength = 0.26
    elif motion == 'accelerating':
        turn_np = rng.uniform(-0.15, 0.15, (count, n_agents, 1)).astype('float32')
        accel_np = rng.uniform(0.12, 0.28, (count, n_agents, 1)).astype('float32')
        social_strength = 0.26
    else:  # mixed
        turn_np = rng.uniform(0.30, 1.15, (count, n_agents, 1)).astype('float32')
        turn_np *= rng.choice([-1., 1.], size=turn_np.shape)
        accel_np = rng.uniform(0.08, 0.26, (count, n_agents, 1)).astype('float32')
        social_strength = 0.44
    def tensor(arr):
        return torch.as_tensor(np.asarray(arr, dtype=np.float32), device=device)
    field = SecondOrderField(tensor(turn_np), tensor(accel_np),
                            tensor(phase_np), tensor(steering_np), social_strength).to(device)
    state0 = torch.cat([p0, tensor(v0_np)], dim=-1)
    states = rk4_fixed(field, state0, times, step)
    return states[..., :2]
