"""Synthetic interacting trajectories: deliberately known dynamics, not road data."""
from __future__ import annotations
import math
import numpy as np
import torch
from social_model_v03 import rk4_fixed


def sample_scenes(count: int, n_agents: int, seed: int) -> torch.Tensor:
    if count < 1 or n_agents < 2:
        raise ValueError('Need >=1 scene and >=2 interacting agents')
    rng = np.random.default_rng(seed)
    scenes = []
    for _ in range(count):
        coordinates = []
        for _agent in range(n_agents):
            for _attempt in range(600):
                candidate = rng.uniform(-1.1, 1.1, 2)
                if all(np.linalg.norm(candidate - previous) > 0.30 for previous in coordinates):
                    coordinates.append(candidate)
                    break
            else:
                raise RuntimeError('Scene sampling failed; reduce --agents')
        scenes.append(coordinates)
    return torch.as_tensor(np.array(scenes, dtype=np.float32))


class GroundTruthField(torch.nn.Module):
    """Rotation + damping + smooth pairwise repulsion (not revealed to learner)."""
    def forward(self, t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        x, y = h[..., 0], h[..., 1]
        base = torch.stack((-0.10*x - 0.72*y, 0.72*x - 0.10*y), dim=-1)
        n = h.shape[1]
        diff = h.unsqueeze(2) - h.unsqueeze(1)
        dist_sq = (diff**2).sum(dim=-1, keepdim=True)
        repulsion = 0.40 * torch.exp(-dist_sq / (2*1.0**2)) * diff / (dist_sq + 0.18)
        eye = torch.eye(n, dtype=h.dtype, device=h.device).view(1, n, n, 1)
        repulsion = repulsion * (1-eye)
        return base + repulsion.sum(dim=2) / (n-1)


def make_dataset(n_train: int, n_test: int, n_agents: int, times: torch.Tensor,
                 step: float, seed: int, device: torch.device):
    train_x0 = sample_scenes(n_train, n_agents, seed).to(device)
    test_x0 = sample_scenes(n_test, n_agents, seed + 999).to(device)
    oracle = GroundTruthField().to(device)
    with torch.no_grad():
        train_y = rk4_fixed(oracle, train_x0, times, step)
        test_y = rk4_fixed(oracle, test_x0, times, step)
    return (train_x0, train_y), (test_x0, test_y)
