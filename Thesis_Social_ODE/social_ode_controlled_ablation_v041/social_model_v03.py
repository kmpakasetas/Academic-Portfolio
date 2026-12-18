"""Stage v0.3: simplified, multi-agent Social Neural ODE.

Equation inspired by Eq. (7) of Wen et al. (ECCV 2022):
 dh_i/dt = f_theta(h_i) + sum_{j != i} a_i * k_theta(h_i,h_j) / (||h_i-h_j|| + epsilon)

Here h_i=(x_i,y_i) (NOT a 128-dimensional latent vector), a_i is estimated
from initial position rather than the paper's Spatio-Temporal Transformer,
and intensity is a learned 2D vector. This is NOT the full Social ODE model.
"""
from __future__ import annotations

import torch
from torch import nn


def make_mlp(n_in: int, n_out: int, width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, width), nn.Tanh(),
                         nn.Linear(width, width), nn.Tanh(),
                         nn.Linear(width, n_out))


class MultiAgentField(nn.Module):
    """ODE field for input [batch, n_agents, 2]. Trainable pair influences."""

    def __init__(self, width: int = 48, interaction: bool = True, epsilon: float = 0.15):
        super().__init__()
        if width < 4:
            raise ValueError('width must be >= 4')
        self.interaction = interaction
        self.epsilon = epsilon
        self.personal = make_mlp(2, 2, width)
        if interaction:
            self.intensity = make_mlp(4, 2, width)  # pair-conditioned VECTOR
            self.aggressiveness = nn.Sequential(nn.Linear(2, width // 2), nn.Tanh(),
                                                nn.Linear(width // 2, 2), nn.Sigmoid())
        self.anchor: torch.Tensor | None = None

    def set_initial_positions(self, anchor: torch.Tensor) -> None:
        if anchor.ndim != 3 or anchor.shape[-1] != 2:
            raise ValueError('anchor must have shape [scenes,agents,2]')
        self.anchor = anchor.detach()

    def forward(self, t: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if positions.ndim != 3 or positions.shape[-1] != 2:
            raise ValueError('positions must have shape [scenes,agents,2]')
        base = self.personal(positions)
        if not self.interaction:
            return base
        if self.anchor is None or self.anchor.shape != positions.shape:
            raise ValueError('call set_initial_positions(h0) before integration')
        n = positions.shape[1]
        if n == 1:
            return base
        i = positions.unsqueeze(2).expand(-1, -1, n, -1)  # [B,N,N,2]
        j = positions.unsqueeze(1).expand(-1, n, -1, -1)
        distances = torch.linalg.vector_norm(i - j, dim=-1, keepdim=True)
        pair_input = torch.cat((i, j), dim=-1)
        intensity = torch.tanh(self.intensity(pair_input)) * 0.6
        aggressiveness = 0.5 + self.aggressiveness(self.anchor)  # [B,N,2]
        social = intensity * aggressiveness.unsqueeze(2) / (distances + self.epsilon)
        eye = torch.eye(n, dtype=positions.dtype, device=positions.device).view(1, n, n, 1)
        social = social * (1.0 - eye)  # EXACT zero on diagonal, no self influence
        return base + social.sum(dim=2) / max(n - 1, 1)


def rk4_fixed(field: nn.Module, x0: torch.Tensor, times: torch.Tensor, step: float) -> torch.Tensor:
    """Differentiable RK4 for local smoke tests when torchdiffeq is unavailable.

    Used only with --gradient direct. User's installed torchdiffeq is preferred.
    """
    states = [x0]
    y = x0
    for a, b in zip(times[:-1], times[1:]):
        interval = float((b-a).detach())
        count = round(interval / step)
        if count < 1 or abs(count * step - interval) > 1e-4:
            raise ValueError('time intervals must be multiples of step')
        dt = (b-a) / count
        for k in range(count):
            t = a + k * dt
            k1 = field(t, y)
            k2 = field(t + dt / 2, y + dt*k1/2)
            k3 = field(t + dt / 2, y + dt*k2/2)
            k4 = field(t + dt, y + dt*k3)
            y = y + dt * (k1 + 2*k2 + 2*k3 + k4) / 6
        states.append(y)
    return torch.stack(states, dim=0)


def integrate(field: MultiAgentField, initial: torch.Tensor, times: torch.Tensor,
              gradient: str, step: float) -> torch.Tensor:
    field.set_initial_positions(initial)
    if gradient not in ('adjoint', 'direct'):
        raise ValueError('gradient must be adjoint or direct')
    try:
        from torchdiffeq import odeint, odeint_adjoint
    except ImportError as exc:
        if gradient == 'adjoint':
            raise RuntimeError('Adjoint requires torchdiffeq. Run: py -m pip install -r requirements.txt') from exc
        return rk4_fixed(field, initial, times, step)
    kwargs = dict(method='rk4', options={'step_size': step})
    if gradient == 'adjoint':
        return odeint_adjoint(field, initial, times, adjoint_method='rk4',
                              adjoint_options={'step_size': step}, **kwargs)
    return odeint(field, initial, times, **kwargs)
