"""Dependency-light core checks, plus adjoint tests if torchdiffeq is installed."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from neural_ode_demo import (
    NeuralVectorField, true_trajectory, make_initial_states, solve_ode,
)


class TestCore(unittest.TestCase):
    def test_analytic_initial_state(self):
        h0 = make_initial_states(8, 42)
        times = torch.linspace(0, 3, 16)
        gt = true_trajectory(h0, times)
        self.assertEqual(tuple(gt.shape), (16, 8, 2))
        self.assertTrue(torch.allclose(gt[0], h0, atol=1e-6))
        self.assertTrue(torch.all(torch.linalg.vector_norm(gt[-1], dim=-1) <
                                  torch.linalg.vector_norm(gt[0], dim=-1)))

    def test_neural_field_dimensions(self):
        vf = NeuralVectorField(16)
        self.assertEqual(tuple(vf(torch.tensor(0.0), torch.ones(5, 2)).shape), (5, 2))

    def test_train_holdout_separate(self):
        states = make_initial_states(25, 42)
        self.assertFalse(torch.any(torch.all(states[:-1] == states[-1], dim=1)))

    def test_adjoint_and_direct_gradients(self):
        try:
            import torchdiffeq  # noqa: F401
        except ImportError:
            self.skipTest("torchdiffeq isn't installed in this test environment")
        torch.manual_seed(2)
        times = torch.linspace(0, 0.8, 5)
        h0 = make_initial_states(4, 11)
        field = NeuralVectorField(8)
        output_direct = solve_ode(field, h0, times, "direct", 0.1)
        loss_direct = output_direct.square().mean()
        grad_direct = torch.autograd.grad(loss_direct, tuple(field.parameters()))
        output_adjoint = solve_ode(field, h0, times, "adjoint", 0.1)
        loss_adjoint = output_adjoint.square().mean()
        grad_adjoint = torch.autograd.grad(loss_adjoint, tuple(field.parameters()))
        self.assertTrue(torch.allclose(output_direct, output_adjoint, atol=1e-5))
        for gd, ga in zip(grad_direct, grad_adjoint):
            self.assertTrue(torch.allclose(gd, ga, atol=1e-3, rtol=1e-2))


if __name__ == "__main__":
    unittest.main()
