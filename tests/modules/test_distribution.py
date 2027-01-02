# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for distribution modules."""

import math
import torch

import pytest

from rsl_rl.modules import MLP, SquashedGaussianDistribution
from rsl_rl.modules.distribution import BetaDistribution, GaussianDistribution, HeteroscedasticGaussianDistribution


class TestGaussianDistribution:
    """Tests for ``GaussianDistribution``."""

    def test_log_prob_standard_normal(self) -> None:
        """log_prob at the mean of N(0,1) should equal -0.5*log(2*pi) per dimension, summed."""
        dim = 4
        dist = GaussianDistribution(output_dim=dim, init_std=1.0, std_type="scalar")
        mean = torch.zeros(1, dim)
        dist.update(mean)

        log_p = dist.log_prob(torch.zeros(1, dim))
        expected = -0.5 * math.log(2 * math.pi) * dim
        assert torch.allclose(log_p, torch.tensor([expected]), atol=1e-5)

    def test_log_prob_nonzero_mean(self) -> None:
        """log_prob should decrease as the sample moves away from the mean."""
        dist = GaussianDistribution(output_dim=2, init_std=1.0, std_type="scalar")
        mean = torch.tensor([[3.0, 3.0]])
        dist.update(mean)

        lp_at_mean = dist.log_prob(mean)
        lp_far = dist.log_prob(mean + 5.0)
        assert lp_at_mean > lp_far, "log_prob should be higher at the mean"

    def test_entropy_analytical(self) -> None:
        """Entropy should match the analytical formula 0.5 * sum(log(2*pi*e*std^2))."""
        dim = 3
        std_val = 2.0
        dist = GaussianDistribution(output_dim=dim, init_std=std_val, std_type="scalar")
        dist.update(torch.zeros(1, dim))

        expected = 0.5 * dim * math.log(2 * math.pi * math.e * std_val**2)
        assert torch.allclose(dist.entropy, torch.tensor([expected]), atol=1e-4)

    def test_kl_divergence_analytical(self) -> None:
        """KL(N(0,1) || N(mu,sigma)) should match the closed-form KL for univariate Gaussians."""
        dist = GaussianDistribution(output_dim=1, init_std=1.0, std_type="scalar")
        mu_old, sigma_old = 0.0, 1.0
        mu_new, sigma_new = 1.0, 2.0

        old_params = (torch.tensor([[mu_old]]), torch.tensor([[sigma_old]]))
        new_params = (torch.tensor([[mu_new]]), torch.tensor([[sigma_new]]))

        kl = dist.kl_divergence(old_params, new_params)

        # Analytical KL: log(s2/s1) + (s1^2 + (m1-m2)^2) / (2*s2^2) - 0.5
        expected = math.log(sigma_new / sigma_old) + (sigma_old**2 + (mu_old - mu_new) ** 2) / (2 * sigma_new**2) - 0.5
        assert torch.allclose(kl, torch.tensor([expected]), atol=1e-5)

    def test_kl_divergence_identical_is_zero(self) -> None:
        """KL(p || p) should be zero."""
        dist = GaussianDistribution(output_dim=4, init_std=1.5, std_type="scalar")
        params = (torch.zeros(1, 4), torch.full((1, 4), 1.5))
        kl = dist.kl_divergence(params, params)
        assert torch.allclose(kl, torch.zeros(1), atol=1e-6)

    def test_scalar_vs_log_std_equivalence(self) -> None:
        """Scalar and log parameterizations should give identical results for the same effective std."""
        dim = 3
        std_val = 1.5
        dist_scalar = GaussianDistribution(output_dim=dim, init_std=std_val, std_type="scalar")
        dist_log = GaussianDistribution(output_dim=dim, init_std=std_val, std_type="log")

        mean = torch.randn(2, dim)
        dist_scalar.update(mean)
        dist_log.update(mean)

        sample_point = torch.randn(2, dim)

        assert torch.allclose(dist_scalar.log_prob(sample_point), dist_log.log_prob(sample_point), atol=1e-5)
        assert torch.allclose(dist_scalar.entropy, dist_log.entropy, atol=1e-5)

    def test_log_prob_gradient_flows_to_mean(self) -> None:
        """log_prob should allow gradient flow back to the distribution mean."""
        dim = 3
        dist = GaussianDistribution(output_dim=dim, init_std=1.0, std_type="scalar")
        mean = torch.randn(1, dim, requires_grad=True)
        dist.update(mean)

        sample = dist.sample().detach()
        log_p = dist.log_prob(sample)
        log_p.sum().backward()
        assert mean.grad is not None, "Gradient should flow from log_prob to mean"
        assert not torch.all(mean.grad == 0), "Gradient should be non-zero"

    def test_std_clamped_to_range_scalar(self) -> None:
        """The std should be clamped to both bounds of std_range for std_type='scalar'."""
        dim = 2
        std_range = (0.1, 2.0)
        # Above the upper bound.
        dist_high = GaussianDistribution(output_dim=dim, init_std=10.0, std_type="scalar", std_range=std_range)
        dist_high.update(torch.zeros(1, dim))
        assert torch.allclose(dist_high.std, torch.full((1, dim), std_range[1]), atol=1e-6)
        # Below the lower bound.
        dist_low = GaussianDistribution(output_dim=dim, init_std=0.01, std_type="scalar", std_range=std_range)
        dist_low.update(torch.zeros(1, dim))
        assert torch.allclose(dist_low.std, torch.full((1, dim), std_range[0]), atol=1e-6)

    def test_std_clamped_to_range_log(self) -> None:
        """The std should be clamped to both bounds of std_range for std_type='log'."""
        dim = 2
        std_range = (0.1, 2.0)
        # Above the upper bound.
        dist_high = GaussianDistribution(output_dim=dim, init_std=10.0, std_type="log", std_range=std_range)
        dist_high.update(torch.zeros(1, dim))
        assert torch.allclose(dist_high.std, torch.full((1, dim), std_range[1]), atol=1e-6)
        # Below the lower bound.
        dist_low = GaussianDistribution(output_dim=dim, init_std=0.01, std_type="log", std_range=std_range)
        dist_low.update(torch.zeros(1, dim))
        assert torch.allclose(dist_low.std, torch.full((1, dim), std_range[0]), atol=1e-6)

    def test_std_range_min_floor(self) -> None:
        """The minimum of std_range should be floored to 1e-6 for numerical stability."""
        dist = GaussianDistribution(output_dim=2, init_std=1.0, std_type="scalar", std_range=(0.0, 10.0))
        assert dist.std_range[0] == 1e-6

    def test_learn_std_scalar(self) -> None:
        """learn_std should control whether the scalar std parameter is learnable."""
        dim = 3
        init_std = 0.7
        # learn_std=True: parameter is trainable and receives non-zero gradient.
        dist_learn = GaussianDistribution(output_dim=dim, init_std=init_std, std_type="scalar", learn_std=True)
        assert dist_learn.std_param.requires_grad is True
        dist_learn.update(torch.randn(2, dim))
        sample = dist_learn.sample().detach()
        dist_learn.log_prob(sample).sum().backward()
        assert dist_learn.std_param.grad is not None and not torch.all(dist_learn.std_param.grad == 0)
        # learn_std=False: parameter is frozen and receives no gradient.
        dist_fixed = GaussianDistribution(output_dim=dim, init_std=init_std, std_type="scalar", learn_std=False)
        assert dist_fixed.std_param.requires_grad is False
        mean = torch.randn(2, dim, requires_grad=True)
        dist_fixed.update(mean)
        sample = dist_fixed.sample().detach()
        dist_fixed.log_prob(sample).sum().backward()
        assert dist_fixed.std_param.grad is None, "Non-learnable std should not receive gradients"
        assert torch.allclose(dist_fixed.std_param, torch.full((dim,), init_std), atol=1e-6)

    def test_learn_std_log(self) -> None:
        """learn_std should control whether the log std parameter is learnable."""
        dim = 3
        init_std = 0.7
        # learn_std=True: parameter is trainable and receives non-zero gradient.
        dist_learn = GaussianDistribution(output_dim=dim, init_std=init_std, std_type="log", learn_std=True)
        assert dist_learn.log_std_param.requires_grad is True
        dist_learn.update(torch.randn(2, dim))
        sample = dist_learn.sample().detach()
        dist_learn.log_prob(sample).sum().backward()
        assert dist_learn.log_std_param.grad is not None and not torch.all(dist_learn.log_std_param.grad == 0)
        # learn_std=False: parameter is frozen and receives no gradient.
        dist_fixed = GaussianDistribution(output_dim=dim, init_std=init_std, std_type="log", learn_std=False)
        assert dist_fixed.log_std_param.requires_grad is False
        mean = torch.randn(2, dim, requires_grad=True)
        dist_fixed.update(mean)
        sample = dist_fixed.sample().detach()
        dist_fixed.log_prob(sample).sum().backward()
        assert dist_fixed.log_std_param.grad is None, "Non-learnable log std should not receive gradients"
        assert torch.allclose(dist_fixed.log_std_param, torch.log(torch.full((dim,), init_std)), atol=1e-6)

    @pytest.mark.parametrize("std_type", ["scalar", "log"])
    def test_float16_update_clamps_without_overflow_or_underflow(self, std_type: str) -> None:
        """float16 updates keep std, log_prob, entropy, kl_divergence, and gradients finite under default std_range."""
        dim = 3
        dist = GaussianDistribution(output_dim=dim, init_std=1.0, std_type=std_type).half()
        dist.update(torch.zeros(2, dim, dtype=torch.float16))
        assert torch.isfinite(dist.std).all()
        assert (dist.std > 0).all()
        sample = dist.sample()
        log_p = dist.log_prob(sample)
        entropy = dist.entropy
        kl = dist.kl_divergence(dist.params, (torch.zeros(2, dim, dtype=torch.float16), dist.std))
        assert torch.isfinite(sample).all()
        assert torch.isfinite(log_p).all()
        assert torch.isfinite(entropy).all()
        assert torch.isfinite(kl).all()
        log_p.sum().backward()
        param = dist.std_param if std_type == "scalar" else dist.log_std_param
        assert param.grad is not None and torch.isfinite(param.grad).all()

        with torch.no_grad():
            param.copy_(torch.tensor([1e-5, 1.0, 20.0], dtype=torch.float16))
        dist.update(torch.zeros(2, dim, dtype=torch.float16))
        assert torch.isfinite(dist.std).all()
        assert torch.isfinite(dist.log_prob(torch.zeros(2, dim, dtype=torch.float16))).all()
        assert torch.isfinite(dist.entropy).all()


class TestHeteroscedasticGaussianDistribution:
    """Tests for ``HeteroscedasticGaussianDistribution``."""

    def test_update_splits_mean_and_std(self) -> None:
        """update() should parse MLP output into separate mean and std."""
        dim = 4
        dist = HeteroscedasticGaussianDistribution(output_dim=dim, init_std=1.0, std_type="scalar")

        mean_val = torch.randn(2, dim)
        std_val = torch.abs(torch.randn(2, dim)) + 0.1
        mlp_output = torch.stack([mean_val, std_val], dim=-2)

        dist.update(mlp_output)
        assert torch.allclose(dist.mean, mean_val, atol=1e-6)
        assert torch.allclose(dist.std, std_val, atol=1e-6)

    def test_deterministic_output_returns_mean(self) -> None:
        """deterministic_output() should extract the mean from the MLP output."""
        dim = 3
        dist = HeteroscedasticGaussianDistribution(output_dim=dim, init_std=1.0, std_type="scalar")

        mean_val = torch.tensor([[1.0, 2.0, 3.0]])
        std_val = torch.tensor([[0.5, 0.5, 0.5]])
        mlp_output = torch.stack([mean_val, std_val], dim=-2)

        result = dist.deterministic_output(mlp_output)
        assert torch.allclose(result, mean_val)

    def test_log_std_parameterization(self) -> None:
        """With std_type='log', the second slice should be treated as log(std)."""
        dim = 2
        dist = HeteroscedasticGaussianDistribution(output_dim=dim, init_std=1.0, std_type="log")

        mean_val = torch.zeros(1, dim)
        log_std_val = torch.zeros(1, dim)  # log(1) = 0, so std = 1
        mlp_output = torch.stack([mean_val, log_std_val], dim=-2)

        dist.update(mlp_output)
        assert torch.allclose(dist.std, torch.ones(1, dim), atol=1e-6)

    def test_input_dim_is_pair(self) -> None:
        """input_dim should be [2, output_dim] to accommodate mean and std."""
        dim = 5
        dist = HeteroscedasticGaussianDistribution(output_dim=dim)
        assert dist.input_dim == [2, dim]

    def test_std_clamped_to_range_scalar(self) -> None:
        """The state-dependent std should be clamped to std_range for std_type='scalar'."""
        dim = 3
        dist = HeteroscedasticGaussianDistribution(
            output_dim=dim, init_std=1.0, std_type="scalar", std_range=(0.1, 2.0)
        )

        mean_val = torch.zeros(1, dim)
        std_val = torch.tensor([[10.0, 0.01, 1.0]])  # above, below, inside
        mlp_output = torch.stack([mean_val, std_val], dim=-2)

        dist.update(mlp_output)
        expected = torch.tensor([[2.0, 0.1, 1.0]])
        assert torch.allclose(dist.std, expected, atol=1e-6)

    def test_std_clamped_to_range_log(self) -> None:
        """The state-dependent std should be clamped to std_range for std_type='log'."""
        dim = 3
        dist = HeteroscedasticGaussianDistribution(output_dim=dim, init_std=1.0, std_type="log", std_range=(0.1, 2.0))

        mean_val = torch.zeros(1, dim)
        # log values: log(10) above, log(0.01) below, log(1) inside
        log_std_val = torch.log(torch.tensor([[10.0, 0.01, 1.0]]))
        mlp_output = torch.stack([mean_val, log_std_val], dim=-2)

        dist.update(mlp_output)
        expected = torch.tensor([[2.0, 0.1, 1.0]])
        assert torch.allclose(dist.std, expected, atol=1e-6)

    def test_std_range_min_floor(self) -> None:
        """The minimum of std_range should be floored to 1e-6 for numerical stability."""
        dist = HeteroscedasticGaussianDistribution(output_dim=2, init_std=1.0, std_type="scalar", std_range=(0.0, 10.0))
        assert dist.std_range[0] == 1e-6

    @pytest.mark.parametrize("std_type", ["scalar", "log"])
    def test_float16_update_clamps_without_overflow_or_underflow(self, std_type: str) -> None:
        """float16 heteroscedastic updates clamp extreme std and log_std inputs to finite positive bounds."""
        dim = 3
        dist = HeteroscedasticGaussianDistribution(output_dim=dim, init_std=1.0, std_type=std_type)
        mean = torch.zeros(1, dim, dtype=torch.float16)
        raw_std = torch.tensor([[-5.0, 1.0, 20.0]], dtype=torch.float16)
        mlp_output = torch.stack([mean, raw_std], dim=-2).requires_grad_(True)

        dist.update(mlp_output)
        assert torch.isfinite(dist.std).all()
        assert (dist.std > 0).all()
        log_p = dist.log_prob(torch.zeros(1, dim, dtype=torch.float16))
        assert torch.isfinite(log_p).all()
        assert torch.isfinite(dist.entropy).all()
        log_p.sum().backward()
        assert mlp_output.grad is not None and torch.isfinite(mlp_output.grad).all()


class TestBetaDistribution:
    """Tests for ``BetaDistribution``."""

    def test_alpha_beta_greater_than_one(self) -> None:
        """After update(), alpha and beta should both be strictly greater than 1."""
        dist = BetaDistribution(output_dim=4)
        dist.update(torch.randn(8, 2, 4))
        assert (dist._alpha > 1.0).all()
        assert (dist._beta > 1.0).all()

    def test_samples_within_action_range(self) -> None:
        """Samples should lie within the specified action_range."""
        dist = BetaDistribution(output_dim=4, action_range=(-1.0, 1.0))
        dist.update(torch.randn(64, 2, 4))
        samples = dist.sample()
        assert (samples >= -1.0).all() and (samples <= 1.0).all()

    def test_log_prob_unit_range_matches_torch(self) -> None:
        """With action_range (0, 1), log_prob should match torch.distributions.Beta directly."""
        dim = 3
        dist = BetaDistribution(output_dim=dim, action_range=(0.0, 1.0))
        mlp_output = torch.randn(4, 2, dim)
        dist.update(mlp_output)

        samples = dist.sample().clamp(1e-6, 1.0 - 1e-6)
        expected = torch.distributions.Beta(dist._alpha, dist._beta).log_prob(samples).sum(dim=-1)
        assert torch.allclose(dist.log_prob(samples), expected, atol=1e-5)

    def test_log_prob_jacobian_correction(self) -> None:
        """log_prob with a scaled action_range should differ from the unscaled case by log(scale) per dimension."""
        dim = 3
        scale = 2.0
        dist_unit = BetaDistribution(output_dim=dim, action_range=(0.0, 1.0))
        dist_scaled = BetaDistribution(output_dim=dim, action_range=(0.0, scale))

        mlp_output = torch.randn(4, 2, dim)
        dist_unit.update(mlp_output)
        dist_scaled.update(mlp_output)

        unit_samples = dist_unit.sample().clamp(1e-6, 1.0 - 1e-6)
        scaled_samples = unit_samples * scale

        lp_unit = dist_unit.log_prob(unit_samples)
        lp_scaled = dist_scaled.log_prob(scaled_samples)
        # Change-of-variables: log p(y) = log p(x) - dim * log(scale)
        assert torch.allclose(lp_unit - dim * math.log(scale), lp_scaled, atol=1e-5)

    def test_deterministic_output_matches_module(self) -> None:
        """as_deterministic_output_module() should produce the same result as deterministic_output()."""
        dist = BetaDistribution(output_dim=4, action_range=(-1.0, 1.0))
        mlp_output = torch.randn(8, 2, 4)
        assert torch.allclose(dist.deterministic_output(mlp_output), dist.as_deterministic_output_module()(mlp_output))

    def test_log_prob_gradient_flows(self) -> None:
        """log_prob should allow gradient flow back through the MLP output."""
        dim = 3
        dist = BetaDistribution(output_dim=dim)
        mlp_output = torch.randn(4, 2, dim, requires_grad=True)
        dist.update(mlp_output)
        samples = dist.sample().detach()
        dist.log_prob(samples).sum().backward()
        assert mlp_output.grad is not None
        assert not torch.all(mlp_output.grad == 0)


def test_squashed_gaussian_per_dimension_ranges_and_sample_gradients() -> None:
    """Both density paths match a float64 change-of-variables reference and retain gradients."""
    distribution = SquashedGaussianDistribution(2, action_range=([-2.0, 1.0], [4.0, 3.0]))
    logits = torch.tensor([[[0.2, -0.3], [0.0, 0.1]]], requires_grad=True)
    distribution.update(logits)
    noise = torch.tensor([[0.5, -0.8]])
    actions = distribution.sample(noise)
    mean, std = (value.double() for value in distribution.params)
    z = mean + std * noise.double()
    reference = (
        torch.distributions.Normal(mean, std).log_prob(z)
        - torch.log1p(-z.tanh().square())
        - torch.tensor([3.0, 1.0], dtype=torch.float64).log()
    ).sum(-1)
    log_probs = distribution.log_prob(actions)
    torch.testing.assert_close(log_probs.double(), reference, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(distribution.log_prob(actions.clone()).double(), reference, atol=1e-6, rtol=1e-6)
    (actions.sum() + log_probs.sum()).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, (math.exp(-5.0), math.exp(2.0))),
        ({"std_range": (0.1, 2.0)}, (0.1, 2.0)),
        ({"std_range": (0.0, 2.0)}, (1e-6, 2.0)),
    ],
)
def test_squashed_gaussian_standard_deviation_range(kwargs: dict, expected: tuple[float, float]) -> None:
    """Configured bounds apply to standard deviations before squashing, preserving the default range."""
    distribution = SquashedGaussianDistribution(2, **kwargs)
    distribution.update(torch.tensor([[[0.0, 0.0], [-100.0, 100.0]]]))
    torch.testing.assert_close(distribution.std, torch.tensor([expected]))


@pytest.mark.parametrize("kwargs", [{}, {"std_range": (0.1, 2.0)}])
def test_squashed_gaussian_initial_standard_deviation(kwargs: dict) -> None:
    """The optional initialization sets the learned std head independently of its inputs."""
    distribution = SquashedGaussianDistribution(2, init_std=0.5, **kwargs)
    mlp = MLP(3, [2, 2], [8], "elu")
    distribution.init_mlp_weights(mlp)
    distribution.update(mlp(torch.randn(4, 3)))
    torch.testing.assert_close(distribution.std, torch.full((4, 2), 0.5))
