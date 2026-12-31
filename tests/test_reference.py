"""Tests for the NUTS runner and its diagnostics."""

import jax
import numpy as np
import pytest
from examples import brief_example, known_posterior_example

from programs.compile import forward_sample
from programs.grammar import GrammarConfig, validate
from programs.reference import Diagnostics, diagnostics, run_nuts

# %% NUTS runner


def normal_posterior(prior_loc, prior_scale, noise_scale, observations):
    """Mean and variance of a Normal latent given Normal observations centred on it (textbook formula)."""
    precision = 1 / prior_scale**2 + len(observations) / noise_scale**2
    mean = (prior_loc / prior_scale**2 + np.sum(observations) / noise_scale**2) / precision
    return mean, 1 / precision


def test_known_posterior_example_is_a_valid_program():
    assert validate(known_posterior_example(), GrammarConfig()) == []


def test_nuts_matches_the_known_posterior():
    data = {
        "y_mu": np.array([0.3, 1.9, 0.8, 2.4, 1.1, 0.2, 1.6, 0.9], dtype=np.float32),
        "y_z": np.array([-2.0, -1.2, -0.5, 0.0, 0.4, 1.0, 1.5, 2.5], dtype=np.float32),
    }
    mcmc = run_nuts(known_posterior_example(), data, jax.random.PRNGKey(0), num_warmup=500, num_samples=1000, num_chains=2)
    draws = mcmc.get_samples()
    assert {name: value.shape for name, value in draws.items()} == {"mu": (2000,), "z": (2000, 8)}

    mean, variance = normal_posterior(-1.0, 2.0, 1.0, data["y_mu"])  # 1.085 and 0.121
    assert draws["mu"].mean() == pytest.approx(mean, abs=0.05)
    assert draws["mu"].var() == pytest.approx(variance, rel=0.2)
    for i in range(8):
        mean, variance = normal_posterior(0.0, 1.0, 0.5, data["y_z"][i : i + 1])  # 0.8 * y_z[i] and 0.2
        assert draws["z"][:, i].mean() == pytest.approx(mean, abs=0.05), i
        assert draws["z"][:, i].var() == pytest.approx(variance, rel=0.2), i

    result = diagnostics(mcmc)
    assert result.passed
    assert result.max_rhat < 1.02
    assert result.divergence_fraction == 0.0


def test_brief_example_passes_diagnostics():
    program = brief_example()
    simulated = forward_sample(program, jax.random.PRNGKey(1), 1)
    data = {"y": simulated["y"][0]}
    mcmc = run_nuts(program, data, jax.random.PRNGKey(2), num_warmup=500, num_samples=500, num_chains=2)
    by_chain = mcmc.get_samples(group_by_chain=True)
    assert {name: value.shape for name, value in by_chain.items()} == {
        "mu": (2, 500),
        "sigma": (2, 500),
        "theta": (2, 500, 12),
    }
    assert (by_chain["sigma"] > 0).all()
    result = diagnostics(mcmc)
    assert isinstance(result, Diagnostics)
    assert result.passed, result


def test_same_key_gives_the_same_draws():
    data = {"y": np.zeros(12, dtype=np.float32)}
    first = run_nuts(brief_example(), data, jax.random.PRNGKey(5), num_warmup=50, num_samples=50, num_chains=2)
    again = run_nuts(brief_example(), data, jax.random.PRNGKey(5), num_warmup=50, num_samples=50, num_chains=2)
    assert np.array_equal(first.get_samples()["theta"], again.get_samples()["theta"])


# %% Diagnostics


class FakeRun:
    """Stands in for a finished NUTS run, so the draws and divergences can be chosen by hand."""

    def __init__(self, samples, n_divergent=0):
        self.samples = samples
        self.diverging = np.zeros(1000, dtype=bool)
        self.diverging[:n_divergent] = True

    def get_samples(self, group_by_chain=False):
        return self.samples

    def get_extra_fields(self):
        return {"diverging": self.diverging}


def agreeing(shape=(2, 500)):
    """Draws from the same distribution in every chain."""
    return np.random.default_rng(0).normal(size=shape)


def test_agreeing_chains_pass():
    result = diagnostics(FakeRun({"a": agreeing(), "b": agreeing((2, 500, 12))}))
    assert result.passed
    assert result.max_rhat == pytest.approx(1.0, abs=0.01)
    assert result.divergence_fraction == 0.0


def test_chains_that_disagree_fail():
    apart = agreeing() + np.array([[0.0], [5.0]])  # the second chain sits 5 higher
    result = diagnostics(FakeRun({"a": agreeing(), "b": apart}))
    assert not result.passed
    assert result.max_rhat > 2


def test_one_bad_item_of_a_plate_is_enough_to_fail():
    draws = agreeing((2, 500, 12))
    draws[1, :, 7] += 3
    result = diagnostics(FakeRun({"a": agreeing(), "b": draws}))
    assert not result.passed
    assert result.max_rhat > 1.5


def test_chains_that_drift_together_fail():
    # the chains agree with each other, but each one's second half differs from its first
    result = diagnostics(FakeRun({"a": agreeing() + np.linspace(0, 3, 500)}))
    assert not result.passed


def test_a_latent_that_never_moves_fails():
    result = diagnostics(FakeRun({"a": agreeing(), "b": np.ones((2, 500))}))
    assert not result.passed
    assert np.isnan(result.max_rhat)


@pytest.mark.parametrize("n_divergent, fraction, passed", [(0, 0.0, True), (10, 0.01, True), (11, 0.011, False)])
def test_more_than_one_percent_divergences_fail(n_divergent, fraction, passed):
    result = diagnostics(FakeRun({"a": agreeing()}, n_divergent))
    assert result.divergence_fraction == pytest.approx(fraction)
    assert result.passed == passed
