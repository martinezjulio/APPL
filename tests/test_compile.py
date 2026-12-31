"""Tests for the compiler: a grammar program becomes a NumPyro model."""

import random

import jax
import numpy as np
import pytest
from numpyro import handlers

from programs.compile import DISTS, LINKS, compile_program, forward_sample
from programs.grammar import (
    Dist,
    GrammarConfig,
    Link,
    Node,
    Plate,
    Program,
    Ref,
    n_tokens,
    sample_program,
    shape_hash,
    validate,
)

# %% Compiler


def brief_example():
    """The brief's example: mu and sigma are global, theta and y sit in a plate of 12."""
    nodes = [
        Node("mu", "latent", "Normal", {"loc": 0.0, "scale": 1.0}, None),
        Node("sigma", "latent", "HalfNormal", {"scale": 1.0}, None),
        Node("theta", "latent", "Normal", {"loc": Ref("mu", "identity", 0.0), "scale": Ref("sigma", "identity", 0.1)}, "p1"),
        Node("y", "observed", "Normal", {"loc": Ref("theta", "identity", 0.0), "scale": 0.5}, "p1"),
    ]
    program = Program(nodes, [Plate("p1", 12)], id="prog_000123")
    program.shape_hash = shape_hash(program)
    return program


def link_example():
    """A softplus link with floor 1.0, an identity link with floor 0.1 and a sigmoid link with floor 0.0."""
    nodes = [
        Node("g", "latent", "Normal", {"loc": 0.0, "scale": 1.0}, None),
        Node("z", "latent", "Gamma", {"concentration": Ref("g", "softplus", 1.0), "rate": 2.0}, "p1"),
        Node("count", "observed", "Poisson", {"rate": Ref("z", "identity", 0.1)}, "p1"),
        Node("flag", "observed", "Bernoulli", {"probs": Ref("g", "sigmoid", 0.0)}, "p1"),
    ]
    program = Program(nodes, [Plate("p1", 5)], id="links")
    program.shape_hash = shape_hash(program)
    return program


def run_once(program, fixed=None, data=None):
    """Run the compiled model once and return its sites (name -> record of what was sampled).

    `fixed` maps latent names to values they are forced to take.
    """
    model = compile_program(program)
    if fixed is not None:
        model = handlers.substitute(model, data=fixed)
    model = handlers.seed(model, jax.random.PRNGKey(0))
    return handlers.trace(model).get_trace(data)


def parameter(site, name):
    """A parameter of a site's distribution. Inside a plate NumPyro wraps the distribution."""
    distribution = site["fn"]
    distribution = getattr(distribution, "base_dist", distribution)
    return np.asarray(getattr(distribution, name))


def test_tables_cover_the_grammar():
    assert set(DISTS) == set(Dist)
    assert set(LINKS) == set(Link)


def test_examples_are_valid_programs():
    assert validate(brief_example(), GrammarConfig()) == []
    assert validate(link_example(), GrammarConfig()) == []


def test_forward_sample_shapes_and_dtypes():
    draws = forward_sample(brief_example(), jax.random.PRNGKey(0), 50)
    assert {name: value.shape for name, value in draws.items()} == {
        "mu": (50,),
        "sigma": (50,),
        "theta": (50, 12),
        "y": (50, 12),
    }
    for value in draws.values():
        assert value.dtype == np.float32
        assert np.isfinite(value).all()
    assert (draws["sigma"] > 0).all()


def test_forward_sample_is_reproducible():
    first = forward_sample(brief_example(), jax.random.PRNGKey(3), 20)
    again = forward_sample(brief_example(), jax.random.PRNGKey(3), 20)
    other = forward_sample(brief_example(), jax.random.PRNGKey(4), 20)
    assert all(np.array_equal(first[name], again[name]) for name in first)
    assert not np.array_equal(first["y"], other["y"])


def test_discrete_observations_are_whole_numbers_in_their_support():
    draws = forward_sample(link_example(), jax.random.PRNGKey(0), 200)
    assert (draws["z"] > 0).all()
    assert draws["count"].dtype == np.int32
    assert (draws["count"] >= 0).all()
    assert set(np.unique(draws["flag"]).tolist()) == {0, 1}
    assert draws["flag"].shape == (200, 5)


def test_a_reference_passes_the_value_and_adds_its_floor():
    sites = run_once(brief_example(), fixed={"mu": 0.7, "sigma": 0.4})
    assert parameter(sites["theta"], "loc") == pytest.approx(0.7)  # floor 0.0
    assert parameter(sites["theta"], "scale") == pytest.approx(0.5)  # floor 0.1 + 0.4
    assert sites["theta"]["value"].shape == (12,)
    # a local referencing a local lines up item by item
    assert np.array_equal(parameter(sites["y"], "loc"), sites["theta"]["value"])
    assert parameter(sites["y"], "scale") == pytest.approx(0.5)


def test_links_are_applied():
    sites = run_once(link_example(), fixed={"g": -2.0})
    softplus = np.log1p(np.exp(-2.0))  # 0.1269
    sigmoid = 1 / (1 + np.exp(2.0))  # 0.1192
    assert parameter(sites["z"], "concentration") == pytest.approx(1.0 + softplus)
    assert parameter(sites["z"], "rate") == pytest.approx(2.0)
    assert np.allclose(parameter(sites["count"], "rate"), 0.1 + sites["z"]["value"])
    assert parameter(sites["flag"], "probs") == pytest.approx(sigmoid)


def test_without_data_nothing_is_observed():
    sites = run_once(brief_example())
    assert [site["is_observed"] for site in sites.values() if site["type"] == "sample"] == [False] * 4


def test_data_fixes_the_observations_only():
    data = {"y": np.linspace(-1.0, 1.0, 12, dtype=np.float32)}
    sites = run_once(brief_example(), data=data)
    assert sites["y"]["is_observed"]
    assert np.array_equal(sites["y"]["value"], data["y"])
    for name in ["mu", "sigma", "theta"]:
        assert not sites[name]["is_observed"]


def test_data_must_name_every_observation():
    with pytest.raises(KeyError):
        run_once(brief_example(), data={})


def sample_programs(n=30, seed=0):
    """Sampled programs at the default settings.

    Slow for its size: JAX compiles its samplers again for every new array size,
    about a second per program.
    """
    rng = random.Random(seed)
    cfg = GrammarConfig()
    return [sample_program(rng, cfg, f"prog_{i:06d}") for i in range(n)]


def test_sampled_programs_compile_and_run():
    for program in sample_programs():
        sites = run_once(program)
        assert list(sites) == [plate.name for plate in program.plates] + [node.name for node in program.nodes], program.id
        sizes = {plate.name: plate.size for plate in program.plates}
        n_values = 0
        for node in program.nodes:
            site = sites[node.name]
            value = np.asarray(site["value"])
            expected_shape = () if node.plate is None else (sizes[node.plate],)
            assert value.shape == expected_shape, (program.id, node.name)
            assert np.isfinite(value).all(), (program.id, node.name)
            assert np.asarray(site["fn"].support(value)).all(), (program.id, node.name)
            n_values += value.size
        assert n_values == n_tokens(program), program.id


def test_sampled_programs_accept_their_own_simulated_data():
    for program in sample_programs(n=10):
        simulated = run_once(program)
        observed = [node.name for node in program.nodes if node.kind == "observed"]
        data = {name: simulated[name]["value"] for name in observed}
        sites = run_once(program, data=data)
        for node in program.nodes:
            assert sites[node.name]["is_observed"] == (node.kind == "observed"), (program.id, node.name)
        for name in observed:
            assert np.array_equal(sites[name]["value"], data[name]), (program.id, name)
