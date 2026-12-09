"""Tests for the program grammar."""

import pytest

from programs.grammar import LITERALS, PARAMS, SUPPORT, GrammarConfig, Support, link_for

R, P, U, C, B = Support.REAL, Support.POSITIVE, Support.UNIT, Support.COUNT, Support.BINARY

# %% Vocabulary and config


def test_tables_agree():
    assert SUPPORT.keys() == PARAMS.keys()
    param_names = {name for params in PARAMS.values() for name in params}
    assert param_names == LITERALS.keys()


def test_literals_lie_in_their_parameter_support():
    for params in PARAMS.values():
        for name, support in params.items():
            for value in LITERALS[name]:
                assert isinstance(value, float)
                if support in (P, U):
                    assert value > 0
                if support is U:
                    assert value < 1


@pytest.mark.parametrize(
    "src, tgt, expected",
    [
        (R, R, "identity"), (R, P, "softplus"), (R, U, "sigmoid"),
        (P, R, "identity"), (P, P, "identity"), (P, U, None),
        (U, R, "identity"), (U, P, "identity"), (U, U, "identity"),
        (C, R, None), (C, P, None), (C, U, None),
        (B, R, None), (B, P, None), (B, U, None),
    ],
)  # fmt: skip
def test_link_for(src, tgt, expected):
    assert link_for(src, tgt) == expected


def test_default_config_is_milestone_1():
    cfg = GrammarConfig()
    assert set(cfg.latent_dists) | set(cfg.obs_dists) <= SUPPORT.keys()
    assert all(SUPPORT[d] not in (C, B) for d in cfg.latent_dists)
    assert set(cfg.obs_dists) - set(cfg.latent_dists) == {"Poisson", "Bernoulli"}
