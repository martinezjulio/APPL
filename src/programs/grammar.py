"""Grammar of small hierarchical probabilistic programs"""

from dataclasses import dataclass, field
from enum import StrEnum

# %% Vocabulary and config


class Support(StrEnum):
    """The set of values a distribution can produce or a parameter can accept."""

    REAL = "real"  # any number
    POSITIVE = "positive"  # greater than 0
    UNIT = "unit"  # strictly between 0 and 1
    COUNT = "count"  # whole numbers 0, 1, 2, ...
    BINARY = "binary"  # 0 or 1


# The grammar decides whether variable A can feed a parameter of variable B by
# comparing two labels: the one SUPPORT gives for A's distribution, and the one
# PARAMS gives for that parameter. For example:
#
# - SUPPORT["HalfNormal"] is Support.POSITIVE, and PARAMS["Normal"]["scale"] is
#   Support.POSITIVE. They are the same member, so a HalfNormal variable can be
#   a Normal's scale directly.
# - SUPPORT["Normal"] is Support.REAL, which is not Support.POSITIVE, so a
#   Normal variable needs a transform first.

# Support of the values each distribution produces.
SUPPORT = {
    "Normal": Support.REAL,
    "HalfNormal": Support.POSITIVE,
    "Beta": Support.UNIT,
    "Gamma": Support.POSITIVE,
    "Exponential": Support.POSITIVE,
    "Poisson": Support.COUNT,
    "Bernoulli": Support.BINARY,
}

# Parameter names (NumPyro keywords) and the support each parameter must lie in.
PARAMS = {
    "Normal": {"loc": Support.REAL, "scale": Support.POSITIVE},
    "HalfNormal": {"scale": Support.POSITIVE},
    "Beta": {"concentration1": Support.POSITIVE, "concentration0": Support.POSITIVE},
    "Gamma": {"concentration": Support.POSITIVE, "rate": Support.POSITIVE},
    "Exponential": {"rate": Support.POSITIVE},
    "Poisson": {"rate": Support.POSITIVE},
    "Bernoulli": {"probs": Support.UNIT},
}

# Values a parameter may take when it is a literal rather than a reference.
# Each tuple is a discrete menu: one value is picked at random, not a range.
LITERALS = {
    "loc": (-1.0, 0.0, 1.0),
    "scale": (0.5, 1.0, 2.0),
    "concentration": (2.0, 3.0, 5.0),
    "concentration1": (2.0, 3.0, 5.0),
    "concentration0": (2.0, 3.0, 5.0),
    "rate": (0.5, 1.0, 2.0),
    "probs": (0.2, 0.5, 0.8),
}

# How a value with one support is made to fit a parameter that needs another,
# keyed by (source support, target support). Pairs not listed cannot be wired:
# count and binary values never feed a parameter, and positive -> unit is left
# out because sigmoid would squash it into (0.5, 1).
_LINKS = {
    (Support.REAL, Support.REAL): "identity",
    (Support.POSITIVE, Support.REAL): "identity",
    (Support.UNIT, Support.REAL): "identity",
    (Support.POSITIVE, Support.POSITIVE): "identity",
    (Support.UNIT, Support.POSITIVE): "identity",
    (Support.REAL, Support.POSITIVE): "softplus",
    (Support.UNIT, Support.UNIT): "identity",
    (Support.REAL, Support.UNIT): "sigmoid",
}


def link_for(src: Support, tgt: Support) -> str | None:
    """Return the link that turns a `src` value into a legal `tgt` parameter, or None."""
    return _LINKS.get((src, tgt))


@dataclass(frozen=True)
class GrammarConfig:
    """
    Adjustable settings of the grammar.
    This defines the list of choices the grammar draws from each time it builds a program
    Ranges are inclusive (low, high) pairs.
    """

    latent_dists: tuple[str, ...] = ("Normal", "HalfNormal", "Beta", "Gamma", "Exponential")
    obs_dists: tuple[str, ...] = tuple(SUPPORT)  # all seven
    n_globals: tuple[int, int] = (1, 4)
    n_plates: tuple[int, int] = (1, 2)
    n_locals: tuple[int, int] = (0, 2)  # per plate
    n_obs: tuple[int, int] = (1, 2)  # per plate
    plate_size: tuple[int, int] = (5, 20)
    max_latents: int = 45  # globals + locals x plate size
    max_tokens: int = 256  # latents + observation instances
    p_ref: float = 0.5  # chance a parameter references a latent when one fits
    allow_nested: bool = False  # not implemented yet
    literals: dict = field(default_factory=lambda: dict(LITERALS))
