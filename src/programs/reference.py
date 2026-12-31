"""Reference posteriors: run NUTS on a compiled program and judge the run."""

from dataclasses import dataclass

import numpy as np
from numpyro.diagnostics import split_gelman_rubin
from numpyro.infer import MCMC, NUTS

from programs.compile import compile_program
from programs.grammar import Program

# %% NUTS runner


def run_nuts(program: Program, data: dict, key, num_warmup: int = 1000, num_samples: int = 1000, num_chains: int = 4) -> MCMC:
    """Sample the posterior of the program's latents given `data`, with NUTS.

    `data` maps each observation name to its array. The defaults are the brief's
    settings for reference posteriors. Returns the finished NumPyro `MCMC` object:
    `mcmc.get_samples()` gives name -> array of draws, and `diagnostics` judges the run.
    """
    kernel = NUTS(compile_program(program))
    # "vectorized" runs the chains side by side in one process, which needs no setup on a CPU
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method="vectorized",
        progress_bar=False,
    )
    mcmc.run(key, data=data)
    return mcmc


# The brief's rule: a run fails if any R-hat is above 1.05 or more than 1% of its draws diverged.
MAX_RHAT = 1.05
MAX_DIVERGENCE_FRACTION = 0.01


@dataclass
class Diagnostics:
    """How trustworthy one NUTS run is."""

    max_rhat: float  # largest split R-hat over every latent value; 1.0 means the chains agree
    divergence_fraction: float  # share of the kept draws where NUTS reported a divergence
    passed: bool


def diagnostics(mcmc: MCMC) -> Diagnostics:
    """Judge a finished NUTS run by the brief's rule."""
    rhats = []
    for draws in mcmc.get_samples(group_by_chain=True).values():
        # draws has shape (chains, draws per chain, ...); one R-hat comes back per latent value
        rhats.append(np.ravel(split_gelman_rubin(draws)))
    max_rhat = float(np.max(np.concatenate(rhats)))
    divergence_fraction = float(np.mean(mcmc.get_extra_fields()["diverging"]))
    # an R-hat that is not a number (a latent that never moved) fails the first comparison
    passed = max_rhat <= MAX_RHAT and divergence_fraction <= MAX_DIVERGENCE_FRACTION
    return Diagnostics(max_rhat, divergence_fraction, passed)
