"""Compile a grammar program into a NumPyro model."""

import jax
import numpyro
import numpyro.distributions as dist
from numpyro.infer import Predictive

from programs.grammar import Dist, Link, Node, Program, Ref

# %% Compiler

# The NumPyro distribution behind each distribution of the grammar. The parameter
# names in grammar.PARAMS are NumPyro's keywords, so a node's parameters are passed
# straight through, e.g. DISTS["Normal"](loc=0.0, scale=1.0).
DISTS = {
    Dist.NORMAL: dist.Normal,
    Dist.HALF_NORMAL: dist.HalfNormal,
    Dist.BETA: dist.Beta,
    Dist.GAMMA: dist.Gamma,
    Dist.EXPONENTIAL: dist.Exponential,
    Dist.POISSON: dist.Poisson,
    Dist.BERNOULLI: dist.Bernoulli,
}


def _identity(x):
    return x


# The function behind each link of the grammar. A referenced value goes through its
# link before it is used as a parameter.
LINKS = {
    Link.IDENTITY: _identity,
    Link.SOFTPLUS: jax.nn.softplus,
    Link.SIGMOID: jax.nn.sigmoid,
}


def _param_values(node: Node, values: dict) -> dict:
    """Return the parameters of `node` as numbers or arrays, ready to pass to its distribution.

    `values` maps the name of each variable sampled so far to its value. A literal
    is used as it is; a reference becomes floor + link(value of the referenced
    variable), so the parameter is never below the reference's floor.
    """
    params = {}
    for param, value in node.params.items():
        if isinstance(value, Ref):
            link = LINKS[value.link]
            params[param] = value.floor + link(values[value.name])
        else:
            params[param] = value
    return params


def compile_program(program: Program):
    """Return a NumPyro model for `program`: a function `model(data=None)`.

    Called with no data, the model samples every variable. `data` maps observation
    names to arrays; those observations are then fixed to the given values, which
    is how the model is conditioned for inference.
    """

    def model(data=None):
        plates = {}
        for plate in program.plates:
            plates[plate.name] = numpyro.plate(plate.name, plate.size)

        values = {}  # name -> value of each variable sampled so far
        for node in program.nodes:
            distribution = DISTS[node.dist](**_param_values(node, values))
            observed = None
            if node.kind == "observed" and data is not None:
                observed = data[node.name]
            if node.plate is None:
                values[node.name] = numpyro.sample(node.name, distribution, obs=observed)
            else:
                # inside a plate the variable is drawn once per item of the plate
                with plates[node.plate]:
                    values[node.name] = numpyro.sample(node.name, distribution, obs=observed)

    return model



def forward_sample(program: Program, key, n: int) -> dict:
    """Draw n samples from the program's prior predictive.

    Each sample draws every latent from its prior, then every observation given those latents.
    Returns name -> array, for latents and observations, where the first axis has length n.
    """
    predictive = Predictive(compile_program(program), num_samples=n)
    return predictive(key)
