"""Example programs shared by the tests. Each function returns a new, valid program."""

import json

from programs.grammar import Node, Plate, Program, Ref, shape_hash

# %% Example programs

# The example program of the experiment brief (section 3.2), as it would be saved.
BRIEF_EXAMPLE = """
{
  "id": "prog_000123",
  "nodes": [
    {"name": "mu", "kind": "latent", "dist": "Normal",
     "params": {"loc": 0.0, "scale": 1.0}, "plate": null},
    {"name": "sigma", "kind": "latent", "dist": "HalfNormal",
     "params": {"scale": 1.0}, "plate": null},
    {"name": "theta", "kind": "latent", "dist": "Normal",
     "params": {"loc": {"ref": "mu", "link": "identity", "floor": 0.0},
                "scale": {"ref": "sigma", "link": "identity", "floor": 0.1}},
     "plate": "p1"},
    {"name": "y", "kind": "observed", "dist": "Normal",
     "params": {"loc": {"ref": "theta", "link": "identity", "floor": 0.0}, "scale": 0.5}, "plate": "p1"}
  ],
  "plates": [{"name": "p1", "size": 12, "parent": null}]
}
"""


def brief_example():
    """Load the brief's example and store its shape hash, which makes it a valid program."""
    program = Program.from_json(json.loads(BRIEF_EXAMPLE))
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


def known_posterior_example():
    """A program whose posterior has a formula, because every variable is Normal with a fixed scale.

    mu is global and seen through y_mu; each z is seen through its own y_z.
    """
    nodes = [
        Node("mu", "latent", "Normal", {"loc": -1.0, "scale": 2.0}, None),
        Node("z", "latent", "Normal", {"loc": 0.0, "scale": 1.0}, "p1"),
        Node("y_mu", "observed", "Normal", {"loc": Ref("mu", "identity", 0.0), "scale": 1.0}, "p1"),
        Node("y_z", "observed", "Normal", {"loc": Ref("z", "identity", 0.0), "scale": 0.5}, "p1"),
    ]
    program = Program(nodes, [Plate("p1", 8)], id="known")
    program.shape_hash = shape_hash(program)
    return program
