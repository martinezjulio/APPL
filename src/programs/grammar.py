"""Grammar of small hierarchical probabilistic programs"""

import copy
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass, field, replace
from enum import StrEnum

# %% Vocabulary and config


class Support(StrEnum):
    """The set of values a distribution can produce or a parameter can accept."""

    REAL = "real"  # any number
    POSITIVE = "positive"  # greater than 0
    UNIT = "unit"  # strictly between 0 and 1
    COUNT = "count"  # whole numbers 0, 1, 2, ...
    BINARY = "binary"  # 0 or 1


class Dist(StrEnum):
    """The distributions a variable can have. Each value is the name written in saved programs."""

    NORMAL = "Normal"
    HALF_NORMAL = "HalfNormal"
    BETA = "Beta"
    GAMMA = "Gamma"
    EXPONENTIAL = "Exponential"
    POISSON = "Poisson"
    BERNOULLI = "Bernoulli"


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
# A Dist member equals its name, so SUPPORT["Normal"] and SUPPORT[Dist.NORMAL] are the same entry.
SUPPORT = {
    Dist.NORMAL: Support.REAL,
    Dist.HALF_NORMAL: Support.POSITIVE,
    Dist.BETA: Support.UNIT,
    Dist.GAMMA: Support.POSITIVE,
    Dist.EXPONENTIAL: Support.POSITIVE,
    Dist.POISSON: Support.COUNT,
    Dist.BERNOULLI: Support.BINARY,
}

class Param(StrEnum):
    """The parameter names of the distributions. Each value is NumPyro's keyword for it."""

    LOC = "loc"
    SCALE = "scale"
    CONCENTRATION = "concentration"
    CONCENTRATION1 = "concentration1"
    CONCENTRATION0 = "concentration0"
    RATE = "rate"
    PROBS = "probs"


# The parameters of each distribution and the support each parameter must lie in.
PARAMS = {
    Dist.NORMAL: {Param.LOC: Support.REAL, Param.SCALE: Support.POSITIVE},
    Dist.HALF_NORMAL: {Param.SCALE: Support.POSITIVE},
    Dist.BETA: {Param.CONCENTRATION1: Support.POSITIVE, Param.CONCENTRATION0: Support.POSITIVE},
    Dist.GAMMA: {Param.CONCENTRATION: Support.POSITIVE, Param.RATE: Support.POSITIVE},
    Dist.EXPONENTIAL: {Param.RATE: Support.POSITIVE},
    Dist.POISSON: {Param.RATE: Support.POSITIVE},
    Dist.BERNOULLI: {Param.PROBS: Support.UNIT},
}

# Values a parameter may take when it is a literal rather than a reference.
# Each tuple is a discrete menu: one value is picked at random, not a range.
LITERALS = {
    Param.LOC: (-1.0, 0.0, 1.0),
    Param.SCALE: (0.5, 1.0, 2.0),
    Param.CONCENTRATION: (2.0, 3.0, 5.0),
    Param.CONCENTRATION1: (2.0, 3.0, 5.0),
    Param.CONCENTRATION0: (2.0, 3.0, 5.0),
    Param.RATE: (0.5, 1.0, 2.0),
    Param.PROBS: (0.2, 0.5, 0.8),
}

# The least value a parameter may take when it is a reference: the reference computes
# floor + link(value). A concentration below 1 piles a Gamma or Beta up against 0, and a
# rate near 0 gives enormous values. A floor of 0 means no floor.
FLOORS = {
    Param.LOC: 0.0,
    Param.SCALE: 0.1,
    Param.CONCENTRATION: 1.0,
    Param.CONCENTRATION1: 1.0,
    Param.CONCENTRATION0: 1.0,
    Param.RATE: 0.1,
    Param.PROBS: 0.0,
}


class Link(StrEnum):
    """The transform a referenced value goes through before it is used as a parameter."""

    IDENTITY = "identity"  # use the value as it is
    SOFTPLUS = "softplus"  # log(1 + exp(x)): any real number -> a positive number
    SIGMOID = "sigmoid"  # 1 / (1 + exp(-x)): any real number -> a number between 0 and 1


# How a value with one support is made to fit a parameter that needs another,
# keyed by (source support, target support). Pairs not listed cannot be wired:
# count and binary values never feed a parameter, and positive -> unit is left
# out because sigmoid would squash it into (0.5, 1).
_LINKS = {
    (Support.REAL, Support.REAL): Link.IDENTITY,
    (Support.POSITIVE, Support.REAL): Link.IDENTITY,
    (Support.UNIT, Support.REAL): Link.IDENTITY,
    (Support.POSITIVE, Support.POSITIVE): Link.IDENTITY,
    (Support.UNIT, Support.POSITIVE): Link.IDENTITY,
    (Support.REAL, Support.POSITIVE): Link.SOFTPLUS,
    (Support.UNIT, Support.UNIT): Link.IDENTITY,
    (Support.REAL, Support.UNIT): Link.SIGMOID,
}


def link_for(src: Support, tgt: Support) -> Link | None:
    """Return the link that turns a `src` value into a legal `tgt` parameter, or None."""
    return _LINKS.get((src, tgt))


@dataclass(frozen=True)
class GrammarConfig:
    """
    Adjustable settings of the grammar.
    This defines the list of choices the grammar draws from each time it builds a program
    Ranges are inclusive (low, high) pairs.
    """

    latent_dists: tuple[str, ...] = (Dist.NORMAL, Dist.HALF_NORMAL, Dist.BETA, Dist.GAMMA, Dist.EXPONENTIAL)
    obs_dists: tuple[str, ...] = tuple(SUPPORT)  # all seven
    n_globals: tuple[int, int] = (1, 4)
    n_plates: tuple[int, int] = (1, 2)
    n_locals: tuple[int, int] = (0, 2)  # per plate
    n_obs: tuple[int, int] = (1, 2)  # per plate
    plate_size: tuple[int, int] = (5, 20)
    min_latents: int = 2  # fewest latent values a program may have
    max_latents: int = 45  # globals + locals x plate size
    max_tokens: int = 256  # latents + observation instances
    p_ref: float = 0.5  # chance a parameter references a latent when one fits
    allow_nested: bool = False  # not implemented yet
    literals: dict = field(default_factory=lambda: dict(LITERALS))
    floors: dict = field(default_factory=lambda: dict(FLOORS))

# %% Shape sampling


@dataclass
class Ref:
    """A parameter value taken from another variable: floor + link(value of that variable)."""

    name: str  # name of the latent it points to
    link: str  # a Link name: "identity", "softplus" or "sigmoid"
    floor: float | None = None  # added after the link, so the parameter is never below it; None = not chosen yet

    def to_json(self) -> dict:
        """Return this reference in the saved form, {"ref": ..., "link": ..., "floor": ...}."""
        return {"ref": self.name, "link": self.link, "floor": self.floor}

    @classmethod
    def from_json(cls, data: dict) -> "Ref":
        """Rebuild a reference from the form `to_json` produces."""
        return cls(name=data["ref"], link=data["link"], floor=data["floor"])


@dataclass
class Node:
    """One random variable of a program."""

    name: str  # name of the variable
    kind: str  # "latent" or "observed"
    dist: str  # a key of SUPPORT, e.g. "Normal" referring to the distribution
    params: dict[str, float | Ref | None]  # per parameter: a dictionary whose keys are strings of the param names and the values are each a float, a Ref object,<D-s> or None (indicating literal)
    plate: str | None  # name of its plate, or None for a global

    def to_json(self) -> dict:
        """Return this node as plain dicts, strings and numbers, ready for `json.dumps`."""
        params = {}
        for param, value in self.params.items():
            if isinstance(value, Ref):
                params[param] = value.to_json()
            else:
                params[param] = value  # a number, or None
        return {"name": self.name, "kind": self.kind, "dist": self.dist, "params": params, "plate": self.plate}

    @classmethod
    def from_json(cls, data: dict) -> "Node":
        """Rebuild a node from the form `to_json` produces."""
        params = {}
        for param, value in data["params"].items():
            if isinstance(value, dict):
                params[param] = Ref.from_json(value)
            else:
                params[param] = value
        return cls(data["name"], data["kind"], data["dist"], params, data["plate"])


@dataclass
class Plate:
    """A group of variables that is repeated `size` times."""

    name: str # name of the plate
    size: int | None  # None = not chosen yet
    parent: str | None = None  # hook for nested plates; always None for now

    def to_json(self) -> dict:
        """Return this plate in the saved form."""
        return {"name": self.name, "size": self.size, "parent": self.parent}

    @classmethod
    def from_json(cls, data: dict) -> "Plate":
        """Rebuild a plate from the form `to_json` produces."""
        return cls(data["name"], data["size"], data["parent"])


@dataclass
class Program:
    """A whole program: its variables and its plates.

    A program whose plate sizes and literal values are still None is called a
    shape. `instantiate` fills those in, together with `id` and `shape_hash`.
    """

    nodes: list[Node]
    plates: list[Plate]
    id: str | None = None
    shape_hash: str | None = None  # equal for two programs with the same structure

    def to_json(self) -> dict:
        """Return this program as plain dicts and lists, ready for `json.dumps`."""
        return {
            "id": self.id,
            "nodes": [node.to_json() for node in self.nodes],
            "plates": [plate.to_json() for plate in self.plates],
            "shape_hash": self.shape_hash,
        }

    @classmethod
    def from_json(cls, data: dict) -> "Program":
        """Rebuild a program from the form `to_json` produces."""
        nodes = [Node.from_json(node) for node in data["nodes"]]
        plates = [Plate.from_json(plate) for plate in data["plates"]]
        return cls(nodes, plates, data.get("id"), data.get("shape_hash"))


def _sample_params(dist: str, in_scope: dict[str, str], rng: random.Random, cfg: GrammarConfig) -> dict:
    """Choose, for each parameter of `dist`, either a literal slot or a reference.

    `in_scope` maps the name of each latent this node is allowed to reference to
    that latent's distribution. A literal slot is None: `instantiate` picks its
    value later. A reference is a `Ref`.
    """
    params = {}
    for param, needed in PARAMS[dist].items():
        # Latents whose values can be made to fit this parameter, with the link to use.
        fits = []
        for name, src_dist in in_scope.items():
            link = link_for(SUPPORT[src_dist], needed)
            if link is not None:
                fits.append((name, link))
        if fits and rng.random() < cfg.p_ref:
            name, link = rng.choice(fits)
            params[param] = Ref(name, link)
        else:
            params[param] = None
    return params


def _reaches_obs(nodes: list[Node]) -> set[str]:
    """Return the names of the latents that some observation depends on.

    The dependence can be direct (the observation references the latent) or go
    through other latents (the observation references a latent that references it).
    """
    # For each node, the names it references.
    parents = {}
    for node in nodes:
        parents[node.name] = [v.name for v in node.params.values() if isinstance(v, Ref)]
    # Start from the observations and walk backwards along the references.
    reached = set()
    todo = [node.name for node in nodes if node.kind == "observed"]
    while todo:
        name = todo.pop()
        for parent in parents.get(name, []):
            if parent not in reached:
                reached.add(parent)
                todo.append(parent)
    return reached


def _try_shape(rng: random.Random, cfg: GrammarConfig) -> Program | None:
    """Build one candidate shape, or return None if an observation cannot be wired.

    Order: globals first, then for each plate its locals and its observations.
    Plate sizes and literal values are left as None. The result may still contain
    a latent that no observation depends on; `_connect` repairs that.
    """
    nodes: list[Node] = []
    plates: list[Plate] = []

    global_dists = {}  # name -> distribution, for every global
    for i in range(rng.randint(*cfg.n_globals)):
        dist = rng.choice(cfg.latent_dists)
        nodes.append(Node(f"g{i}", "latent", dist, _sample_params(dist, {}, rng, cfg), plate=None))
        global_dists[f"g{i}"] = dist

    for p in range(rng.randint(*cfg.n_plates)):
        plate = f"p{p}"
        plates.append(Plate(plate, size=None))
        in_scope = dict(global_dists)  # grows as this plate's locals are added
        for i in range(rng.randint(*cfg.n_locals)):
            dist = rng.choice(cfg.latent_dists)
            nodes.append(Node(f"z{p}_{i}", "latent", dist, _sample_params(dist, in_scope, rng, cfg), plate))
            in_scope[f"z{p}_{i}"] = dist
        for i in range(rng.randint(*cfg.n_obs)):
            dist = rng.choice(cfg.obs_dists)
            params = _sample_params(dist, in_scope, rng, cfg)
            if all(value is None for value in params.values()):
                # No parameter chose a reference, so force one: wire every
                # parameter that can be wired, then keep one of them.
                wired = _sample_params(dist, in_scope, rng, replace(cfg, p_ref=1.0))
                options = [param for param, value in wired.items() if value is not None]
                if not options:
                    return None  # no latent in scope fits this observation
                param = rng.choice(options)
                params[param] = wired[param]
            nodes.append(Node(f"y{p}_{i}", "observed", dist, params, plate))
    return Program(nodes, plates)


# Two different rules
# - Rule A: every observation references at least one latent. This is about an observation with nothing feeding it. The forced reference inside _try_shape handles it.
# - Rule B: every latent is depended on by some observation. This is about a latent that nothing uses. _try_shape does nothing about this; _connect handles it.

def _connect(nodes: list[Node], rng: random.Random) -> bool:
    """Wire each latent that no observation depends on into a later node, in place.

    Such a latent is written into a slot of a later node that is allowed to see
    it and whose parameter it fits. An empty slot is used when there is one.
    Otherwise the latent replaces a reference that is already there, provided
    every latent that was connected stays connected. Latents are handled last to
    first, so every later latent already reaches an observation by the time an
    earlier one is wired into it. Returns False if some latent cannot be connected.
    """
    for i in reversed(range(len(nodes))):
        node = nodes[i]
        reached = _reaches_obs(nodes)
        if node.kind != "latent" or node.name in reached:
            continue
        empty = []  # (later node, parameter name, link): slots with nothing in them yet
        taken = []  # the same, for slots that already hold a reference
        for later in nodes[i + 1 :]:
            # Globals reference nothing, and a local is only visible in its own plate.
            if later.plate is None or node.plate not in (None, later.plate):
                continue
            for param, value in later.params.items():
                link = link_for(SUPPORT[node.dist], PARAMS[later.dist][param])
                if link is None:
                    continue
                if value is None:
                    empty.append((later, param, link))
                else:
                    taken.append((later, param, link))
        if empty:
            later, param, link = rng.choice(empty)
            later.params[param] = Ref(node.name, link)
            continue
        rng.shuffle(taken)
        connected = False
        for later, param, link in taken:
            previous = later.params[param]
            later.params[param] = Ref(node.name, link)
            # keep the swap only if this latent is now reached and no other latent was cut off
            if _reaches_obs(nodes) >= reached | {node.name}:
                connected = True
                break
            later.params[param] = previous
        if not connected:
            return False
    return True


def sample_shape(rng: random.Random, cfg: GrammarConfig, max_tries: int = 1000) -> Program:
    """Sample a shape in which every latent is depended on by some observation.

    Builds a candidate with `_try_shape` and repairs it with `_connect`, and
    tries again whenever either step fails. A shape that has fewer than
    `cfg.min_latents` latent values even at the largest plate size is also rejected.
    """
    for _ in range(max_tries):
        shape = _try_shape(rng, cfg)
        if shape is None or not _connect(shape.nodes, rng):
            continue
        most = 0  # latent values if every plate had the largest size
        for node in shape.nodes:
            if node.kind == "latent":
                most += 1 if node.plate is None else cfg.plate_size[1]
        if most >= cfg.min_latents:
            return shape
    raise RuntimeError(f"no connected shape found in {max_tries} tries; check the GrammarConfig")

# %% Instantiation


def _copies(program: Program) -> dict[str | None, int]:
    """Return how many values a node in each plate stands for, keyed by plate name.

    A node in a plate is repeated once per item of the plate. The key None is for
    globals, which are not repeated.
    """
    copies = {None: 1}
    for plate in program.plates:
        copies[plate.name] = plate.size
    return copies


def n_latents(program: Program) -> int:
    """Return the number of latent values: globals plus locals times their plate size."""
    copies = _copies(program)
    return sum(copies[node.plate] for node in program.nodes if node.kind == "latent")


def n_tokens(program: Program) -> int:
    """Return the number of latent values plus the number of observed values."""
    copies = _copies(program)
    return sum(copies[node.plate] for node in program.nodes)


def instantiate(
    shape: Program, rng: random.Random, cfg: GrammarConfig, prog_id: str, max_tries: int = 1000
) -> Program:
    """Return a copy of `shape` with literal values, reference floors, plate sizes, id and shape hash filled in.

    References are kept, so the result has the same shape; `shape` itself is not
    changed. Plate sizes are redrawn until the latent count is between
    `cfg.min_latents` and `cfg.max_latents` and the token count is within its cap.
    """
    program = copy.deepcopy(shape)
    program.id = prog_id
    program.shape_hash = shape_hash(program)
    for node in program.nodes:
        for param, value in node.params.items():
            if isinstance(value, Ref):
                value.floor = cfg.floors[param]
            else:
                node.params[param] = rng.choice(cfg.literals[param])
    for _ in range(max_tries):
        for plate in program.plates:
            plate.size = rng.randint(*cfg.plate_size)
        latents_ok = cfg.min_latents <= n_latents(program) <= cfg.max_latents
        if latents_ok and n_tokens(program) <= cfg.max_tokens:
            return program
    raise RuntimeError(f"no plate sizes within the caps found in {max_tries} tries; check the GrammarConfig")

# %% Shape hash


def _digest(value) -> str:
    """Return a short fingerprint of a JSON-serializable value, the same in every run."""
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()[:16]


def shape_hash(program: Program) -> str:
    """Return a fingerprint of the program's structure.

    Two programs that differ only in names, order of nodes or plates, plate
    sizes, literal values or id always get the same hash. Each node gets a
    "colour" describing it without its name; the colours are then refined by
    repeatedly mixing in the colours of the nodes it is wired to and shares a
    plate with. The hash is the fingerprint of all final colours.
    """
    # Start: a colour from the node alone (kind, distribution, global or not, and
    # for each parameter whether it is a literal or which link its reference uses).
    colour = {}
    for node in program.nodes:
        slots = []
        for param, value in node.params.items():
            slots.append([param, value.link if isinstance(value, Ref) else "literal"])
        colour[node.name] = _digest([node.kind, node.dist, node.plate is None, sorted(slots)])

    # Refine once per node, which is enough for colours to travel across the graph.
    for _ in range(len(program.nodes)):
        plate_colour = {None: "global"}
        for plate in program.plates:
            members = [colour[node.name] for node in program.nodes if node.plate == plate.name]
            plate_colour[plate.name] = _digest(sorted(members))
        parents = {node.name: [] for node in program.nodes}  # what each node references
        children = {node.name: [] for node in program.nodes}  # what references each node
        for node in program.nodes:
            for param, value in node.params.items():
                if isinstance(value, Ref):
                    parents[node.name].append([param, colour[value.name]])
                    children[value.name].append([param, colour[node.name]])
        new_colour = {}
        for node in program.nodes:
            name = node.name
            parts = [colour[name], sorted(parents[name]), sorted(children[name]), plate_colour[node.plate]]
            new_colour[name] = _digest(parts)
        colour = new_colour

    return _digest(sorted(colour.values()))


def sample_program(rng: random.Random, cfg: GrammarConfig, prog_id: str) -> Program:
    """Sample a new shape and instantiate it: the one-call way to get a full program."""
    return instantiate(sample_shape(rng, cfg), rng, cfg, prog_id)

# %% Validation


def _check_node(node: Node, earlier: dict[str, Node], cfg: GrammarConfig) -> list[str]:
    """Return the problems found in one node as readable messages; an empty list means none.

    `earlier` maps names to the nodes listed before this one. A reference may
    only point to one of those.
    """
    allowed = {"latent": cfg.latent_dists, "observed": cfg.obs_dists}
    if node.kind not in allowed:
        return [f"{node.name}: unknown kind {node.kind!r}"]
    if node.dist not in allowed[node.kind]:
        return [f"{node.name}: {node.dist} is not allowed for a {node.kind} node"]
    if node.params.keys() != PARAMS[node.dist].keys():
        expected = sorted(str(param) for param in PARAMS[node.dist])
        return [f"{node.name}: {node.dist} takes {expected}, got {sorted(str(param) for param in node.params)}"]

    problems = []
    for param, value in node.params.items():
        needed = PARAMS[node.dist][param]  # the support this parameter must lie in
        where = f"{node.name}.{param}"
        if isinstance(value, Ref):
            source = earlier.get(value.name)
            if source is None:
                problems.append(f"{where}: references {value.name!r}, which is not an earlier node")
            elif source.kind != "latent":
                problems.append(f"{where}: references {value.name!r}, which is not a latent")
            elif node.plate is None:
                problems.append(f"{where}: a global may not reference another variable")
            elif source.plate not in (None, node.plate):
                problems.append(f"{where}: references {value.name!r}, a local of another plate")
            elif link_for(SUPPORT[source.dist], needed) is None:
                problems.append(f"{where}: a {source.dist} value cannot feed a {needed} parameter")
            elif value.link != link_for(SUPPORT[source.dist], needed):
                expected = link_for(SUPPORT[source.dist], needed)
                problems.append(f"{where}: link is '{value.link}', expected '{expected}'")
            least = cfg.floors[param]  # the floor a reference to this parameter must have
            if isinstance(value.floor, bool) or not isinstance(value.floor, (int, float)):
                problems.append(f"{where}: floor {value.floor!r} is not a number")
            elif value.floor < least:
                problems.append(f"{where}: floor {value.floor} is below the required {least}")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            problems.append(f"{where}: expected a number or a reference, got {value!r}")
        elif (needed in (Support.POSITIVE, Support.UNIT) and value <= 0) or (needed is Support.UNIT and value >= 1):
            problems.append(f"{where}: {value} is not a {needed} value")
    return problems


def validate(program: Program, cfg: GrammarConfig) -> list[str]:
    """Return the problems found in a finished program as readable messages; an empty list means valid.

    The whole-program checks at the end (size caps, connectivity, stored hash)
    only run when nothing before them failed, because they need a well-formed program.
    """
    problems = []
    low, high = cfg.plate_size
    plate_names = [plate.name for plate in program.plates]
    for plate in program.plates:
        if isinstance(plate.size, bool) or not isinstance(plate.size, int) or not low <= plate.size <= high:
            problems.append(f"plate {plate.name}: size {plate.size!r} is not a whole number from {low} to {high}")
        if plate.parent is not None:
            problems.append(f"plate {plate.name}: nested plates are not supported")
    counts = Counter()  # (plate name, kind) -> number of nodes
    earlier = {}
    for node in program.nodes:
        problems.extend(_check_node(node, earlier, cfg))
        if node.plate is not None and node.plate not in plate_names:
            problems.append(f"{node.name}: unknown plate {node.plate!r}")
        if node.kind == "observed" and not any(isinstance(v, Ref) for v in node.params.values()):
            problems.append(f"{node.name}: an observation must reference at least one latent")
        counts[(node.plate, node.kind)] += 1
        earlier[node.name] = node
    for names in ([node.name for node in program.nodes], plate_names):
        for name in sorted(set(names)):
            if names.count(name) > 1:
                problems.append(f"{name}: name used {names.count(name)} times")

    checks = [("plates", len(program.plates), cfg.n_plates)]
    checks.append(("global latents", counts[(None, "latent")], cfg.n_globals))
    checks.append(("observations outside a plate", counts[(None, "observed")], (0, 0)))
    for name in plate_names:
        checks.append((f"latents in plate {name}", counts[(name, "latent")], cfg.n_locals))
        checks.append((f"observations in plate {name}", counts[(name, "observed")], cfg.n_obs))
    for what, count, (fewest, most) in checks:
        if not fewest <= count <= most:
            problems.append(f"{what}: found {count}, allowed {fewest} to {most}")
    if problems:
        return problems

    if not cfg.min_latents <= n_latents(program) <= cfg.max_latents:
        problems.append(f"{n_latents(program)} latent values, allowed {cfg.min_latents} to {cfg.max_latents}")
    if n_tokens(program) > cfg.max_tokens:
        problems.append(f"{n_tokens(program)} tokens, allowed at most {cfg.max_tokens}")
    reached = _reaches_obs(program.nodes)
    for node in program.nodes:
        if node.kind == "latent" and node.name not in reached:
            problems.append(f"{node.name}: no observation depends on this latent")
    if program.shape_hash != shape_hash(program):
        problems.append(f"stored shape hash {program.shape_hash!r} does not match {shape_hash(program)!r}")
    return problems
