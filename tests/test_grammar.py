"""Tests for the program grammar."""

import copy
import json
import random
from collections import Counter
from dataclasses import replace

import pytest

from programs.grammar import (
    FLOORS,
    LITERALS,
    PARAMS,
    SUPPORT,
    GrammarConfig,
    Node,
    Param,
    Plate,
    Program,
    Ref,
    Support,
    _connect,
    _reaches_obs,
    _try_shape,
    instantiate,
    link_for,
    n_latents,
    n_tokens,
    sample_program,
    sample_shape,
    shape_hash,
    validate,
)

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


def test_floors_cover_every_parameter():
    assert set(FLOORS) == set(LITERALS) == set(Param)
    # a concentration below 1 or a rate near 0 is what the floors are there to prevent
    assert FLOORS["concentration"] == FLOORS["concentration1"] == FLOORS["concentration0"] == 1.0
    assert FLOORS["rate"] == FLOORS["scale"] == 0.1
    assert FLOORS["loc"] == FLOORS["probs"] == 0.0


# %% Shape sampling


def sample_shapes(n=300):
    """Return n shapes from the default config, one per seed 0..n-1."""
    cfg = GrammarConfig()
    return [sample_shape(random.Random(seed), cfg) for seed in range(n)]


def latent_names(shape):
    return {node.name for node in shape.nodes if node.kind == "latent"}


def test_shape_leaves_sizes_literals_id_and_hash_unset():
    for shape in sample_shapes():
        assert isinstance(shape, Program)
        assert shape.id is None
        assert shape.shape_hash is None
        for plate in shape.plates:
            assert plate.size is None
            assert plate.parent is None
        for node in shape.nodes:
            for value in node.params.values():
                assert value is None or isinstance(value, Ref)


def test_shape_counts_are_within_config_ranges():
    cfg = GrammarConfig()
    for shape in sample_shapes():
        n_globals = sum(node.plate is None for node in shape.nodes)
        assert cfg.n_globals[0] <= n_globals <= cfg.n_globals[1]
        assert cfg.n_plates[0] <= len(shape.plates) <= cfg.n_plates[1]
        for plate in shape.plates:
            members = [node for node in shape.nodes if node.plate == plate.name]
            n_locals = sum(node.kind == "latent" for node in members)
            n_obs = sum(node.kind == "observed" for node in members)
            assert cfg.n_locals[0] <= n_locals <= cfg.n_locals[1]
            assert cfg.n_obs[0] <= n_obs <= cfg.n_obs[1]


def test_shape_nodes_use_allowed_distributions_and_parameters():
    cfg = GrammarConfig()
    for shape in sample_shapes():
        for node in shape.nodes:
            if node.kind == "latent":
                assert node.dist in cfg.latent_dists
            else:
                assert node.kind == "observed"
                assert node.dist in cfg.obs_dists
                assert node.plate is not None  # observations always sit in a plate
            assert node.params.keys() == PARAMS[node.dist].keys()


def test_shape_references_are_in_scope_with_the_right_link():
    for shape in sample_shapes():
        earlier = {}  # name -> node, for the nodes listed before the current one
        for node in shape.nodes:
            for param, value in node.params.items():
                if value is None:
                    continue
                assert node.plate is not None  # globals reference nothing
                source = earlier[value.name]  # KeyError if it points forward or nowhere
                assert source.kind == "latent"
                assert source.plate in (None, node.plate)  # a global, or a local of the same plate
                assert value.link == link_for(SUPPORT[source.dist], PARAMS[node.dist][param])
                assert value.link is not None
            earlier[node.name] = node


def test_every_observation_references_a_latent():
    for shape in sample_shapes():
        for node in shape.nodes:
            if node.kind == "observed":
                assert any(isinstance(value, Ref) for value in node.params.values())


def test_every_latent_reaches_an_observation():
    for shape in sample_shapes():
        assert _reaches_obs(shape.nodes) == latent_names(shape)


def test_reaches_obs_follows_chains_and_skips_unused_latents():
    nodes = [
        Node("mu", "latent", "Normal", {"loc": None, "scale": None}, None),
        Node("tau", "latent", "HalfNormal", {"scale": None}, None),
        Node("theta", "latent", "Normal", {"loc": Ref("mu", "identity"), "scale": None}, "p0"),
        Node("y", "observed", "Normal", {"loc": Ref("theta", "identity"), "scale": None}, "p0"),
    ]
    assert _reaches_obs(nodes) == {"mu", "theta"}  # mu through theta; tau is unused


def test_connect_wires_an_unused_latent_into_a_free_slot():
    nodes = [
        Node("mu", "latent", "Normal", {"loc": None, "scale": None}, None),
        Node("tau", "latent", "HalfNormal", {"scale": None}, None),
        Node("y", "observed", "Normal", {"loc": Ref("mu", "identity"), "scale": None}, "p0"),
    ]
    assert _connect(nodes, random.Random(0)) is True
    assert nodes[2].params == {"loc": Ref("mu", "identity"), "scale": Ref("tau", "identity")}


def test_connect_prefers_an_empty_slot_to_replacing_a_reference():
    # mu fits both of y's parameters, but only scale is empty
    for seed in range(20):
        nodes = [
            Node("mu", "latent", "Normal", {"loc": None, "scale": None}, None),
            Node("tau", "latent", "HalfNormal", {"scale": None}, None),
            Node("y", "observed", "Normal", {"loc": Ref("tau", "identity"), "scale": None}, "p0"),
        ]
        assert _connect(nodes, random.Random(seed)) is True
        assert nodes[2].params == {"loc": Ref("tau", "identity"), "scale": Ref("mu", "softplus")}


def test_connect_replaces_a_reference_when_no_slot_is_empty():
    # both of y's parameters use tau, so mu can take one of them and tau keeps the other
    allowed = [
        {"loc": Ref("mu", "identity"), "scale": Ref("tau", "identity")},
        {"loc": Ref("tau", "identity"), "scale": Ref("mu", "softplus")},
    ]
    results = []
    for seed in range(20):
        nodes = [
            Node("mu", "latent", "Normal", {"loc": None, "scale": None}, None),
            Node("tau", "latent", "HalfNormal", {"scale": None}, None),
            Node("y", "observed", "Normal", {"loc": Ref("tau", "identity"), "scale": Ref("tau", "identity")}, "p0"),
        ]
        assert _connect(nodes, random.Random(seed)) is True
        assert nodes[2].params in allowed
        results.append(nodes[2].params)
    assert allowed[0] in results and allowed[1] in results  # the slot is picked at random


def test_connect_fails_when_every_replacement_would_cut_off_another_latent():
    # y has one parameter: giving it to mu would leave tau with nothing depending on it
    for seed in range(20):
        nodes = [
            Node("mu", "latent", "Normal", {"loc": None, "scale": None}, None),
            Node("tau", "latent", "HalfNormal", {"scale": None}, None),
            Node("y", "observed", "Poisson", {"rate": Ref("tau", "identity")}, "p0"),
        ]
        assert _connect(nodes, random.Random(seed)) is False
        assert nodes[2].params == {"rate": Ref("tau", "identity")}  # the attempted swap was undone


def test_sample_shape_is_reproducible():
    cfg = GrammarConfig()
    assert sample_shape(random.Random(7), cfg) == sample_shape(random.Random(7), cfg)
    assert sample_shape(random.Random(7), cfg) != sample_shape(random.Random(8), cfg)


def test_program_survives_a_json_round_trip():
    for shape in sample_shapes(50):
        text = json.dumps(shape.to_json())
        assert Program.from_json(json.loads(text)) == shape


def parameter_references(program):
    """Return every reference of a program as a (parameter name, Ref) pair."""
    pairs = []
    for node in program.nodes:
        for param, value in node.params.items():
            if isinstance(value, Ref):
                pairs.append((param, value))
    return pairs


def test_shape_leaves_floors_unset():
    for shape in sample_shapes(50):
        for param, ref in parameter_references(shape):
            assert ref.floor is None


# %% Instantiation


def references(program):
    """Return the wiring of a program: per node, its name, distribution, plate and references.

    A reference is given as (name, link). Its floor is left out: that is a number
    filled in by `instantiate`, not part of the wiring.
    """
    wiring = []
    for node in program.nodes:
        refs = {}
        for param, value in node.params.items():
            if isinstance(value, Ref):
                refs[param] = (value.name, value.link)
        wiring.append((node.name, node.kind, node.dist, node.plate, refs))
    return wiring


def test_counts_on_a_hand_written_program():
    program = Program(
        nodes=[
            Node("effect", "latent", "Normal", {"loc": 0.0, "scale": 1.0}, None),
            Node("noise", "latent", "HalfNormal", {"scale": 1.0}, None),
            Node("school", "latent", "Normal", {"loc": Ref("effect", "identity"), "scale": 1.0}, "schools"),
            Node("score", "observed", "Normal", {"loc": Ref("school", "identity"), "scale": 2.0}, "schools"),
            Node("passed", "observed", "Bernoulli", {"probs": Ref("effect", "sigmoid")}, "clubs"),
        ],
        plates=[Plate("schools", 8), Plate("clubs", 12)],
    )
    assert n_latents(program) == 2 + 8  # two globals, one local repeated 8 times
    assert n_tokens(program) == 10 + 8 + 12  # the latents, 8 scores, 12 pass/fail values


def test_instantiate_fills_id_sizes_and_literals_within_the_caps():
    cfg = GrammarConfig()
    for seed, shape in enumerate(sample_shapes()):
        program = instantiate(shape, random.Random(seed), cfg, f"prog_{seed}")
        assert program.id == f"prog_{seed}"
        for plate in program.plates:
            assert isinstance(plate.size, int)
            assert cfg.plate_size[0] <= plate.size <= cfg.plate_size[1]
        for node in program.nodes:
            for param, value in node.params.items():
                if not isinstance(value, Ref):
                    assert value in cfg.literals[param]
        assert n_latents(program) <= cfg.max_latents
        assert n_tokens(program) <= cfg.max_tokens


def test_instantiate_keeps_the_wiring_and_does_not_change_the_shape():
    cfg = GrammarConfig()
    for seed, shape in enumerate(sample_shapes(50)):
        before = copy.deepcopy(shape)
        program = instantiate(shape, random.Random(seed), cfg, "p")
        assert shape == before
        assert references(program) == references(shape)


def test_same_shape_gives_different_sizes_and_literals():
    cfg = GrammarConfig()
    shape = sample_shape(random.Random(4), cfg)
    sizes, literals = set(), set()
    for seed in range(20):
        program = instantiate(shape, random.Random(seed), cfg, "p")
        sizes.add(tuple(plate.size for plate in program.plates))
        literals.add(json.dumps([node.to_json()["params"] for node in program.nodes]))
    assert len(sizes) > 1
    assert len(literals) > 1


def test_same_seed_gives_identical_json():
    cfg = GrammarConfig()
    texts = []
    for _ in range(2):
        rng = random.Random(11)
        program = instantiate(sample_shape(rng, cfg), rng, cfg, "p")
        texts.append(json.dumps(program.to_json()))
    assert texts[0] == texts[1]
    assert Program.from_json(json.loads(texts[0])) == program


def test_instantiate_respects_tighter_caps():
    # The tightest caps every default shape can still meet: the largest shape has
    # 4 globals and 2 plates with 2 locals and 2 observations each, at plate size 5.
    cfg = replace(GrammarConfig(), max_latents=4 + 2 * 2 * 5, max_tokens=4 + 2 * 4 * 5)
    for seed, shape in enumerate(sample_shapes()):
        program = instantiate(shape, random.Random(seed), cfg, "p")
        assert n_latents(program) <= 24
        assert n_tokens(program) <= 44


def test_instantiate_raises_when_the_caps_cannot_be_met():
    cfg = replace(GrammarConfig(), max_tokens=5)  # the smallest program has 6 tokens
    shape = sample_shape(random.Random(0), cfg)
    with pytest.raises(RuntimeError):
        instantiate(shape, random.Random(0), cfg, "p")


def test_instantiate_gives_each_reference_the_floor_of_its_parameter():
    cfg = GrammarConfig()
    seen = set()
    for seed, shape in enumerate(sample_shapes(100)):
        program = instantiate(shape, random.Random(seed), cfg, "p")
        for param, ref in parameter_references(program):
            assert ref.floor == FLOORS[param], (param, ref)
            seen.add(str(param))
    assert seen == {str(param) for param in Param}  # every parameter was referenced at least once


def test_floors_follow_the_config():
    cfg = replace(GrammarConfig(), floors={**FLOORS, Param.RATE: 0.5})
    floors = set()
    for seed, shape in enumerate(sample_shapes(50)):
        program = instantiate(shape, random.Random(seed), cfg, "p")
        floors |= {ref.floor for param, ref in parameter_references(program) if param == "rate"}
    assert floors == {0.5}


def test_instantiate_fails_when_a_parameter_has_no_floor():
    floors = dict(FLOORS)
    del floors[Param.SCALE]
    cfg = replace(GrammarConfig(), floors=floors)
    with pytest.raises(KeyError, match="scale"):
        for seed, shape in enumerate(sample_shapes(50)):
            instantiate(shape, random.Random(seed), cfg, "p")


# %% Shape hash


def small_program():
    """Two global latents; `a` feeds both observations, `b` feeds only the second."""
    return Program(
        nodes=[
            Node("a", "latent", "Normal", {"loc": 0.0, "scale": 1.0}, None),
            Node("b", "latent", "Normal", {"loc": 0.0, "scale": 1.0}, None),
            Node("y1", "observed", "Normal", {"loc": Ref("a", "identity"), "scale": 1.0}, "p0"),
            Node("y2", "observed", "Normal", {"loc": Ref("a", "identity"), "scale": Ref("b", "softplus")}, "p0"),
        ],
        plates=[Plate("p0", 8)],
    )


def scrambled(program, rng):
    """Return the same structure with new names and a shuffled order of nodes, plates and parameters."""
    new_name = {node.name: f"v{i}" for i, node in enumerate(program.nodes)}
    new_plate = {plate.name: f"q{i}" for i, plate in enumerate(program.plates)}
    new_plate[None] = None
    nodes = []
    for node in program.nodes:
        items = list(node.params.items())
        rng.shuffle(items)
        params = {}
        for param, value in items:
            if isinstance(value, Ref):
                params[param] = Ref(new_name[value.name], value.link)
            else:
                params[param] = value
        nodes.append(Node(new_name[node.name], node.kind, node.dist, params, new_plate[node.plate]))
    plates = [Plate(new_plate[plate.name], plate.size, plate.parent) for plate in program.plates]
    rng.shuffle(nodes)
    rng.shuffle(plates)
    return Program(nodes, plates, program.id, program.shape_hash)


def test_hash_value_is_pinned():
    # A fixed expected value: if this fails, the hash function changed, and any
    # saved programs and train/test splits made with the old one are stale.
    assert shape_hash(small_program()) == "8657e146e5aaad47"


def test_hash_ignores_names_and_order():
    rng = random.Random(0)
    for shape in sample_shapes():
        other = scrambled(shape, rng)
        assert [node.name for node in other.nodes] != [node.name for node in shape.nodes]
        assert shape_hash(other) == shape_hash(shape)


def test_hash_ignores_sizes_literals_and_id():
    cfg = GrammarConfig()
    for seed, shape in enumerate(sample_shapes(100)):
        first = instantiate(shape, random.Random(seed), cfg, "first")
        second = instantiate(shape, random.Random(seed + 1000), cfg, "second")
        assert shape_hash(first) == shape_hash(second) == shape_hash(shape)


def test_instantiate_and_sample_program_store_the_hash():
    cfg = GrammarConfig()
    for seed in range(100):
        program = sample_program(random.Random(seed), cfg, f"prog_{seed}")
        assert isinstance(program.shape_hash, str)
        assert len(program.shape_hash) == 16
        assert program.shape_hash == shape_hash(program)
        assert program.to_json()["shape_hash"] == program.shape_hash


def test_hash_changes_when_a_distribution_is_swapped():
    def program(obs_dist):
        return Program(
            nodes=[
                Node("g", "latent", "HalfNormal", {"scale": 1.0}, None),
                Node("y", "observed", obs_dist, {"rate": Ref("g", "identity")}, "p0"),
            ],
            plates=[Plate("p0", 8)],
        )

    assert shape_hash(program("Exponential")) != shape_hash(program("Poisson"))


def test_hash_tells_a_shared_parent_from_separate_parents():
    shared = small_program()  # y1 and y2 both take their loc from a
    separate = small_program()
    separate.nodes[3].params["loc"] = Ref("b", "identity")  # y2 now takes its loc from b
    separate.nodes[3].params["scale"] = Ref("a", "softplus")  # and its scale from a
    # Each observation still has the same kinds of slots; only who shares a parent differs.
    assert shape_hash(shared) != shape_hash(separate)


def test_hash_changes_when_a_reference_moves_to_another_parameter():
    moved = small_program()
    moved.nodes[2].params = {"loc": 1.0, "scale": Ref("a", "softplus")}
    assert shape_hash(moved) != shape_hash(small_program())


def test_hash_changes_when_a_literal_becomes_a_reference():
    wired = small_program()
    wired.nodes[2].params["scale"] = Ref("b", "softplus")
    assert shape_hash(wired) != shape_hash(small_program())


def test_hash_changes_when_a_node_moves_to_its_own_plate():
    split = small_program()
    split.plates.append(Plate("p1", 8))
    split.nodes[3].plate = "p1"
    assert shape_hash(split) != shape_hash(small_program())


def test_hash_ignores_floors():
    raised = small_program()
    for param, ref in parameter_references(raised):
        ref.floor = 7.0
    assert parameter_references(raised)  # the program does have references
    assert shape_hash(raised) == shape_hash(small_program())


# %% Validation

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


def test_brief_example_is_valid():
    assert validate(brief_example(), GrammarConfig()) == []


def test_validate_rejects_a_missing_or_wrong_hash():
    program = brief_example()
    right = program.shape_hash
    program.shape_hash = None
    assert validate(program, GrammarConfig()) == [f"stored shape hash None does not match {right!r}"]
    program.shape_hash = "0" * 16
    assert validate(program, GrammarConfig()) == [f"stored shape hash {'0' * 16!r} does not match {right!r}"]


def test_validate_rejects_a_discrete_latent():
    program = brief_example()
    program.nodes.insert(0, Node("k", "latent", "Poisson", {"rate": 1.0}, None))
    assert validate(program, GrammarConfig()) == ["k: Poisson is not allowed for a latent node"]


def test_validate_rejects_an_out_of_scope_reference():
    # theta belongs to plate p1, so an observation in plate p2 may not use it
    program = brief_example()
    program.plates.append(Plate("p2", 8))
    program.nodes.append(Node("y2", "observed", "Normal", {"loc": Ref("theta", "identity", 0.0), "scale": 1.0}, "p2"))
    assert validate(program, GrammarConfig()) == ["y2.loc: references 'theta', a local of another plate"]


def test_validate_rejects_an_observation_with_no_reference():
    program = brief_example()
    program.nodes[3].params["loc"] = 0.0
    assert validate(program, GrammarConfig()) == ["y: an observation must reference at least one latent"]


def test_validate_rejects_an_unreachable_latent():
    # with a literal scale, theta no longer uses sigma, so nothing depends on sigma
    program = brief_example()
    program.nodes[2].params["scale"] = 1.0
    program.shape_hash = shape_hash(program)
    assert validate(program, GrammarConfig()) == ["sigma: no observation depends on this latent"]


def test_validate_rejects_a_wrong_link():
    program = brief_example()
    program.nodes[2].params["loc"] = Ref("mu", "softplus", 0.0)
    assert validate(program, GrammarConfig()) == ["theta.loc: link is 'softplus', expected 'identity'"]


def test_reference_is_saved_with_its_link_and_floor():
    ref = Ref("g0", "softplus", 1.0)
    assert ref.to_json() == {"ref": "g0", "link": "softplus", "floor": 1.0}
    assert Ref.from_json(ref.to_json()) == ref


@pytest.mark.parametrize("missing", ["link", "floor"])
def test_loading_a_reference_without_its_link_or_floor_fails(missing):
    saved = {"ref": "mu", "link": "identity", "floor": 0.0}
    del saved[missing]
    with pytest.raises(KeyError, match=missing):
        Ref.from_json(saved)


@pytest.mark.parametrize(
    "floor, expected",
    [
        (0.1, []),  # exactly the floor required for a scale
        (0.5, []),  # higher is allowed
        (None, ["theta.scale: floor None is not a number"]),
        (0.05, ["theta.scale: floor 0.05 is below the required 0.1"]),
        ("0.1", ["theta.scale: floor '0.1' is not a number"]),
        (True, ["theta.scale: floor True is not a number"]),
    ],
)
def test_validate_checks_the_floor_of_a_reference(floor, expected):
    program = brief_example()
    program.nodes[2].params["scale"].floor = floor
    assert validate(program, GrammarConfig()) == expected


def observation(name, plate):
    """Return an observation that depends on the global mu of the brief's example."""
    return Node(name, "observed", "Normal", {"loc": Ref("mu", "identity", 0.0), "scale": 1.0}, plate)


def plate_too_large(program):
    program.plates[0].size = 50


def nested_plate(program):
    program.plates[0].parent = "p0"


def three_plates(program):
    program.plates += [Plate("p2", 5), Plate("p3", 5)]
    program.nodes += [observation("y2", "p2"), observation("y3", "p3")]


def five_globals(program):
    for name in ("a", "b", "c"):
        program.nodes.insert(0, Node(name, "latent", "Normal", {"loc": 0.0, "scale": 1.0}, None))


def three_locals(program):
    for name in ("t2", "t3"):
        program.nodes.append(Node(name, "latent", "Normal", {"loc": 0.0, "scale": 1.0}, "p1"))


def three_observations(program):
    program.nodes += [observation("y2", "p1"), observation("y3", "p1")]


def observation_outside_a_plate(program):
    program.nodes.append(observation("y2", None))


def duplicate_name(program):
    program.nodes.append(observation("y", "p1"))


def unknown_plate(program):
    program.nodes[3].plate = "p9"


@pytest.mark.parametrize(
    "edit, expected",
    [
        (plate_too_large, ["plate p1: size 50 is not a whole number from 5 to 20"]),
        (nested_plate, ["plate p1: nested plates are not supported"]),
        (three_plates, ["plates: found 3, allowed 1 to 2"]),
        (five_globals, ["global latents: found 5, allowed 1 to 4"]),
        (three_locals, ["latents in plate p1: found 3, allowed 0 to 2"]),
        (three_observations, ["observations in plate p1: found 3, allowed 1 to 2"]),
        (
            observation_outside_a_plate,
            [
                "y2.loc: a global may not reference another variable",
                "observations outside a plate: found 1, allowed 0 to 0",
            ],
        ),
        (duplicate_name, ["y: name used 2 times"]),
        (
            unknown_plate,
            [
                "y.loc: references 'theta', a local of another plate",
                "y: unknown plate 'p9'",
                "observations in plate p1: found 0, allowed 1 to 2",
            ],
        ),
    ],
)
def test_validate_rejects_a_malformed_structure(edit, expected):
    program = brief_example()
    edit(program)
    assert validate(program, GrammarConfig()) == expected


@pytest.mark.parametrize(
    "setting, value, expected",
    [
        # the brief's example has 2 + 12 = 14 latent values and 14 + 12 = 26 tokens
        ("max_latents", 10, "14 latent values, allowed 2 to 10"),
        ("min_latents", 20, "14 latent values, allowed 20 to 45"),
        ("max_tokens", 20, "26 tokens, allowed at most 20"),
    ],
)
def test_validate_rejects_a_program_outside_the_caps(setting, value, expected):
    cfg = replace(GrammarConfig(), **{setting: value})
    assert validate(brief_example(), cfg) == [expected]


# %% End-to-end checks


def sample_programs(n=500, seed=0):
    rng = random.Random(seed)
    cfg = GrammarConfig()
    return [sample_program(rng, cfg, f"prog_{i:06d}") for i in range(n)]


def test_sampled_programs_are_all_valid():
    cfg = GrammarConfig()
    for program in sample_programs():
        assert validate(program, cfg) == [], program.id


def test_sampled_programs_span_the_allowed_sizes():
    cfg = GrammarConfig()
    programs = sample_programs()
    latents = [n_latents(program) for program in programs]
    tokens = [n_tokens(program) for program in programs]
    # both ends of the latent range are reached, so neither limit is cutting off too much
    assert min(latents) == cfg.min_latents == 2
    assert max(latents) == cfg.max_latents == 45
    # at most 45 latent values plus 2 plates x 2 observations x 20 items = 125 tokens
    assert max(tokens) <= 125 < cfg.max_tokens


def test_same_seed_gives_the_same_programs():
    first = [program.to_json() for program in sample_programs(n=50, seed=7)]
    again = [program.to_json() for program in sample_programs(n=50, seed=7)]
    other = [program.to_json() for program in sample_programs(n=50, seed=8)]
    assert first == again
    assert first != other


def test_min_latents_holds_when_plates_are_small():
    # with plates of 1 to 3 items, some shapes reach 4 latent values only at some sizes,
    # so the plate sizes have to be redrawn until they do
    cfg = replace(GrammarConfig(), plate_size=(1, 3), min_latents=4)
    rng = random.Random(0)
    latents = [n_latents(sample_program(rng, cfg, f"prog_{i:06d}")) for i in range(500)]
    assert min(latents) == 4


def print_shares(title, counts):
    """Print each entry of a Counter with its share of the total."""
    total = sum(counts.values())
    print(f"\n{title}")
    for key in sorted(counts):
        print(f"  {key!s:<12} {counts[key]:>6}  {100 * counts[key] / total:5.1f}%")


def test_diversity_report():
    """Print what the grammar produces. Run with: pytest -s -k diversity"""
    cfg = GrammarConfig()
    programs = sample_programs(n=2000)

    outcomes = Counter()  # what happens to each attempt at a shape
    rng = random.Random(0)
    for _ in range(5000):
        shape = _try_shape(rng, cfg)
        if shape is None:
            outcomes["no reference"] += 1
        elif not _connect(shape.nodes, rng):
            outcomes["unrepairable"] += 1
        elif len(latent_names(shape)) == 1 and shape.nodes[0].plate is None:
            outcomes["one latent"] += 1
        else:
            outcomes["kept"] += 1

    variables = Counter()  # number of latent variables -> programs
    shapes_by_size = {}  # number of latent variables -> distinct shape hashes
    latent_dists = Counter()
    obs_dists = Counter()
    slots = Counter()  # literal or reference, over every parameter
    for program in programs:
        size = sum(node.kind == "latent" for node in program.nodes)
        variables[size] += 1
        shapes_by_size.setdefault(size, set()).add(program.shape_hash)
        for node in program.nodes:
            (latent_dists if node.kind == "latent" else obs_dists)[node.dist] += 1
            for value in node.params.values():
                slots["reference" if isinstance(value, Ref) else "literal"] += 1
    distinct = len({program.shape_hash for program in programs})

    print(f"\n{distinct} distinct shapes among {len(programs)} programs")
    print_shares("shape attempts (5,000)", outcomes)
    print_shares("latent variables per program", variables)
    print("\ndistinct shapes by number of latent variables")
    for size in sorted(shapes_by_size):
        print(f"  {size!s:<12} {len(shapes_by_size[size]):>6}  of {variables[size]} programs")
    print_shares("latent distributions", latent_dists)
    print_shares("observation distributions", obs_dists)
    print_shares("parameters", slots)

    # the splits need 100 test programs with at least 60 distinct shapes, plus about
    # 1,000 training programs whose shapes are not in the test set
    assert distinct >= 1800
    assert set(latent_dists) == set(cfg.latent_dists)
    assert set(obs_dists) == set(cfg.obs_dists)

