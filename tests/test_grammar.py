"""Tests for the program grammar."""

import copy
import json
import random
from dataclasses import replace

import pytest

from programs.grammar import (
    LITERALS,
    PARAMS,
    SUPPORT,
    GrammarConfig,
    Node,
    Plate,
    Program,
    Ref,
    Support,
    _connect,
    _reaches_obs,
    instantiate,
    link_for,
    n_latents,
    n_tokens,
    sample_program,
    sample_shape,
    shape_hash,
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


def test_connect_fails_when_there_is_no_free_slot():
    nodes = [
        Node("mu", "latent", "Normal", {"loc": None, "scale": None}, None),
        Node("tau", "latent", "HalfNormal", {"scale": None}, None),
        Node("y", "observed", "Poisson", {"rate": Ref("tau", "identity")}, "p0"),
    ]
    assert _connect(nodes, random.Random(0)) is False


def test_sample_shape_is_reproducible():
    cfg = GrammarConfig()
    assert sample_shape(random.Random(7), cfg) == sample_shape(random.Random(7), cfg)
    assert sample_shape(random.Random(7), cfg) != sample_shape(random.Random(8), cfg)


def test_program_survives_a_json_round_trip():
    for shape in sample_shapes(50):
        text = json.dumps(shape.to_json())
        assert Program.from_json(json.loads(text)) == shape


# %% Instantiation


def references(program):
    """Return the wiring of a program: per node, its name, distribution, plate and references."""
    wiring = []
    for node in program.nodes:
        refs = {param: value for param, value in node.params.items() if isinstance(value, Ref)}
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
