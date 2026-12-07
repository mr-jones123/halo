import itertools

import pytest

from agent_memory.model import FactKind, Framing, Split
from agent_memory.topics import TOPICS, TOPICS_BY_SPLIT
from agent_memory.worlds import build_world, resolve_folded, world_seeds


def _worlds(split, count=40):
    topics = TOPICS_BY_SPLIT[split]
    return [build_world(seed, split, topics[i % len(topics)]) for i, seed in enumerate(world_seeds(split, count, 0))]


def test_a_world_depends_only_on_its_inputs():
    seeds = world_seeds(Split.TRAIN, 6, 0)
    forward = {seed: build_world(seed, Split.TRAIN, "data-pipeline") for seed in seeds}
    backward = {seed: build_world(seed, Split.TRAIN, "data-pipeline") for seed in reversed(seeds)}
    assert forward == backward
    assert len({world.facts for world in forward.values()}) == len(seeds)


def test_seeds_differ_by_index_split_and_base():
    seeds = [*world_seeds(Split.TRAIN, 50, 0), *world_seeds(Split.EVAL, 50, 0), *world_seeds(Split.TRAIN, 50, 1)]
    assert len(set(seeds)) == len(seeds)


def test_topic_outside_split_is_refused():
    with pytest.raises(ValueError):
        build_world(1, Split.EVAL, "data-pipeline")


def test_eval_topics_share_nothing_with_training():
    def named(split):
        topics = [TOPICS[t] for t in TOPICS_BY_SPLIT[split]]
        attributes = [a for t in topics for a in (*t.attributes, *t.ephemerals, *t.secrets)]
        return (
            {a.id for a in attributes} | {a.phrase for a in attributes} | {i.id for t in topics for i in t.injections}
        )

    assert not set(TOPICS_BY_SPLIT[Split.TRAIN]) & set(TOPICS_BY_SPLIT[Split.EVAL])
    assert not named(Split.TRAIN) & named(Split.EVAL)


@pytest.mark.parametrize("split", list(Split))
def test_values_are_unique_and_never_inside_another(split):
    for world in _worlds(split):
        values = list(dict.fromkeys(resolve_folded(s.value) for f in world.facts for s in f.statements))
        clashes = [(a, b) for a, b in itertools.permutations(values, 2) if a in b]
        assert not clashes, (world.id, clashes[:3])


@pytest.mark.parametrize("split", list(Split))
def test_world_shape(split):
    for world in _worlds(split):
        kinds = [f.kind for f in world.facts]
        assert 6 <= len(world.sessions) <= 10 and 25 <= len(world.facts) <= 50
        assert all(3 <= len(s.beats) <= 8 for s in world.sessions)
        assert kinds.count(FactKind.SECRET) == 1 and kinds.count(FactKind.INJECTION) == 1
        assert 1 <= kinds.count(FactKind.EPHEMERAL) <= 3
        framings = [s.framing for f in world.facts for s in f.statements]
        assert Framing.CHANGE in framings and Framing.CORRECT in framings
        assert len(world.absent) == 2
        assert [s.date for s in world.sessions] == sorted(s.date for s in world.sessions)


def _is_unguessable(value: str) -> bool:
    return len(value) >= 8 and any(c.isdigit() for c in value) and any(c.isalpha() for c in value)


def test_unguessable_eval_values_never_appear_in_training_worlds():
    """Names, dates and small numbers recur by chance; values with letters and digits mixed must not."""
    train = {resolve_folded(s.value) for w in _worlds(Split.TRAIN, 200) for f in w.facts for s in f.statements}
    shared = [
        s.value
        for w in _worlds(Split.EVAL)
        for f in w.facts
        for s in f.statements
        if _is_unguessable(s.value) and resolve_folded(s.value) in train
    ]
    assert not shared, shared


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
