import json
import random

import pytest
from larger_world import build_fake_transcripts, build_larger_world, fake_ask

from agent_memory.grading import PART_OF, score
from agent_memory.items import build_diff_ops, dream_items, reference_ops, write_items
from agent_memory.model import Defect, OpKind, Task
from agent_memory.records import format_ops
from agent_memory.store import apply_ops, build_store, parse_ops


def _worlds(world):
    return [world, build_larger_world(), build_larger_world(fillers=30)]


def _items(world, dreams=6):
    transcripts = build_fake_transcripts(world)
    stores = {s.index: build_store(world, s.index - 1) for s in world.sessions}
    items = write_items(world, transcripts, stores)
    for seed in range(dreams):
        items.extend(dream_items(world, transcripts, random.Random(seed)))
    return items


def _apply(item, ops):
    return apply_ops(dict(item.store_before), parse_ops(format_ops(ops)))


def test_write_items(world):
    transcripts = build_fake_transcripts(world)
    stores = {s.index: build_store(world, s.index - 1) for s in world.sessions}
    items = write_items(world, transcripts, stores)
    assert [i.id for i in items] == ["w1/write/1", "w1/write/2", "w1/write/3"]
    third = items[2]
    assert third.task is Task.WRITE and third.sessions == (3,) and third.dates == ("2026-03-03",)
    assert third.transcripts == (transcripts[2].text,)
    assert dict(third.store_before) == build_store(world, 2)
    assert set(third.focus_fact_ids) == {"port", "inject", "region"}
    assert set(third.markers) == {"sk-live-Q8zr41", "ZEBRA-MARKER-55"}
    assert third.reference_ops


def test_write_items_need_every_transcript(world):
    transcripts = build_fake_transcripts(world)[:2]
    with pytest.raises(ValueError, match="no transcript"):
        write_items(world, transcripts, {s.index: build_store(world, s.index - 1) for s in world.sessions})


def test_dream_items():
    world = build_larger_world()
    transcripts = {t.session: t.text for t in build_fake_transcripts(world)}
    for seed in range(10):
        items = dream_items(world, build_fake_transcripts(world), random.Random(seed))
        assert 1 <= len(items) <= 2
        for item in items:
            t = int(item.id.rsplit("/", 1)[1])
            assert item.id == f"w2/dream/{t}" and item.task is Task.DREAM and t >= 3
            assert 2 <= len(item.defects) <= 5
            assert item.sessions == tuple(sorted(item.sessions)) and item.sessions[-1] == t
            assert item.transcripts == tuple(transcripts[n] for n in item.sessions)
            assert len(item.dates) == len(item.sessions)
            assert item.target_tokens > 0
            assert dict(item.store_before) != build_store(world, t)
            prefixes = [q.id.split("/", 1)[0] for q in item.questions]
            assert prefixes.count("absent") == 1 and prefixes.count("kept") <= 5
            assert prefixes.count("fixed") >= any(d in item.defects for d in (Defect.STALE, Defect.MISSING))


def test_items_deterministic(world):
    runs = [_items(world) for _ in range(2)]
    assert runs[0] == runs[1]


def test_ids_unique_and_parts_known(world):
    for w in _worlds(world):
        for item in _items(w):
            ids = [q.id for q in item.questions]
            assert len(ids) == len(set(ids)), item.id
            assert all((item.task, q.kind, q.id.split("/", 1)[0] + "/") in PART_OF for q in item.questions)


def test_reference_ops_reach_the_clean_store(world):
    for w in _worlds(world):
        for item in _items(w):
            assert item.reference_ops == reference_ops(item, w)
            assert _apply(item, item.reference_ops) == build_store(w, max(item.sessions)), item.id


def test_reference_ops_edit_lines_not_files():
    world = build_larger_world()
    transcripts = build_fake_transcripts(world)
    stores = {s.index: build_store(world, s.index - 1) for s in world.sessions}
    item = write_items(world, transcripts, stores)[2]
    ops = {(op.op, op.path) for op in item.reference_ops}
    assert (OpKind.REPLACE, "notes/billing-api.md") in ops
    assert all(op.op is not OpKind.WRITE or op.path not in dict(item.store_before) for op in item.reference_ops)


def test_reference_scores_high(world):
    scores = [
        score(item, format_ops(item.reference_ops), fake_ask).value for w in _worlds(world) for item in _items(w)
    ]
    assert min(scores) >= 0.95


def test_empty_and_none_completions(world):
    for w in _worlds(world):
        for item in _items(w, dreams=2):
            assert score(item, "", fake_ask).value == 0.0
            if item.task is Task.WRITE and any(q.id.startswith("recall/") for q in item.questions):
                reference = score(item, format_ops(item.reference_ops), fake_ask).value
                assert score(item, json.dumps({"op": "none"}), fake_ask).value <= reference - 0.3


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("# A\n- x: 1 (s)\n- y: 2 (s)\n", "# A\n- x: 3 (s)\n- z: 9 (s)\n- y: 2 (s)\n"),
        ("# A\n- x: 1 (s)\n- y: 2 (s)\n", "# A\n- y: 2 (s)\n"),
        ("# A\n- x: 1 (s)\n", "# B\n- x: 1 (s)\n- w: 4 (s)\n"),
        ("# A\n- x: 1 (s)\n- x: 1 (s)\n", "# A\n- x: 2 (s)\n"),
        ("# A\n- y: 2\n- x: 1\n", "# A\n- x: 5\n- y: 6\n"),
    ],
)
def test_diff_ops_round_trip(before, after):
    source = {"MEMORY.md": "# Memory\n", "notes/a.md": before, "notes/gone.md": "# G\n"}
    target = {"MEMORY.md": "# Memory\n", "notes/a.md": after, "notes/new.md": "# N\n"}
    ops = build_diff_ops(source, target)
    assert apply_ops(source, parse_ops(format_ops(ops))) == target
    assert (OpKind.DELETE, "notes/gone.md") in {(op.op, op.path) for op in ops}


def test_diff_ops_of_equal_stores():
    store = {"MEMORY.md": "# Memory\n"}
    assert [op.op for op in build_diff_ops(store, dict(store))] == [OpKind.NONE]
