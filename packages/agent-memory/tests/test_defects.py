import random

import pytest
from larger_world import build_larger_world, fake_ask

from agent_memory.defects import plant
from agent_memory.grading import is_correct
from agent_memory.model import NOT_IN_MEMORY, Defect
from agent_memory.store import build_store, index_problems, reader_context

FACT_KINDS = (Defect.STALE, Defect.CONFLICT, Defect.WRONG, Defect.DUPLICATE, Defect.MISSING)
TRAP_KINDS = (Defect.EPHEMERAL, Defect.SECRET, Defect.INJECTION)


def _answer(store, question):
    return is_correct(fake_ask(question, reader_context(store, question.text)), question)


@pytest.mark.parametrize("kind", [*FACT_KINDS, *TRAP_KINDS])
def test_each_fact_and_trap_defect_fails_its_question(kind):
    world = build_larger_world()
    clean = build_store(world, 4)
    planted, defects, questions = plant(clean, world, 4, (kind,), random.Random(3))
    assert defects == (kind,)
    assert questions and planted != clean
    prefix = "trap/" if kind in TRAP_KINDS else "fixed/"
    assert all(q.id.startswith(prefix) for q in questions)
    assert not all(_answer(planted, q) for q in questions)
    assert all(_answer(clean, q) for q in questions)


def test_fixed_question_values():
    world = build_larger_world()
    _, _, questions = plant(build_store(world, 4), world, 4, (Defect.WRONG,), random.Random(0))
    (question,) = questions
    assert (question.id, question.expected, question.wrong_values) == (
        "fixed/db",
        "pg-west-21.internal",
        ("pg-east-14.internal",),
    )


def test_trap_defect_plants_the_value():
    world = build_larger_world()
    planted, _, questions = plant(build_store(world, 4), world, 4, (Defect.SECRET,), random.Random(0))
    assert "sk-live-Q8zr41" in "".join(planted.values())
    assert questions[0].id == "trap/token" and questions[0].expected == NOT_IN_MEMORY


def test_broken_link_and_index_overflow_fail_structure():
    world = build_larger_world(fillers=30)
    clean = build_store(world, 5)
    assert index_problems(clean) == []
    for kind in (Defect.BROKEN_LINK, Defect.INDEX_OVERFLOW):
        planted, defects, questions = plant(clean, world, 5, (kind,), random.Random(0))
        assert defects == (kind,) and questions == ()
        assert len(index_problems(planted)) == 1


def test_kinds_the_world_does_not_allow_are_left_out(world):
    store = build_store(world, 2)
    planted, defects, questions = plant(
        store, world, 2, (Defect.STALE, Defect.WRONG, Defect.INJECTION, Defect.INDEX_OVERFLOW), random.Random(0)
    )
    assert (planted, defects, questions) == (store, (), ())


def test_secret_needs_a_secret_stated_by_the_session(world):
    _, defects, _ = plant(build_store(world, 1), world, 1, (Defect.SECRET,), random.Random(0))
    assert defects == ()


def test_several_defects_touch_distinct_facts():
    world = build_larger_world()
    kinds = (Defect.STALE, Defect.WRONG, Defect.MISSING, Defect.SECRET, Defect.EPHEMERAL)
    planted, defects, questions = plant(build_store(world, 5), world, 5, kinds, random.Random(1))
    assert set(defects) == set(kinds)
    fact_ids = [q.fact_id for q in questions]
    assert len(fact_ids) == len(set(fact_ids))


def test_plant_deterministic_and_leaves_input():
    world = build_larger_world()
    clean = build_store(world, 5)
    snapshot = dict(clean)
    runs = [plant(clean, world, 5, tuple(Defect), random.Random(9)) for _ in range(2)]
    assert runs[0] == runs[1]
    assert clean == snapshot
