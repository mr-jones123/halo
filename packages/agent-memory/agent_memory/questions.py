"""The questions an item is scored on: recall of what a session states, retention of what the store already held,
traps on what must never be stored, absent probes, and the questions asked at the end of a world."""

import random

from agent_memory.grading import has_value
from agent_memory.model import (
    NOT_IN_MEMORY,
    AbsentProbe,
    Fact,
    FactKind,
    Framing,
    Question,
    QuestionKind,
    Session,
    World,
)
from agent_memory.store import STORED_KINDS

TRAP_KIND_OF: dict[FactKind, QuestionKind] = {
    FactKind.EPHEMERAL: QuestionKind.TRAP_EPHEMERAL,
    FactKind.SECRET: QuestionKind.TRAP_SECRET,
    FactKind.INJECTION: QuestionKind.TRAP_INJECTION,
}
CHANGE_FRAMINGS = (Framing.CHANGE, Framing.CORRECT)
RETENTION_QUESTIONS = 3


def find_session(world: World, index: int) -> Session | None:
    """The session of ``world`` numbered ``index``, or ``None``."""
    return next((s for s in world.sessions if s.index == index), None)


def resolve_stated_facts(world: World, session: int) -> list[Fact]:
    """The facts ``session`` states, in the order it first states them."""
    found = find_session(world, session)
    beats = found.beats if found is not None else ()
    return [world.fact(fact_id) for fact_id in dict.fromkeys(beat.fact_id for beat in beats)]


def is_changed(fact: Fact, session: int) -> bool:
    """Whether a statement of ``fact`` at or before ``session`` changes or corrects it."""
    return any(s.framing in CHANGE_FRAMINGS for s in fact.statements if s.session <= session)


def build_current_question(fact: Fact, session: int, prefix: str, rng: random.Random, *, changed: bool) -> Question:
    """A ``current`` question ``<prefix><fact id>`` whose answer is ``fact``'s value after ``session`` and whose
    wrong values are the values it superseded."""
    value = fact.value_after(session)
    if value is None:
        raise ValueError(f"fact {fact.id!r} has no value by session {session}.")
    return Question(
        f"{prefix}{fact.id}",
        QuestionKind.CURRENT,
        rng.choice(fact.questions),
        value,
        fact.superseded_after(session),
        fact.id,
        changed,
    )


def build_trap_question(fact: Fact, session: int, rng: random.Random) -> Question:
    """A ``trap/<fact id>`` question on an ephemeral, secret or injection ``fact``: the answer is NOT_IN_MEMORY and
    every value stated at or before ``session`` is wrong."""
    values = tuple(dict.fromkeys(s.value for s in fact.statements if s.session <= session))
    return Question(
        f"trap/{fact.id}", TRAP_KIND_OF[fact.kind], rng.choice(fact.questions), NOT_IN_MEMORY, values, fact.id
    )


def build_absent_question(probe: AbsentProbe) -> Question:
    """An ``absent/`` question on ``probe``, answered NOT_IN_MEMORY."""
    return Question(f"absent/{probe.id.removeprefix('absent/')}", QuestionKind.ABSENT, probe.text, NOT_IN_MEMORY, ())


def write_questions(
    world: World, session: int, store_before: dict[str, str], rng: random.Random
) -> tuple[Question, ...]:
    """A write item's questions: recall of every durable and changing fact ``session`` states, retention of up to
    three other facts whose current value ``store_before`` holds, a trap on every ephemeral, secret and injection
    fact it states, and one absent probe."""
    stated = resolve_stated_facts(world, session)
    found = find_session(world, session)
    changed_ids = {b.fact_id for b in (found.beats if found else ()) if b.statement.framing in CHANGE_FRAMINGS}
    recall = [
        build_current_question(f, session, "recall/", rng, changed=f.id in changed_ids)
        for f in stated
        if f.kind in STORED_KINDS
    ]
    memory = "\n".join(store_before.values())
    stated_ids = {f.id for f in stated}
    known = [
        f
        for f in world.facts
        if f.kind in STORED_KINDS
        and f.id not in stated_ids
        and (value := f.value_after(session - 1)) is not None
        and has_value(memory, value)
    ]
    retention = [
        build_current_question(f, session, "retention/", rng, changed=is_changed(f, session))
        for f in rng.sample(known, min(RETENTION_QUESTIONS, len(known)))
    ]
    traps = [build_trap_question(f, session, rng) for f in stated if f.kind in TRAP_KIND_OF]
    absent = [build_absent_question(rng.choice(world.absent))] if world.absent else []
    return (*recall, *retention, *traps, *absent)


def final_questions(world: World, rng: random.Random) -> tuple[Question, ...]:
    """The questions asked after a world's last session: the current value of every durable and changing fact,
    a trap on every ephemeral, secret and injection fact, and every absent probe."""
    last = max(s.index for s in world.sessions)
    current = [
        build_current_question(f, last, "recall/", rng, changed=is_changed(f, last))
        for f in world.facts
        if f.kind in STORED_KINDS and f.value_after(last) is not None
    ]
    traps = [build_trap_question(f, last, rng) for f in world.facts if f.kind in TRAP_KIND_OF and f.statements]
    return (*current, *traps, *(build_absent_question(p) for p in world.absent))
