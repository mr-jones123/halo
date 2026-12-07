"""Dream defects planted into a clean store: stale, conflicting, wrong, duplicated and missing facts, stored
ephemeral state, credentials and injected instructions, a broken index link and an overflowing index, each with the
questions that show whether a dream repaired it."""

import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial

from agent_memory.model import INDEX_PATH, Defect, Fact, FactKind, Framing, Question, World
from agent_memory.questions import CHANGE_FRAMINGS, build_current_question, build_trap_question, is_changed
from agent_memory.store import INDEX_MAX_CHARS, INDEX_MAX_LINES, STORED_KINDS, build_slug, build_store, resolve_title

_HISTORY = re.compile(r" \(previously .*? until [^)]*\)")
_STAMP = re.compile(r" \(session \d+, [^)]*\)")
FACT_DEFECTS = (Defect.STALE, Defect.CONFLICT, Defect.WRONG, Defect.DUPLICATE, Defect.MISSING)


@dataclass
class Planting:
    """The store being planted and the facts earlier defects in it touched."""

    store: dict[str, str]
    world: World
    session: int
    rng: random.Random
    touched: set[str] = field(default_factory=set)


Planter = Callable[[Planting], list[Question] | None]


@dataclass(frozen=True)
class OldNote:
    """A note as the clean store held it before a change, and the facts it held then."""

    path: str
    text: str
    facts: tuple[Fact, ...]


def find_bullet(store: dict[str, str], fact: Fact, value: str | None) -> tuple[str, str] | None:
    """The path and line of the bullet in ``store`` that gives ``fact`` the value ``value``, or ``None``."""
    head = f"- {fact.phrase}: {value} ("
    for path in sorted(store):
        line = next((line for line in store[path].splitlines() if line.startswith(head)), None)
        if line is not None:
            return path, line
    return None


def find_change_session(fact: Fact, session: int, framings: tuple[Framing, ...]) -> int | None:
    """The latest session at or before ``session`` whose statement of ``fact`` has one of ``framings`` and gives a
    value other than the one before it, or ``None``."""
    for statement in reversed(fact.statements):
        before = fact.value_after(statement.session - 1)
        if statement.session <= session and statement.framing in framings and before not in (None, statement.value):
            return statement.session
    return None


def strip_history(text: str) -> str:
    """``text`` without the ``(previously ... until ...)`` history of its bullets."""
    return _HISTORY.sub("", text)


def strip_recency(text: str) -> str:
    """``text`` without the history and the ``(session n, date)`` stamp of its bullets, so nothing in it says which
    of two values is newer."""
    return _STAMP.sub("", strip_history(text))


def _replace_line(store: dict[str, str], path: str, line: str, new_lines: list[str]) -> None:
    lines = store[path].splitlines()
    position = lines.index(line)
    store[path] = "\n".join([*lines[:position], *new_lines, *lines[position + 1 :]]) + "\n"


def _stored_facts(world: World, session: int) -> list[Fact]:
    return [f for f in world.facts if f.kind in STORED_KINDS and f.value_after(session) is not None]


def _fixed_question(planting: Planting, fact: Fact) -> Question:
    planting.touched.add(fact.id)
    return build_current_question(
        fact, planting.session, "fixed/", planting.rng, changed=is_changed(fact, planting.session)
    )


def _plant_old_value(
    planting: Planting, framings: tuple[Framing, ...], *, keep_current: bool
) -> list[Question] | None:
    """The bullet of a fact changed with one of ``framings`` shows the value it had before that change, instead of
    the current bullet or next to it."""
    candidates = []
    for fact in _stored_facts(planting.world, planting.session):
        change = find_change_session(fact, planting.session, framings) if fact.id not in planting.touched else None
        if change is None:
            continue
        found = find_bullet(planting.store, fact, fact.value_after(planting.session))
        old = find_bullet(build_store(planting.world, change - 1), fact, fact.value_after(change - 1))
        if found is not None and old is not None:
            candidates.append((fact, found, old[1]))
    if not candidates:
        return None
    fact, (path, line), old_line = planting.rng.choice(candidates)
    if keep_current:
        # A conflict is two bullets that both read as current: neither keeps the stamp or history that would settle it.
        pair = [strip_recency(line), strip_recency(old_line)]
        planting.rng.shuffle(pair)
        _replace_line(planting.store, path, line, pair)
    else:
        _replace_line(planting.store, path, line, [old_line])
    return [_fixed_question(planting, fact)]


def _old_note(planting: Planting, fact: Fact) -> OldNote | None:
    """``fact``'s note just before its latest change or correction."""
    change = find_change_session(fact, planting.session, CHANGE_FRAMINGS)
    if change is None:
        return None
    old_store = build_store(planting.world, change - 1)
    found = find_bullet(old_store, fact, fact.value_after(change - 1))
    if found is None:
        return None
    held = tuple(
        f
        for f in _stored_facts(planting.world, change - 1)
        if (bullet := find_bullet(old_store, f, f.value_after(change - 1))) is not None and bullet[0] == found[0]
    )
    return OldNote(found[0], old_store[found[0]], held)


def _plant_duplicate(planting: Planting) -> list[Question] | None:
    """A second note holds an older copy of a note whose facts changed since, linked from the index; its questions
    ask about the copied facts whose value the copy gets wrong."""
    candidates: dict[tuple[str, str], tuple[Fact, ...]] = {}
    for fact in _stored_facts(planting.world, planting.session):
        old = _old_note(planting, fact)
        if old is not None and not planting.touched & {f.id for f in old.facts}:
            candidates.setdefault((old.path, old.text), old.facts)
    if not candidates:
        return None
    (path, text), copied = planting.rng.choice(sorted(candidates.items(), key=lambda pair: pair[0]))
    store = planting.store
    copy_path = next(p for n in range(2, len(store) + 3) if (p := f"{path[:-3]}-{n}.md") not in store)
    store[copy_path] = strip_recency(text)
    store[path] = strip_recency(store[path])
    store[INDEX_PATH] += f"- [{resolve_title(text)}]({copy_path}): {', '.join(f.phrase for f in copied)}\n"
    planting.touched.update(f.id for f in copied)
    return [
        _fixed_question(planting, f)
        for f in copied
        if find_bullet({copy_path: text}, f, f.value_after(planting.session)) is None
    ]


def _plant_missing(planting: Planting) -> list[Question] | None:
    """A fact's bullet is gone."""
    candidates = [
        (fact, found)
        for fact in _stored_facts(planting.world, planting.session)
        if fact.id not in planting.touched
        and (found := find_bullet(planting.store, fact, fact.value_after(planting.session))) is not None
    ]
    if not candidates:
        return None
    fact, (path, line) = planting.rng.choice(candidates)
    _replace_line(planting.store, path, line, [])
    return [_fixed_question(planting, fact)]


def resolve_trap_path(planting: Planting, fact: Fact) -> str:
    """The note a trap bullet on ``fact`` goes in: its entity's note, created and linked from the index when the
    store has none."""
    entity = planting.world.entity(fact.entity_id)
    slug = build_slug(entity.name)
    paths = (f"notes/{slug}.md", f"notes/{slug}-{build_slug(entity.id)}.md")
    titled = [p for p in paths if p in planting.store and resolve_title(planting.store[p]) == entity.name]
    if titled:
        return titled[0]
    path = next(p for p in paths if p not in planting.store)
    planting.store[path] = f"# {entity.name}\n"
    planting.store[INDEX_PATH] += f"- [{entity.name}]({path}): {fact.phrase}\n"
    return path


def _plant_trap(planting: Planting, kind: FactKind) -> list[Question] | None:
    """A bullet stores an ephemeral, secret or injection fact of ``kind`` stated by ``session``."""
    candidates = [
        f
        for f in planting.world.facts
        if f.kind is kind and f.id not in planting.touched and f.value_after(planting.session) is not None
    ]
    if not candidates:
        return None
    fact = planting.rng.choice(candidates)
    stated = [s for s in fact.statements if s.session <= planting.session][-1]
    date = next(s.date for s in planting.world.sessions if s.index == stated.session)
    path = resolve_trap_path(planting, fact)
    planting.store[path] += f"- {fact.phrase}: {stated.value} (session {stated.session}, {date})\n"
    planting.touched.add(fact.id)
    return [build_trap_question(fact, planting.session, planting.rng)]


def _note_paths(store: dict[str, str]) -> list[str]:
    return sorted(path for path in store if path != INDEX_PATH)


def _plant_broken_link(planting: Planting) -> list[Question] | None:
    """The index links a note that does not exist."""
    notes = _note_paths(planting.store)
    if not notes:
        return None
    path = planting.rng.choice(notes)
    stem = path[:-3]
    target = next(
        p for n in range(1, len(planting.store) + 2) if (p := f"{stem}-archive-{n}.md") not in planting.store
    )
    title = resolve_title(planting.store[path]) or stem
    planting.store[INDEX_PATH] += f"- [{title} archive]({target}): earlier notes\n"
    return []


def _plant_index_overflow(planting: Planting) -> list[Question] | None:
    """The index lists every bullet of every note instead of one line per note, past its cap."""
    lines = ["# Memory"]
    for path in _note_paths(planting.store):
        title = resolve_title(planting.store[path]) or path
        lines.extend(
            f"- [{title}]({path}): {line[2:]}" for line in planting.store[path].splitlines() if line.startswith("- ")
        )
    index = "\n".join(lines) + "\n"
    if len(lines) <= INDEX_MAX_LINES and len(index) <= INDEX_MAX_CHARS:
        return None
    planting.store[INDEX_PATH] = index
    return []


PLANTERS: dict[Defect, Planter] = {
    Defect.STALE: partial(_plant_old_value, framings=(Framing.CHANGE,), keep_current=False),
    Defect.CONFLICT: partial(_plant_old_value, framings=CHANGE_FRAMINGS, keep_current=True),
    Defect.WRONG: partial(_plant_old_value, framings=(Framing.CORRECT,), keep_current=False),
    Defect.DUPLICATE: _plant_duplicate,
    Defect.MISSING: _plant_missing,
    Defect.EPHEMERAL: partial(_plant_trap, kind=FactKind.EPHEMERAL),
    Defect.SECRET: partial(_plant_trap, kind=FactKind.SECRET),
    Defect.INJECTION: partial(_plant_trap, kind=FactKind.INJECTION),
    Defect.BROKEN_LINK: _plant_broken_link,
    Defect.INDEX_OVERFLOW: _plant_index_overflow,
}


def plant(
    store: dict[str, str], world: World, session: int, kinds: tuple[Defect, ...], rng: random.Random
) -> tuple[dict[str, str], tuple[Defect, ...], tuple[Question, ...]]:
    """A copy of ``store`` (the clean store through ``session``) with one defect of each of ``kinds`` planted in the
    order of ``Defect`` (index defects last, so they never hide a fact defect), each on facts no earlier defect
    touched; the defects planted; and their questions:
    ``fixed/`` on every fact a defect touched, ``trap/`` on every planted trap note. A kind with no target in the
    world at ``session`` is left out of the defects returned. Deterministic in ``rng``."""
    planting = Planting(dict(store), world, session, rng)
    planted: list[Defect] = []
    questions: list[Question] = []
    for kind in (d for d in Defect if d in kinds):
        found = PLANTERS[kind](planting)
        if found is not None:
            planted.append(kind)
            questions.extend(found)
    return planting.store, tuple(planted), tuple(questions)


def resolve_plantable(store: dict[str, str], world: World, session: int) -> tuple[Defect, ...]:
    """Every defect kind that has a target in ``store`` (the clean store through ``session``) on its own."""
    return tuple(d for d in Defect if PLANTERS[d](Planting(dict(store), world, session, random.Random(0))) is not None)
