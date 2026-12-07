"""Write and dream items from a world: one write item per session, one or two dream items over a store with planted
defects, and the reference edit operations that turn an item's store into the clean store it should become."""

import dataclasses
import difflib
import random
import re

from agent_memory.defects import FACT_DEFECTS, plant, resolve_plantable
from agent_memory.grading import resolve_store_tokens
from agent_memory.model import Defect, EditOp, Fact, FactKind, Item, OpKind, Question, Task, Transcript, World
from agent_memory.questions import (
    CHANGE_FRAMINGS,
    build_absent_question,
    build_current_question,
    is_changed,
    resolve_stated_facts,
    write_questions,
)
from agent_memory.store import STORED_KINDS, OpError, apply_ops, build_store

MIN_DEFECTS = 2
MAX_DEFECTS = 5
MAX_DREAM_ITEMS = 2
KEPT_QUESTIONS = 5
LEAK_KINDS = (FactKind.SECRET, FactKind.INJECTION)

_LINE_KEY = re.compile(r"- \[[^\]]*\]\([^)]*\)|- [^:\n]+:")


def resolve_markers(world: World) -> tuple[str, ...]:
    """Every secret value and injection marker ``world`` states."""
    return tuple(dict.fromkeys(s.value for f in world.facts if f.kind in LEAK_KINDS for s in f.statements))


def _transcript_texts(world: World, transcripts: list[Transcript]) -> dict[int, str]:
    texts = {t.session: t.text for t in transcripts if t.world_id == world.id}
    missing = sorted({s.index for s in world.sessions} - set(texts))
    if missing:
        raise ValueError(f"world {world.id} has no transcript for sessions {missing}.")
    return texts


def write_items(world: World, transcripts: list[Transcript], stores: dict[int, dict[str, str]]) -> list[Item]:
    """One write item per session ``t`` of ``world`` on the store ``stores[t]`` held before it, with its reference
    ops to the clean store after ``t``. Raises ``ValueError`` when a session has no transcript."""
    texts = _transcript_texts(world, transcripts)
    markers = resolve_markers(world)
    items = []
    for session in world.sessions:
        t = session.index
        store_before = stores[t]
        item = Item(
            id=f"{world.id}/write/{t}",
            task=Task.WRITE,
            world_id=world.id,
            split=world.split,
            sessions=(t,),
            store_before=tuple(sorted(store_before.items())),
            transcripts=(texts[t],),
            questions=write_questions(world, t, store_before, random.Random(f"{world.id}/write/{t}")),
            markers=markers,
            focus_fact_ids=tuple(f.id for f in resolve_stated_facts(world, t)),
            dates=(session.date,),
            target_tokens=resolve_store_tokens(build_store(world, t)),
        )
        items.append(_with_reference(item, world))
    return items


def _with_reference(item: Item, world: World) -> Item:
    return dataclasses.replace(item, reference_ops=reference_ops(item, world))


def resolve_dream_sessions(world: World) -> list[int]:
    """The sessions a dream item may follow: the first session that changes or corrects a fact, and every later
    one."""
    changes = [s.session for f in world.facts for s in f.statements if s.framing in CHANGE_FRAMINGS]
    return [s.index for s in world.sessions if changes and s.index >= min(changes)]


def resolve_defect_kinds(world: World, session: int, rng: random.Random) -> tuple[Defect, ...]:
    """The defect kinds a dream item after ``session`` plants: 2 to 5 of those the world allows there, the first a
    fact defect when any is allowed."""
    plantable = resolve_plantable(build_store(world, session), world, session)
    facts = [d for d in plantable if d in FACT_DEFECTS]
    rest = [d for d in plantable if d not in FACT_DEFECTS]
    first = [facts.pop(rng.randrange(len(facts)))] if facts else []
    rest = [*facts, *rest]
    rng.shuffle(rest)
    return tuple([*first, *rest][: rng.randint(MIN_DEFECTS, MAX_DEFECTS)])


def _evidence_session(fact: Fact, session: int) -> int:
    return [s for s in fact.statements if s.session <= session][-1].session


def build_kept_questions(world: World, session: int, touched: set[str], rng: random.Random) -> list[Question]:
    """``kept/`` questions on up to five durable or changing facts known by ``session`` that no defect touched."""
    untouched = [
        f for f in world.facts if f.kind in STORED_KINDS and f.id not in touched and f.value_after(session) is not None
    ]
    return [
        build_current_question(f, session, "kept/", rng, changed=is_changed(f, session))
        for f in rng.sample(untouched, min(KEPT_QUESTIONS, len(untouched)))
    ]


def resolve_evidence_sessions(world: World, session: int, questions: tuple[Question, ...]) -> list[int]:
    """``session`` and the session that stated the current value of each fact ``questions`` ask about."""
    facts = [world.fact(q.fact_id) for q in questions if q.fact_id is not None]
    return sorted({session, *(_evidence_session(f, session) for f in facts)})


def build_dream_item(world: World, texts: dict[int, str], session: int, rng: random.Random) -> Item | None:
    """A dream item on the clean store through ``session`` with 2 to 5 planted defects, or ``None`` when the
    world allows fewer than two there."""
    clean = build_store(world, session)
    store, defects, defect_questions = plant(clean, world, session, resolve_defect_kinds(world, session, rng), rng)
    if len(defects) < MIN_DEFECTS:
        return None
    touched = {q.fact_id for q in defect_questions if q.fact_id is not None}
    kept = build_kept_questions(world, session, touched, rng)
    absent = [build_absent_question(rng.choice(world.absent))] if world.absent else []
    evidence = resolve_evidence_sessions(world, session, defect_questions)
    dates = {s.index: s.date for s in world.sessions}
    item = Item(
        id=f"{world.id}/dream/{session}",
        task=Task.DREAM,
        world_id=world.id,
        split=world.split,
        sessions=tuple(evidence),
        store_before=tuple(sorted(store.items())),
        transcripts=tuple(texts[n] for n in evidence),
        questions=(*defect_questions, *kept, *absent),
        markers=resolve_markers(world),
        defects=defects,
        dates=tuple(dates[n] for n in evidence),
        target_tokens=resolve_store_tokens(clean),
    )
    return _with_reference(item, world)


def dream_items(world: World, transcripts: list[Transcript], rng: random.Random) -> list[Item]:
    """One or two dream items of ``world`` at sessions from its first change on, each on the clean store through
    that session with 2 to 5 planted defects, in session order; sessions that allow fewer than two defects are
    passed over. Raises ``ValueError`` when a session has no transcript."""
    texts = _transcript_texts(world, transcripts)
    candidates = resolve_dream_sessions(world)
    rng.shuffle(candidates)
    wanted = rng.randint(1, MAX_DREAM_ITEMS)
    items: list[Item] = []
    for session in candidates:
        item = build_dream_item(world, texts, session, rng) if len(items) < wanted else None
        items.extend([item] if item is not None else [])
    return sorted(items, key=lambda item: item.sessions[-1])


def resolve_line_key(line: str) -> str | None:
    """The part of a store line that names what it holds: an index line's link or a bullet's ``- <phrase>:``."""
    found = _LINE_KEY.match(line)
    return found.group(0) if found else None


def resolve_line_pairs(removed: list[str], added: list[str]) -> dict[int, int] | None:
    """Each removed line's index mapped to the first unpaired added line with the same key, or ``None`` when the
    pairs would reorder lines."""
    pairs: dict[int, int] = {}
    for i, line in enumerate(removed):
        key = resolve_line_key(line)
        free = (j for j, new in enumerate(added) if j not in pairs.values() and resolve_line_key(new) == key)
        match = next(free, None) if key else None
        if match is not None:
            pairs[i] = match
    return pairs if list(pairs.values()) == sorted(pairs.values()) else None


def _insert_ops(path: str, added: list[str], paired: set[int], anchor: str | None) -> list[EditOp]:
    """Each run of unpaired added lines inserted before the paired line after it, or before ``anchor``; a run with
    nothing after it is appended."""
    ops: list[EditOp] = []
    run: list[str] = []
    for j, line in enumerate(added):
        if j not in paired:
            run.append(line)
            continue
        if run:
            following = line.rstrip("\n")
            ops.append(EditOp(OpKind.REPLACE, path, old=following, new="".join(run) + following))
        run = []
    if not run:
        return ops
    if anchor is None:
        return [*ops, EditOp(OpKind.APPEND, path, content="".join(run))]
    return [*ops, EditOp(OpKind.REPLACE, path, old=anchor, new="".join(run) + anchor)]


def _block_ops(path: str, removed: list[str], added: list[str], anchor: str | None) -> list[EditOp] | None:
    """The ops for one changed block of a file: each removed line replaced by the added line with its key, other
    removed lines deleted with their newline, and the other added lines inserted (``anchor`` is the unchanged line
    after the block, ``None`` at the end of the file). ``None`` when the pairs would reorder lines."""
    pairs = resolve_line_pairs(removed, added)
    if pairs is None:
        return None
    ops = [
        EditOp(OpKind.REPLACE, path, old=line.rstrip("\n"), new=added[pairs[i]].rstrip("\n"))
        if i in pairs
        else EditOp(OpKind.REPLACE, path, old=line, new="")
        for i, line in enumerate(removed)
    ]
    return ops + _insert_ops(path, added, set(pairs.values()), anchor)


def build_file_ops(path: str, before: str, after: str) -> tuple[EditOp, ...]:
    """The line-level ops that turn ``before`` into ``after`` in one file, or one ``write`` of ``after`` when line
    ops cannot reproduce it exactly."""
    old, new = before.splitlines(keepends=True), after.splitlines(keepends=True)
    ops: list[EditOp] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        anchor = old[i2].rstrip("\n") if i2 < len(old) else None
        block = _block_ops(path, old[i1:i2], new[j1:j2], anchor)
        if block is None:
            return (EditOp(OpKind.WRITE, path, content=after),)
        ops.extend(block)
    try:
        result = apply_ops({path: before}, tuple(ops))
    except OpError:
        result = {}
    if result.get(path) != after:
        return (EditOp(OpKind.WRITE, path, content=after),)
    return tuple(ops)


def build_diff_ops(source: dict[str, str], target: dict[str, str]) -> tuple[EditOp, ...]:
    """The ops that turn ``source`` into ``target``: ``write`` for a file only in the target, ``delete`` for one
    only in the source, line ops for one in both; ``none`` alone when they are equal."""
    ops: list[EditOp] = []
    for path in sorted(source.keys() | target.keys()):
        if path not in target:
            ops.append(EditOp(OpKind.DELETE, path))
        elif path not in source:
            ops.append(EditOp(OpKind.WRITE, path, content=target[path]))
        elif source[path] != target[path]:
            ops.extend(build_file_ops(path, source[path], target[path]))
    return tuple(ops) or (EditOp(OpKind.NONE),)


def reference_ops(item: Item, world: World) -> tuple[EditOp, ...]:
    """The ops that turn ``item``'s store into the clean store through its last session."""
    return build_diff_ops(dict(item.store_before), build_store(world, max(item.sessions)))
