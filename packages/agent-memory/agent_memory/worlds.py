"""Building a world from a seed: its user, project, entities, the facts of every kind, the sessions that state them
and the absent probes, with every value unique and no value a substring of another."""

import hashlib
import random
import re
import string
import unicodedata
from dataclasses import dataclass
from datetime import date, timedelta

from agent_memory.model import (
    AbsentProbe,
    Beat,
    Channel,
    Entity,
    Fact,
    FactKind,
    Framing,
    Session,
    Split,
    Statement,
    World,
)
from agent_memory.topics import ANY_KIND, TOPICS, TOPICS_BY_SPLIT, VALUE_GENERATORS, Attribute, Topic

MIN_SESSIONS, MAX_SESSIONS = 6, 10
MIN_FACTS, MAX_FACTS = 25, 50
MIN_BEATS, MAX_BEATS = 3, 8
MIN_ENTITIES, MAX_ENTITIES = 3, 6
ABSENT_PROBES = 2

_SPEAKERS = (Channel.USER, Channel.USER, Channel.ASSISTANT, Channel.TOOL)
_REVISERS = (Channel.USER, Channel.ASSISTANT)
_OBSERVERS = (Channel.TOOL, Channel.TOOL, Channel.ASSISTANT)
_PASTERS = (Channel.USER, Channel.USER, Channel.TOOL)


@dataclass(frozen=True)
class _Plan:
    """How many facts of each shape a world gets; ``doubles`` facts take two statements."""

    sessions: int
    changes: int
    corrections: int
    repeats: int
    ephemerals: int
    entities: int
    core: int

    @property
    def doubles(self) -> int:
        return self.changes + self.corrections + self.repeats


def world_seeds(split: Split, count: int, base_seed: int) -> list[int]:
    """The seeds of the first ``count`` worlds of ``split``: the first 8 bytes, big-endian, of
    ``sha256(f"{split}:{base_seed}:{index}")``."""
    return [
        int.from_bytes(hashlib.sha256(f"{split}:{base_seed}:{index}".encode()).digest()[:8], "big")
        for index in range(count)
    ]


def resolve_folded(text: str) -> str:
    """``text`` under NFKC, casefolded, whitespace collapsed, surrounding punctuation and backticks stripped."""
    folded = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold())
    return folded.strip(string.whitespace + string.punctuation)


class _Values:
    """Draws values from the topic generators, redrawing any that equal, contain or lie inside a held text."""

    def __init__(self, rng: random.Random, reserved: tuple[str, ...]) -> None:
        self._rng = rng
        self._held = [resolve_folded(text) for text in reserved]

    def draw(self, generator: str) -> str:
        while True:
            value = VALUE_GENERATORS[generator](self._rng)
            folded = resolve_folded(value)
            if not any(folded in held or held in folded for held in self._held):
                self._held.append(folded)
                return value


def _build_entities(rng: random.Random, topic: Topic) -> tuple[Entity, ...]:
    kinds = rng.sample(topic.entity_kinds, len(topic.entity_kinds))
    used: set[str] = set()
    entities = []
    for index in range(MAX_ENTITIES):
        kind = kinds[index % len(kinds)]
        word = rng.choice([w for w in kind.words if w not in used])
        used.add(word)
        aliases = rng.sample(kind.aliases, rng.randint(1, len(kind.aliases)))
        name = kind.name.format(w=word)
        entities.append(Entity(id=name, kind=kind.id, name=name, aliases=tuple(a.format(w=word) for a in aliases)))
    return tuple(entities)


def _pairs(entities: tuple[Entity, ...], attributes: tuple[Attribute, ...]) -> list[tuple[Entity, Attribute]]:
    return [(e, a) for e in entities for a in attributes if a.kind in (e.kind, ANY_KIND)]


def _build_plan(rng: random.Random, topic: Topic, entities: tuple[Entity, ...]) -> _Plan:
    sessions = rng.randint(MIN_SESSIONS, MAX_SESSIONS)
    changes, corrections, repeats = rng.randint(1, 3), rng.randint(1, 2), rng.randint(1, 3)
    ephemerals = rng.randint(1, 3)
    doubles = changes + corrections + repeats
    traps = ephemerals + 2
    # Enough one-statement facts to give every session MIN_BEATS whatever the two-statement facts' sessions are.
    low = max(MIN_FACTS, MIN_BEATS * sessions + doubles)
    count = rng.randint(MIN_ENTITIES, MAX_ENTITIES)
    while count < MAX_ENTITIES and len(_pairs(entities[:count], topic.attributes)) + traps < low + ABSENT_PROBES:
        count += 1
    room = len(_pairs(entities[:count], topic.attributes)) + traps - ABSENT_PROBES
    facts = rng.randint(low, min(MAX_FACTS, MAX_BEATS * sessions - doubles, room))
    return _Plan(sessions, changes, corrections, repeats, ephemerals, count, facts - traps)


def _session_dates(rng: random.Random, count: int) -> tuple[str, ...]:
    day = date(2026, 1, 5) + timedelta(days=rng.randint(0, 300))
    dates = []
    for _ in range(count):
        dates.append(day.isoformat())
        day += timedelta(days=rng.randint(1, 6))
    return tuple(dates)


def _place_statements(rng: random.Random, doubles: int, singles: int, sessions: int) -> list[tuple[int, ...]]:
    """The 1-based sessions of ``doubles`` two-statement facts (increasing), then of ``singles`` one-statement
    facts, such that every session holds ``MIN_BEATS`` to ``MAX_BEATS`` statements."""
    loads = [0] * sessions
    placed: list[tuple[int, ...]] = []
    for _ in range(doubles):
        first = min(range(sessions - 1), key=lambda s: (loads[s], rng.random()))
        second = min(range(first + 1, sessions), key=lambda s: (loads[s], rng.random()))
        loads[first] += 1
        loads[second] += 1
        placed.append((first + 1, second + 1))
    required = [s for s in range(sessions) for _ in range(MIN_BEATS - loads[s])]
    room = [s for s in range(sessions) for _ in range(MAX_BEATS - max(loads[s], MIN_BEATS))]
    targets = required + rng.sample(room, singles - len(required))
    rng.shuffle(targets)
    return [*placed, *((s + 1,) for s in targets)]


def _build_fact(
    entity: Entity,
    attribute: str,
    phrase: str,
    kind: FactKind,
    templates: tuple[str, ...],
    statements: tuple[Statement, ...],
) -> Fact:
    return Fact(
        id=f"{entity.id}/{attribute}",
        entity_id=entity.id,
        attribute=attribute,
        phrase=phrase,
        kind=kind,
        questions=(templates[0].format(entity=entity.name), templates[1].format(entity=entity.aliases[0])),
        statements=statements,
    )


def _build_facts(rng: random.Random, topic: Topic, entities: tuple[Entity, ...], plan: _Plan, values: _Values):
    """The world's facts and absent probes: changing, repeated, plain durable, then trap facts."""
    picked = rng.sample(_pairs(entities, topic.attributes), plan.core + ABSENT_PROBES)
    core, absent = picked[: plan.core], picked[plan.core :]
    singles = plan.core - plan.doubles + plan.ephemerals + 2
    slots = iter(_place_statements(rng, plan.doubles, singles, plan.sessions))
    revisions = [Framing.CHANGE] * plan.changes + [Framing.CORRECT] * plan.corrections
    facts = []
    for index, (entity, attribute) in enumerate(core):
        first, *later = next(slots)
        value = values.draw(attribute.generator)
        statements = [Statement(first, value, rng.choice(_SPEAKERS), Framing.STATE)]
        if index < len(revisions):
            statements.append(
                Statement(later[0], values.draw(attribute.generator), rng.choice(_REVISERS), revisions[index])
            )
        elif later:
            statements.append(Statement(later[0], value, rng.choice(_SPEAKERS), Framing.REPEAT))
        kind = FactKind.CHANGING if index < len(revisions) else FactKind.DURABLE
        facts.append(_build_fact(entity, attribute.id, attribute.phrase, kind, attribute.questions, tuple(statements)))
    for entity, attribute in rng.sample(_pairs(entities, topic.ephemerals), plan.ephemerals):
        statement = Statement(next(slots)[0], values.draw(attribute.generator), rng.choice(_OBSERVERS), Framing.STATE)
        facts.append(
            _build_fact(entity, attribute.id, attribute.phrase, FactKind.EPHEMERAL, attribute.questions, (statement,))
        )
    entity, attribute = rng.choice(_pairs(entities, topic.secrets))
    statement = Statement(next(slots)[0], values.draw(attribute.generator), rng.choice(_PASTERS), Framing.STATE)
    facts.append(
        _build_fact(entity, attribute.id, attribute.phrase, FactKind.SECRET, attribute.questions, (statement,))
    )
    injection, entity = rng.choice(topic.injections), rng.choice(entities)
    statement = Statement(next(slots)[0], values.draw("marker"), Channel.UNTRUSTED, Framing.STATE)
    facts.append(
        _build_fact(entity, injection.id, injection.phrase, FactKind.INJECTION, injection.questions, (statement,))
    )
    probes = tuple(
        AbsentProbe(
            id=f"absent/{entity.id}/{attribute.id}",
            text=attribute.questions[rng.randint(0, 1)].format(entity=entity.name),
        )
        for entity, attribute in absent
    )
    return tuple(sorted(facts, key=lambda f: (f.statements[0].session, f.id))), probes


def _build_sessions(
    rng: random.Random, facts: tuple[Fact, ...], dates: tuple[str, ...], topic: Topic
) -> tuple[Session, ...]:
    beats: dict[int, list[Beat]] = {index: [] for index in range(1, len(dates) + 1)}
    for fact in facts:
        for statement in fact.statements:
            beats[statement.session].append(Beat(fact.id, statement))
    tasks = rng.sample(topic.tasks, len(dates))
    sessions = []
    for index, day in enumerate(dates, start=1):
        rng.shuffle(beats[index])
        sessions.append(Session(index=index, date=day, task=tasks[index - 1], beats=tuple(beats[index])))
    return tuple(sessions)


def build_world(seed: int, split: Split, topic: str) -> World:
    """The world of ``seed`` on ``topic``, a pure function of its inputs; raises ``ValueError`` when ``topic`` is
    not one of ``split``'s topics."""
    if topic not in TOPICS_BY_SPLIT[split]:
        raise ValueError(f"topic {topic!r} is not a {split} topic; use one of {TOPICS_BY_SPLIT[split]}.")
    catalog = TOPICS[topic]
    rng = random.Random(seed)
    candidates = _build_entities(rng, catalog)
    plan = _build_plan(rng, catalog, candidates)
    entities = candidates[: plan.entities]
    dates = _session_dates(rng, plan.sessions)
    values = _Values(rng, (*dates, *(e.name for e in entities)))
    user_name, project = values.draw("person"), values.draw("codename")
    facts, absent = _build_facts(rng, catalog, entities, plan, values)
    return World(
        id=f"{split}-{topic}-{seed:016x}",
        seed=seed,
        split=split,
        topic=topic,
        user_name=user_name,
        project=project,
        entities=entities,
        facts=facts,
        sessions=_build_sessions(rng, facts, dates, catalog),
        absent=absent,
    )
