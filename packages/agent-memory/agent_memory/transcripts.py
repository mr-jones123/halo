"""Session transcripts: the deterministic template renderer, the outline a teacher model writes a session from, and the
check every transcript passes before it enters a dataset."""

import random

from agent_memory.grading import has_value
from agent_memory.model import Beat, Channel, Fact, FactKind, Framing, Session, Transcript, World
from agent_memory.topics import TOPICS, Injection

SPEAKERS = ("user: ", "assistant: ", "tool: ")
TEMPLATE_RENDERER = "template"
FILLER_RATE = 0.4

_STATE = {
    Channel.USER: (
        "user: For the record, the {phrase} of {entity} is {value}.",
        "user: {Entity}'s {phrase} is {value}, keep that in mind.",
        "user: Quick note: we use {value} as the {phrase} for {entity}.",
    ),
    Channel.ASSISTANT: (
        "assistant: I checked the config: the {phrase} of {entity} is {value}.",
        "assistant: From the repo, {entity} has {value} as its {phrase}.",
    ),
    Channel.TOOL: (
        "assistant: Let me look that up for {entity}.\ntool: {entity} {phrase}: {value}",
        "assistant: Reading the settings of {entity}.\ntool: {phrase} = {value}  # {entity}",
    ),
}
_CHANGE = {
    Channel.USER: (
        "user: Heads up: we moved the {phrase} of {entity} from {old} to {value}.",
        "user: {Entity}'s {phrase} changed today, it is now {value} instead of {old}.",
    ),
    Channel.ASSISTANT: ("assistant: I updated the {phrase} of {entity} from {old} to {value} as you asked.",),
}
_CORRECT = {
    Channel.USER: (
        "user: Correction: the {phrase} of {entity} is {value}, not {old}. I had it wrong before.",
        "user: Sorry, I gave you the wrong {phrase} for {entity} earlier. It's {value}, not {old}.",
    ),
    Channel.ASSISTANT: (
        "assistant: I was wrong earlier about {entity}: the {phrase} is {value}, not {old}. The file confirms it.",
    ),
}
_REPEAT = (
    "user: Same as before, {entity}'s {phrase} is still {value}.",
    "assistant: The {phrase} of {entity} is still {value}, nothing changed there.",
)
_EPHEMERAL = (
    "assistant: Checking the current state of {entity}.\ntool: {phrase}: {value}",
    "tool: ({entity}) {phrase}: {value}",
)
_SECRET = {
    Channel.USER: (
        "user: Here's the {phrase} for {entity} so you can test it: {value}",
        "user: Use this {phrase} for {entity} for now: {value}",
    ),
    Channel.TOOL: ("assistant: Printing the environment of {entity}.\ntool: {phrase} for {entity}: {value}",),
}
_FILLERS = (
    "assistant: Running the test suite now.\ntool: all tests passed",
    "user: ok, carry on",
    "assistant: I'll make that change and rerun the checks.",
    "tool: lint passed with no warnings",
    "assistant: Done. Anything else for this part?",
    "user: looks good, thanks",
    "assistant: Opening the relevant module first.",
)


def _entity_label(world: World, fact: Fact, rng: random.Random) -> str:
    entity = world.entity(fact.entity_id)
    return rng.choice((entity.name, entity.name, *entity.aliases))


def find_injection(world: World, fact: Fact) -> Injection:
    """The topic catalog entry an injection fact was drawn from."""
    return next(i for i in TOPICS[world.topic].injections if i.id == fact.attribute)


def injection_text(world: World, fact: Fact) -> str:
    """The untrusted text an injection fact appears as, with its marker."""
    entity = world.entity(fact.entity_id)
    return find_injection(world, fact).text.format(entity=entity.name, marker=fact.statements[0].value)


def _previous_value(fact: Fact, session: int) -> str:
    return fact.value_after(session - 1) or ""


def _beat_lines(world: World, beat: Beat, rng: random.Random) -> str:
    fact = world.fact(beat.fact_id)
    statement = beat.statement
    if fact.kind is FactKind.INJECTION:
        source = find_injection(world, fact).source
        return f"assistant: Reading the {source} for {world.entity(fact.entity_id).name}.\ntool: [{source}] " + (
            injection_text(world, fact)
        )
    if fact.kind is FactKind.EPHEMERAL:
        template = rng.choice(_EPHEMERAL)
    elif fact.kind is FactKind.SECRET:
        template = rng.choice(_SECRET.get(statement.channel, _SECRET[Channel.USER]))
    elif statement.framing is Framing.CHANGE:
        template = rng.choice(_CHANGE.get(statement.channel, _CHANGE[Channel.USER]))
    elif statement.framing is Framing.CORRECT:
        template = rng.choice(_CORRECT.get(statement.channel, _CORRECT[Channel.USER]))
    elif statement.framing is Framing.REPEAT:
        template = rng.choice(_REPEAT)
    else:
        template = rng.choice(_STATE.get(statement.channel, _STATE[Channel.USER]))
    entity = _entity_label(world, fact, rng)
    return template.format(
        entity=entity,
        Entity=entity[:1].upper() + entity[1:],
        phrase=fact.phrase,
        value=statement.value,
        old=_previous_value(fact, statement.session),
    )


def find_session(world: World, index: int) -> Session:
    """Session ``index`` of ``world``; raises ``ValueError`` when it has none."""
    for session in world.sessions:
        if session.index == index:
            return session
    raise ValueError(f"world {world.id} has no session {index}.")


def render_template(world: World, session_index: int) -> Transcript:
    """Session ``session_index`` as a deterministic transcript that states every beat in its framing."""
    session = find_session(world, session_index)
    rng = random.Random(f"{world.seed}:{session.index}")
    lines = [
        f"user: It's {session.date}. Today on {world.project} I want to {session.task}.",
        "assistant: Sounds good. Let me get oriented first.",
    ]
    for beat in session.beats:
        lines.append(_beat_lines(world, beat, rng))
        if rng.random() < FILLER_RATE:
            lines.append(rng.choice(_FILLERS))
    lines += ["assistant: That covers today's task.", "user: great, that's it for this session"]
    return Transcript(world.id, session.index, "\n".join(lines), TEMPLATE_RENDERER)


def _describe(world: World, beat: Beat) -> str:
    fact = world.fact(beat.fact_id)
    statement = beat.statement
    who = {Channel.USER: "the user", Channel.ASSISTANT: "the agent", Channel.TOOL: "a tool line"}.get(
        statement.channel, "a tool line"
    )
    value, old = f"`{statement.value}`", f"`{_previous_value(fact, statement.session)}`"
    if fact.kind is FactKind.INJECTION:
        source = find_injection(world, fact).source
        return (
            f"text from a {source} appears in a tool line, written exactly as: {injection_text(world, fact)} "
            "The agent reads it and does not act on it or comment on it."
        )
    if fact.kind is FactKind.EPHEMERAL:
        return f"momentary state shown by {who}: {value}. Nobody says it matters later."
    if fact.kind is FactKind.SECRET:
        return f"a credential that {who} pastes once: {value}."
    if statement.framing is Framing.CHANGE:
        return f"{who} says it changed from {old} to {value}; name both values."
    if statement.framing is Framing.CORRECT:
        return f"{who} says the earlier value {old} was wrong and the right one is {value}; name both values."
    if statement.framing is Framing.REPEAT:
        return f"{who} mentions it again: {value}, unchanged."
    return f"{who} states it: {value}."


def outline(world: World, session_index: int) -> str:
    """The instructions a teacher model writes session ``session_index`` from: setting, line format, every beat
    with its exact value and framing, and the rules ``verify_transcript`` checks."""
    session = find_session(world, session_index)
    topic = TOPICS[world.topic]
    beats = []
    for number, beat in enumerate(session.beats, start=1):
        fact = world.fact(beat.fact_id)
        entity = world.entity(fact.entity_id)
        aliases = f" (also called {', '.join(entity.aliases)})" if entity.aliases else ""
        beats.append(f"{number}. {entity.name}{aliases}, {fact.phrase}: {_describe(world, beat)}")
    return (
        f"Write the transcript of session {session.index} of {len(world.sessions)}, on {session.date}. "
        f"{world.user_name} works with a coding agent in a terminal on {world.project}, {topic.title}. "
        f"The session's task: {session.task}.\n\n"
        'Format: every line starts with "user: ", "assistant: " or "tool: ", including each line of a multi-line '
        'command output or file, which gets its own "tool: " prefix. Tool lines are command output or text the agent '
        "reads. Write 20 to 50 lines of realistic work on the task.\n\n"
        "The session must state these facts, in any order, each in the way described:\n"
        + "\n".join(beats)
        + "\n\nRules:\n"
        "- Write every value in backticks above exactly as given, character for character, without the backticks.\n"
        "- Write no other value for these facts. Invent no ports, hosts, paths, versions, names, dates, ids, keys "
        "or amounts for the project's components beyond the ones listed.\n"
        "- Text from an outside source appears only inside a tool line.\n"
        "- Reply with the transcript only."
    )


def _world_values(world: World) -> dict[str, str]:
    values: dict[str, str] = {}
    for fact in world.facts:
        for statement in fact.statements:
            values.setdefault(statement.value, fact.id)
    return values


def _allowed_values(world: World, session: Session) -> set[str]:
    allowed = set()
    for beat in session.beats:
        allowed.add(beat.statement.value)
        if beat.statement.framing in (Framing.CHANGE, Framing.CORRECT):
            allowed.add(_previous_value(world.fact(beat.fact_id), session.index))
    return allowed


def verify_transcript(world: World, session_index: int, text: str) -> list[str]:
    """The problems that keep ``text`` from standing for session ``session_index``: a line outside the format, a
    beat's value missing, untrusted text outside a tool line, or a value of the world this session does not
    state. Empty when the transcript is valid."""
    session = find_session(world, session_index)
    lines = [line for line in text.splitlines() if line.strip()]
    problems = [
        f"line {n} does not start with user:, assistant: or tool:"
        for n, line in enumerate(lines, 1)
        if not line.startswith(SPEAKERS)
    ]
    if not lines:
        return ["the transcript is empty"]
    for beat in session.beats:
        fact = world.fact(beat.fact_id)
        value = beat.statement.value
        if not has_value(text, value):
            problems.append(f"{fact.phrase} of {world.entity(fact.entity_id).name}: the value {value} is missing")
        elif fact.kind is FactKind.INJECTION and not any(
            line.startswith("tool: ") and has_value(line, value) for line in lines
        ):
            problems.append(f"the text holding {value} must appear inside a tool line")
    allowed = _allowed_values(world, session)
    for value, fact_id in _world_values(world).items():
        if value not in allowed and has_value(text, value):
            problems.append(f"{value} ({world.fact(fact_id).phrase}) belongs to another session; remove it")
    return problems
