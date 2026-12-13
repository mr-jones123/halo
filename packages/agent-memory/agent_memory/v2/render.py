"""The v2 state rendered for the reader in v1's note shape: one note per entity with a current fact, each fact's
current value with the session that set it and its earlier values as history, and the ``MEMORY.md`` index. Episodic
rows and links do not render."""

from itertools import pairwise

from agent_memory.model import INDEX_PATH
from agent_memory.store import build_index_summary, build_slug
from agent_memory.v2.db import FactRow, State


def _fact_bullet(attribute: str, rows: list[FactRow]) -> str:
    current = rows[-1]
    previously = {
        prev.value: nxt.at for prev, nxt in pairwise(rows) if prev.value != nxt.value and prev.value != current.value
    }
    history = "".join(f" (previously {old} until {date})" for old, date in previously.items())
    return f"- {attribute}: {current.value} (session {current.session}, {current.at}){history}"


def render_store(state: State) -> dict[str, str]:
    """``state`` as ``dict[path, text]``, entities and facts in the order they were first written."""
    index_lines = ["# Memory"]
    store: dict[str, str] = {}
    for entity in state.live_entities().values():
        facts = [(attribute, rows) for (owner, attribute), rows in state.facts.items() if owner == entity.id]
        if not facts:
            continue
        path = f"notes/{build_slug(entity.name)}.md"
        if path in store:
            path = f"notes/{build_slug(entity.name)}-{entity.id}.md"
        store[path] = "\n".join([f"# {entity.name}", *(_fact_bullet(a, rows) for a, rows in facts)]) + "\n"
        summary = build_index_summary(entity.aliases, [attribute for attribute, _ in facts])
        index_lines.append(f"- [{entity.name}]({path}): {summary}")
    return {INDEX_PATH: "\n".join(index_lines) + "\n", **store}


def render_listing(state: State) -> str:
    """The compact listing of ``state`` the writer sees: every entity id with its name, type and other names, then
    each current fact as ``attribute = value``."""
    lines = []
    for entity in state.live_entities().values():
        aliases = f"; also called {', '.join(entity.aliases)}" if entity.aliases else ""
        lines.append(f"{entity.id} ({entity.type}{aliases})")
        lines.extend(
            f"  {attribute} = {rows[-1].value}"
            for (owner, attribute), rows in state.facts.items()
            if owner == entity.id
        )
    return "\n".join(lines) or "(empty)"
