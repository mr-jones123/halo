"""What the Satoru Space does to a visitor's notes, apart from its UI and its model: remember one session, dream
over the notes, recall from them. The prompts are the ones the writer was trained and evaluated on."""

from collections.abc import Sequence
from dataclasses import dataclass

from agent_memory.chat import ChatClient
from agent_memory.mcp_server import build_change_summary
from agent_memory.model import INDEX_PATH, Item, Task
from agent_memory.prompts import resolve_relevant_notes
from agent_memory.roles import build_task_item, resolve_writer_step

MAX_TOKENS = 4096
EMPTY_STORE = {INDEX_PATH: "# Memory\n"}


@dataclass(frozen=True)
class Outcome:
    """The notes after one writer call, the writer's raw output, and what changed or why nothing did."""

    store: dict[str, str]
    output: str
    summary: str


def remember(writer: ChatClient, store: dict[str, str], transcript: str, *, session: int, day: str) -> Outcome:
    """Store what lasts from ``transcript``, session ``session`` on ``day``, showing the writer the index and the
    notes that match the session best, as the eval does."""
    shown = resolve_relevant_notes(store, transcript)
    item = build_task_item(
        Task.WRITE, shown, [transcript], item_id="space/remember", sessions=(session,), dates=(day,)
    )
    return _apply(writer, store, item)


def dream(
    writer: ChatClient,
    store: dict[str, str],
    transcripts: Sequence[str],
    *,
    sessions: tuple[int, ...],
    dates: tuple[str, ...],
) -> Outcome:
    """Fix stale, wrong and duplicated notes in ``store``, checking them against ``transcripts``."""
    item = build_task_item(Task.DREAM, store, transcripts, item_id="space/dream", sessions=sessions, dates=dates)
    return _apply(writer, store, item)


def _apply(writer: ChatClient, store: dict[str, str], item: Item) -> Outcome:
    step = resolve_writer_step(writer, item, max_tokens=MAX_TOKENS)
    output = step.reply.text if step.reply else ""
    if step.error:
        return Outcome(store, output, f"nothing changed: {step.error}")
    shown = dict(item.store_before)
    after = {**{path: text for path, text in store.items() if path not in shown}, **step.store}
    return Outcome(after, output, build_change_summary(store, after))
