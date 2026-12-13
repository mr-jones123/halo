"""What the Satoru Space does to a visitor's memory, apart from its UI and its model: remember one session into a v2
store, recall from it, and read its history. A visitor's memory is the list of op batches it accepted; each call
replays them into an in-memory SQLite store, so the store is the one the eval scored."""

from dataclasses import dataclass

from agent_memory.chat import ChatClient, ServiceError
from agent_memory.mcp_server import build_change_summary
from agent_memory.store import OpError, reader_context
from agent_memory.v2.db import MemoryDB
from agent_memory.v2.ops import parse_ops
from agent_memory.v2.prompts import writer_messages
from agent_memory.v2.render import render_store

MAX_TOKENS = 4096

type Batch = tuple[str, int, str]


@dataclass(frozen=True)
class Outcome:
    """The batches after one writer call, the writer's raw output, the rendered notes before and after, and what
    changed or why nothing did."""

    batches: tuple[Batch, ...]
    output: str
    before: dict[str, str]
    after: dict[str, str]
    summary: str


def replay(batches: tuple[Batch, ...]) -> MemoryDB:
    """A fresh in-memory store with every accepted batch applied in order."""
    db = MemoryDB()
    for completion, session, day in batches:
        db.apply(parse_ops(completion), session=session, at=day)
    return db


def notes(batches: tuple[Batch, ...]) -> dict[str, str]:
    return render_store(replay(batches).state())


def _write(writer: ChatClient, db: MemoryDB, transcript: str, session: int, day: str) -> tuple[str, str]:
    """The writer's output for one session and an error, empty when its ops applied to ``db``."""
    messages = writer_messages(db.state(), session, day, transcript)
    try:
        reply = writer.complete(messages, max_tokens=MAX_TOKENS, temperature=0.0)[0]
    except ServiceError as err:
        return "", f"writer service: {err}"
    try:
        db.apply(parse_ops(reply.text), session=session, at=day)
    except OpError as err:
        return reply.text, f"ops failed: {err}"
    return reply.text, ""


def remember(writer: ChatClient, batches: tuple[Batch, ...], transcript: str, *, session: int, day: str) -> Outcome:
    """Store what lasts from ``transcript``, session ``session`` on ``day``; a failed call, parse or apply keeps the
    memory as it was and says why."""
    db = replay(batches)
    before = render_store(db.state())
    output, error = _write(writer, db, transcript, session, day)
    if error:
        return Outcome(batches, output, before, before, f"nothing changed: {error}")
    after = render_store(db.state())
    return Outcome((*batches, (output, session, day)), output, before, after, build_change_summary(before, after))


def recall(batches: tuple[Batch, ...], question: str) -> str:
    """What the reader sees for ``question``: the index head and the top search passages over the rendered notes."""
    return reader_context(notes(batches), question)


def history(batches: tuple[Batch, ...]) -> list[dict]:
    """Every row the store holds, oldest first, across the semantic, episodic and entity tables."""
    db = replay(batches)
    rows = [{"table": table, **row} for table in ("entities", "semantic", "episodic") for row in db.rows(table)]
    return sorted(rows, key=lambda row: (row["session"], row["table"], row["row_id"]))
