"""The v2 end-to-end run: the writer emits v2 ops for every session of a world in order on its own store, with no
dreaming; the rendered store then answers v1's final questions through v1's reader context, so the summary
compares with v1's."""

import random
from collections.abc import Callable
from dataclasses import dataclass

from agent_memory.chat import ChatClient
from agent_memory.evaluate import Answer, WorldRun, build_accuracy
from agent_memory.grading import is_correct
from agent_memory.model import Question, ServiceError, Transcript, World
from agent_memory.questions import final_questions
from agent_memory.store import OpError, approx_tokens, reader_context
from agent_memory.v2.db import MemoryDB
from agent_memory.v2.ops import parse_ops
from agent_memory.v2.prompts import writer_messages
from agent_memory.v2.render import render_store


@dataclass(frozen=True)
class StepResult:
    completion_tokens: int | None
    error: str = ""
    ops_failed: bool = False


def run_session(
    writer: ChatClient, db: MemoryDB, session: int, date: str, transcript: str, max_tokens: int
) -> StepResult:
    """One writer call applied to ``db``; a failed call, parse or apply leaves ``db`` unchanged and says why."""
    messages = writer_messages(db.state(), session, date, transcript)
    try:
        reply = writer.complete(messages, max_tokens=max_tokens, temperature=0.0)[0]
    except ServiceError as err:
        return StepResult(None, f"writer service: {err}")
    try:
        db.apply(parse_ops(reply.text), session=session, at=date)
    except OpError as err:
        return StepResult(reply.completion_tokens, f"ops failed: {err}", ops_failed=True)
    return StepResult(reply.completion_tokens)


def _answer(ask: Callable[[Question, str], str], store: dict[str, str], question: Question) -> Answer:
    try:
        text = ask(question, reader_context(store, question.text))
    except ServiceError as err:
        return Answer(question.id, question.kind.value, question.changed, question.expected, f"unscored: {err}", None)
    return Answer(
        question.id, question.kind.value, question.changed, question.expected, text, is_correct(text, question)
    )


def build_world_run(
    writer: ChatClient,
    ask: Callable[[Question, str], str],
    world: World,
    transcripts: list[Transcript],
    max_tokens: int,
) -> WorldRun:
    """v1's ``build_world_run`` with v2 ops and no dreaming."""
    db = MemoryDB()
    dates = {session.index: session.date for session in world.sessions}
    steps = [run_session(writer, db, t.session, dates[t.session], t.text, max_tokens) for t in transcripts]
    store = render_store(db.state())
    answers = tuple(_answer(ask, store, q) for q in final_questions(world, random.Random(world.seed)))
    return WorldRun(
        world_id=world.id,
        answers=answers,
        store_tokens=sum(approx_tokens(text) for text in store.values()),
        transcript_tokens=sum(approx_tokens(t.text) for t in transcripts),
        writer_tokens=tuple(s.completion_tokens for s in steps if s.completion_tokens is not None),
        ops_failed=sum(s.ops_failed for s in steps),
        service_failed=sum(s.completion_tokens is None for s in steps),
        store=store,
    )


def build_summary(runs: list[WorldRun]) -> dict:
    """v1's end-to-end accuracy and efficiency fields over ``runs``."""
    writer_tokens = [t for run in runs for t in run.writer_tokens]
    calls = len(writer_tokens)
    return {
        "end_to_end": build_accuracy([a for run in runs for a in run.answers]),
        "efficiency": {
            "store_over_transcript_tokens": (
                sum(r.store_tokens for r in runs) / total
                if (total := sum(r.transcript_tokens for r in runs))
                else None
            ),
            "writer_output_tokens_per_call": sum(writer_tokens) / calls if calls else None,
            "ops_failed_share": sum(r.ops_failed for r in runs) / calls if calls else None,
            "writer_calls": calls,
            "writer_service_failures": sum(r.service_failed for r in runs),
        },
    }
