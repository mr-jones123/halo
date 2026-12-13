import json

from agent_memory.chat import Reply
from agent_memory.evaluate import build_world_run as v1_world_run
from agent_memory.model import NOT_IN_MEMORY, Transcript
from agent_memory.store import build_store
from agent_memory.v2.evaluate import build_summary, build_world_run
from agent_memory.v2.ops import format_ops
from agent_memory.v2.targets import session_ops


class ReferenceWriter:
    def __init__(self, world):
        self.world, self.session = world, 0

    def complete(self, messages, *, max_tokens, temperature, n=1, seed=None):
        self.session += 1
        return [Reply(format_ops(session_ops(self.world, self.session)), "stop", 1, 7, "fake")]


class GarbageWriter:
    def complete(self, messages, *, max_tokens, temperature, n=1, seed=None):
        return [Reply("I updated the memory.", "stop", 1, 5, "fake")]


class CleanStoreWriter:
    """A v1 writer that rewrites the whole clean store each session."""

    def __init__(self, world):
        self.world, self.session = world, 0

    def complete(self, messages, *, max_tokens, temperature, n=1, seed=None):
        self.session += 1
        store = build_store(self.world, self.session)
        text = "\n".join(json.dumps({"op": "write", "path": p, "content": c}) for p, c in store.items())
        return [Reply(text, "stop", 1, 5, "fake")]


def oracle(question, context):
    """A reader that answers the expected value when the context names it, so it scores a store's content."""
    if question.expected != NOT_IN_MEMORY and question.expected in context:
        return question.expected
    for value in question.wrong_values:
        if value in context:
            return value
    return NOT_IN_MEMORY


def _transcripts(world):
    return [Transcript(world.id, s.index, f"talk {s.index}", "t") for s in world.sessions]


def test_reference_writer_scores_like_the_clean_store(world):
    run = build_world_run(ReferenceWriter(world), oracle, world, _transcripts(world), 100)
    assert run.store == build_store(world, 3)
    clean = v1_world_run(CleanStoreWriter(world), oracle, world, _transcripts(world), 100)
    assert [a.correct for a in run.answers] == [a.correct for a in clean.answers]
    summary = build_summary([run])
    assert summary["end_to_end"]["overall"] == 1.0
    assert summary["efficiency"]["ops_failed_share"] == 0.0
    assert summary["efficiency"]["writer_calls"] == 3


def test_garbage_leaves_the_state_unchanged_and_counts_as_failed(world):
    run = build_world_run(GarbageWriter(), oracle, world, _transcripts(world), 100)
    assert run.store == build_store(world, 0)
    summary = build_summary([run])
    assert summary["efficiency"]["ops_failed_share"] == 1.0
    assert summary["end_to_end"]["changed"] == 0.0
    assert summary["end_to_end"]["traps"] == 1.0
