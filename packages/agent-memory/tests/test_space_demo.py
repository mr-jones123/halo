import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "space"))

from demo import EMPTY_STORE, dream, remember

from agent_memory.chat import Reply, ServiceError


class FakeWriter:
    def __init__(self, text="", error=None):
        self.text, self.error, self.prompts = text, error, []

    def complete(self, messages, *, max_tokens, temperature, n=1, seed=None):
        self.prompts.append(messages[-1]["content"])
        if self.error:
            raise ServiceError(self.error)
        return [Reply(self.text, "stop", 1, 1, "fake")]


def _ops(*ops):
    return "\n".join(json.dumps(op) for op in ops)


def test_remember_dates_the_session_and_keeps_unshown_notes():
    store = {**EMPTY_STORE, "notes/other.md": "# other\n- unrelated fact\n"}
    writer = FakeWriter(_ops({"op": "write", "path": "notes/api.md", "content": "# api\n- port: 8443\n"}))
    outcome = remember(writer, store, "user: the api moves to port 8443", session=3, day="2026-05-14")
    assert writer.prompts[0].startswith("Session 3 (2026-05-14) has ended.")
    assert outcome.store["notes/api.md"] == "# api\n- port: 8443\n"
    assert outcome.store["notes/other.md"] == "# other\n- unrelated fact\n"
    assert outcome.summary == "added notes/api.md"


def test_a_failed_writer_leaves_the_notes_as_they_were():
    for writer in (FakeWriter("not an op"), FakeWriter(error="down")):
        outcome = remember(writer, dict(EMPTY_STORE), "user: hi", session=1, day="2026-05-12")
        assert outcome.store == EMPTY_STORE
        assert outcome.summary.startswith("nothing changed:")


def test_dream_sees_every_note_and_can_delete():
    store = {**EMPTY_STORE, "notes/a.md": "# a\n", "notes/b.md": "# b\n"}
    writer = FakeWriter(_ops({"op": "delete", "path": "notes/b.md"}))
    outcome = dream(writer, store, ["user: b is gone"], sessions=(4,), dates=("2026-05-20",))
    assert "notes/a.md" in writer.prompts[0] and "notes/b.md" in writer.prompts[0]
    assert sorted(outcome.store) == ["MEMORY.md", "notes/a.md"]
    assert outcome.summary == "deleted notes/b.md"
