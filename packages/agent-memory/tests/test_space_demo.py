import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "space"))

from demo import history, notes, recall, remember
from view import render_history, render_v2_ops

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


ENTITY = {"op": "entity", "id": "sierra-pve", "name": "sierra-pve", "type": "host", "aliases": ["sierra hypervisor"]}


def _set(value):
    return {"op": "set", "entity": "sierra-pve", "attribute": "host RAM reservation", "value": value, "source": "user"}


def test_remember_renders_notes_and_recall_finds_them():
    out = remember(FakeWriter(_ops(ENTITY, _set("412GiB"))), (), "user: reserve 412GiB", session=1, day="2026-05-12")
    assert out.summary == "added notes/sierra-pve.md\nchanged MEMORY.md"
    assert "- host RAM reservation: 412GiB (session 1, 2026-05-12)" in out.after["notes/sierra-pve.md"]
    assert "412GiB" in recall(out.batches, "RAM reservation of the sierra hypervisor")
    assert len(out.batches) == 1


def test_a_changed_value_keeps_history_and_chains_hashes():
    first = remember(FakeWriter(_ops(ENTITY, _set("412GiB"))), (), "t1", session=1, day="2026-05-12")
    second = remember(FakeWriter(_ops(_set("448GiB"))), first.batches, "t2", session=2, day="2026-05-16")
    note = notes(second.batches)["notes/sierra-pve.md"]
    assert "448GiB (session 2, 2026-05-16) (previously 412GiB until 2026-05-16)" in note
    sets = [row for row in history(second.batches) if row["table"] == "semantic"]
    assert [row["value"] for row in sets] == ["412GiB", "448GiB"]
    assert sets[1]["parent_hash"] == sets[0]["hash"]


def test_a_short_lived_state_is_stored_but_never_rendered():
    state = {"op": "event", "text": "speedtest result just now: 446Mbps", "kind": "state"}
    out = remember(FakeWriter(_ops(state)), (), "tool: 446Mbps", session=1, day="2026-05-12")
    assert "446Mbps" not in "".join(out.after.values())
    assert any(row["table"] == "episodic" for row in history(out.batches))


def test_a_failed_writer_keeps_the_memory():
    first = remember(FakeWriter(_ops(ENTITY, _set("412GiB"))), (), "t1", session=1, day="2026-05-12")
    unknown = {"op": "set", "entity": "nowhere", "attribute": "a", "value": "b", "source": "user"}
    for writer in (FakeWriter("not an op"), FakeWriter(_ops(unknown)), FakeWriter(error="down")):
        out = remember(writer, first.batches, "t2", session=2, day="2026-05-16")
        assert out.batches == first.batches
        assert out.summary.startswith("nothing changed:")


def test_views_escape_and_show_each_op():
    html = render_v2_ops(_ops(ENTITY, _set("<b>412GiB</b>")) + "\nnot json")
    assert html.count('class="sat-op"') == 3 and "&lt;b&gt;412GiB&lt;/b&gt;" in html and "<b>412GiB</b>" not in html
    assert "sierra-pve · host RAM reservation" in html
    first = remember(FakeWriter(_ops(ENTITY, _set("412GiB"))), (), "t1", session=1, day="2026-05-12")
    table = render_history(history(first.batches))
    assert table.count("<tr>") == 3 and "412GiB" in table
    assert "Nothing stored yet" in render_history([])
