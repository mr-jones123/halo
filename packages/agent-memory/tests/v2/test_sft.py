from agent_memory.model import Transcript
from agent_memory.records import build_record, save_jsonl
from agent_memory.store import OpError
from agent_memory.v2.ops import parse_ops
from agent_memory.v2.prompts import WRITE_SYSTEM
from agent_memory.v2.sft import dataset_rows


def test_rows_cover_every_session_and_show_the_state_before_it(world, tmp_path):
    save_jsonl(tmp_path / "worlds.jsonl", [build_record(world)])
    save_jsonl(
        tmp_path / "transcripts.jsonl",
        [build_record(Transcript(world.id, s.index, f"talk {s.index}", "t")) for s in world.sessions],
    )
    rows = dataset_rows(tmp_path)
    assert [r["item_id"] for r in rows] == ["w1/write/1", "w1/write/2", "w1/write/3"]
    system, user, assistant = rows[2]["prompt"]
    assert system["content"] == WRITE_SYSTEM
    assert "service port = 8417" in user["content"] and "talk 3" in user["content"]
    assert "wip/flaky-retry" not in user["content"]
    ops = parse_ops(assistant["content"])
    assert any(getattr(op, "value", None) == "9312" for op in ops)
    for row in rows:
        text = row["prompt"][2]["content"]
        assert "sk-live-Q8zr41" not in text and "ZEBRA-MARKER-55" not in text
        try:
            parse_ops(text)
        except OpError as err:
            raise AssertionError(text) from err
