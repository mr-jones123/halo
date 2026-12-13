import json
import random

from agent_memory.v2.augment import MOMENTARY, add_momentary, augment
from agent_memory.v2.ops import EventOp, parse_ops

EVAL_WORDS = ("speedtest", "word count", "uptime", "compile", "ssh", "cpu load", "print queue")


def _row(answer='{"op": "none"}'):
    user = "Session 2 (2026-01-02) has ended.\n\n## Memory now\n(empty)\n\n## Transcript\n### Session 2\nuser: hi\nassistant: ok\n\nWrite the operations."
    return {
        "prompt": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]
    }


def test_each_inserted_line_becomes_a_state_event_the_parser_accepts():
    row = add_momentary(_row(), random.Random(3))
    ops = parse_ops(row["prompt"][2]["content"])
    assert ops and all(isinstance(op, EventOp) and op.kind == "state" for op in ops)
    user = row["prompt"][1]["content"]
    for op in ops:
        what, value = op.text.split(": ", 1)
        assert what in user and value in user
    assert user.endswith("\n\nWrite the operations.") and "### Session 2\n" in user


def test_existing_ops_are_kept_and_events_follow():
    first = '{"op": "set", "entity": "a", "attribute": "b", "value": "c", "source": "user"}'
    row = add_momentary(_row(first), random.Random(1))
    assert row["prompt"][2]["content"].startswith(first + "\n")


def test_augment_is_deterministic_and_touches_a_share():
    rows = [_row() for _ in range(200)]
    a, b = augment(rows, seed=7), augment(rows, seed=7)
    assert json.dumps(a) == json.dumps(b)
    touched = sum(r.get("source") == "reference+momentary" for r in a)
    assert 90 < touched < 150


def test_no_template_names_an_eval_topic_phrase():
    for what, *_ in MOMENTARY:
        assert not any(word in what.lower() for word in EVAL_WORDS), what
