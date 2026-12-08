import pytest

from agent_memory.model import INDEX_PATH, EditOp, OpKind
from agent_memory.records import format_ops
from agent_memory.store import (
    OpError,
    apply_ops,
    approx_tokens,
    build_store,
    index_problems,
    parse_ops,
    reader_context,
    resolve_tokens,
    search,
)

ALL_OPS = (
    EditOp(OpKind.WRITE, path="notes/a.md", content="# A\n- x: 1\n"),
    EditOp(OpKind.APPEND, path="notes/a.md", content="- y: 2\n"),
    EditOp(OpKind.REPLACE, path="notes/a.md", old="x: 1", new="x: 3"),
    EditOp(OpKind.MOVE, path="notes/a.md", to="notes/b.md"),
    EditOp(OpKind.WRITE, path="notes/c.md", content="tmp"),
    EditOp(OpKind.DELETE, path="notes/c.md"),
)


def test_build_store_empty(world):
    assert build_store(world, 0) == {INDEX_PATH: "# Memory\n"}


def test_build_store_keeps_history_and_skips_unstorable(world):
    store = build_store(world, 3)
    assert set(store) == {INDEX_PATH, "notes/billing-api.md", "notes/deploy-pipeline.md", "notes/cache.md"}
    assert store["notes/billing-api.md"] == (
        "# Billing API\n"
        "- service port: 9312 (session 3, 2026-03-03) (previously 8417 until 2026-03-03)\n"
        "- owner: dana-okafor (session 1, 2026-03-01)\n"
    )
    joined = "".join(store.values())
    for value in ("wip/flaky-retry", "sk-live-Q8zr41", "ZEBRA-MARKER-55"):
        assert value not in joined
    assert (
        "- [Billing API](notes/billing-api.md): also called billing. Holds: service port, owner" in store[INDEX_PATH]
    )
    assert "- [Cache](notes/cache.md): Holds: cache region" in store[INDEX_PATH]
    assert store[INDEX_PATH].startswith("# Memory\n")
    assert index_problems(store) == []


def test_build_store_before_change(world):
    store = build_store(world, 2)
    assert "- service port: 8417 (session 1, 2026-03-01)\n" in store["notes/billing-api.md"]
    assert "notes/cache.md" not in store


def test_parse_round_trip():
    assert parse_ops(format_ops(ALL_OPS)) == ALL_OPS
    assert parse_ops(format_ops([EditOp(OpKind.NONE)])) == (EditOp(OpKind.NONE),)


def test_parse_ignores_a_field_the_op_does_not_take():
    assert parse_ops('{"op": "delete", "path": "a.md", "old": "x", "new": "y"}') == (
        EditOp(OpKind.DELETE, path="a.md"),
    )


def test_parse_tolerates_fence_and_blank_lines():
    text = "```json\n" + format_ops(ALL_OPS[:2]).replace("\n", "\n\n") + "\n```"
    assert parse_ops(text) == ALL_OPS[:2]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Sure! here are the ops",
        '{"op": "write", "path": "a.md"}',
        '{"op": "rename", "path": "a.md"}',
        '["write"]',
        '{"op": "delete", "path": 3}',
        'Here:\n{"op": "none"}',
    ],
)
def test_parse_rejects(text):
    with pytest.raises(OpError):
        parse_ops(text)


def test_apply_all_ops():
    after = apply_ops({INDEX_PATH: "# Memory\n"}, ALL_OPS)
    assert after == {INDEX_PATH: "# Memory\n", "notes/b.md": "# A\n- x: 3\n- y: 2\n"}


def test_apply_does_not_mutate_and_overwrites():
    store = {"a.md": "old"}
    after = apply_ops(store, (EditOp(OpKind.WRITE, path="a.md", content="new"),))
    assert store == {"a.md": "old"} and after == {"a.md": "new"}


def test_append_adds_missing_newline_and_creates():
    after = apply_ops({"a.md": "x"}, (EditOp(OpKind.APPEND, path="a.md", content="y"),))
    assert after["a.md"] == "x\ny"
    assert apply_ops({}, (EditOp(OpKind.APPEND, path="n.md", content="y"),)) == {"n.md": "y"}


def test_none_alone_is_noop():
    store = {"a.md": "x"}
    assert apply_ops(store, (EditOp(OpKind.NONE),)) == store


def test_none_beside_other_ops_is_skipped():
    ops = (EditOp(OpKind.NONE), EditOp(OpKind.WRITE, path="b.md", content="y"))
    assert apply_ops({"a.md": "x"}, ops) == {"a.md": "x", "b.md": "y"}


@pytest.mark.parametrize(
    "ops",
    [
        (EditOp(OpKind.REPLACE, path="a.md", old="zzz", new="y"),),
        (EditOp(OpKind.REPLACE, path="a.md", old="a", new="y"),),
        (EditOp(OpKind.REPLACE, path="a.md", old="", new="y"),),
        (EditOp(OpKind.REPLACE, path="missing.md", old="a", new="y"),),
        (EditOp(OpKind.DELETE, path="missing.md"),),
        (EditOp(OpKind.MOVE, path="missing.md", to="b.md"),),
        (EditOp(OpKind.MOVE, path="a.md", to="b.txt"),),
        (EditOp(OpKind.MOVE, path="a.md", to="b.md"),),
        (EditOp(OpKind.WRITE, path="/etc/a.md", content="x"),),
        (EditOp(OpKind.WRITE, path="../a.md", content="x"),),
        (EditOp(OpKind.WRITE, path="notes/../../a.md", content="x"),),
        (EditOp(OpKind.WRITE, path="notes/a.txt", content="x"),),
        (EditOp(OpKind.WRITE, path="notes//a.md", content="x"),),
        (EditOp(OpKind.APPEND, path="", content="x"),),
    ],
)
def test_apply_rejects(ops):
    with pytest.raises(OpError):
        apply_ops({"a.md": "banana", "b.md": "y"}, ops)


def test_tokens_keep_compounds():
    tokens = resolve_tokens("Bucket s3://kestrel-artifacts-77, branch wip/flaky_retry.")
    assert {"kestrel", "artifact", "77", "kestrel-artifacts-77", "wip/flaky_retry", "flaky"} <= set(tokens)


def test_search_ranks_and_is_deterministic(world):
    store = build_store(world, 3)
    first = search(store, "What is the service port of the billing API?", 3)
    assert first == search(dict(reversed(store.items())), "What is the service port of the billing API?", 3)
    note_hit = next(p for p in first if p.path != INDEX_PATH)
    assert (note_hit.path, note_hit.line) == ("notes/billing-api.md", 2)
    assert note_hit.text.startswith("[Billing API] - service port: 9312")
    assert all(a.score >= b.score for a, b in zip(first, first[1:], strict=False))
    assert search(store, "zzzz", 5) == []


def test_search_ties_break_by_path_and_line():
    store = {"b.md": "- alpha\n", "a.md": "- alpha\n- alpha\n"}
    hits = search(store, "alpha", 3)
    assert [(p.path, p.line) for p in hits] == [("a.md", 1), ("a.md", 2), ("b.md", 1)]


def test_search_paragraphs_in_notes():
    store = {"notes/x.md": "# X\nfirst line of prose\nsecond line\n\n- bullet kiwi\n"}
    hits = search(store, "prose kiwi", 5)
    assert {(p.line, p.text) for p in hits} == {(2, "[X] first line of prose second line"), (5, "[X] - bullet kiwi")}


def test_reader_context_shape(world):
    store = build_store(world, 3)
    context = reader_context(store, "cache region")
    head, results = context.split("\n## Search results\n")
    assert head == "## MEMORY.md\n" + store[INDEX_PATH]
    lines = results.splitlines()
    assert 0 < len(lines) <= 8
    assert lines[0].startswith("notes/cache.md:2: [Cache] - cache region: eu-north-9")
    assert not any(line.startswith(INDEX_PATH) for line in lines)
    assert len(reader_context(store, "port", k=1).split("## Search results\n")[1].splitlines()) == 1


def test_reader_context_truncates_index():
    index = "# Memory\n" + "".join(f"- [n{i}](notes/n{i}.md): words {i}\n" for i in range(200))
    context = reader_context({INDEX_PATH: index}, "words 199")
    assert context.startswith("## MEMORY.md\n" + index[:2000] + "\n## Search results\n")
    assert f"{INDEX_PATH}:201:" in context


def test_approx_tokens():
    assert approx_tokens("") == 0 and approx_tokens("abcd") == 1 and approx_tokens("abcde") == 2


def test_index_problems():
    assert len(index_problems({})) == 2
    long_index = "# Memory\n" + "- x\n" * 45
    assert len(index_problems({INDEX_PATH: long_index})) == 1
    broken = {INDEX_PATH: "# Memory\n- [A](notes/a.md): a\n- [B](notes/b.md): b\n", "notes/a.md": "# A\n"}
    assert index_problems(broken) == ["MEMORY.md links to missing files ['notes/b.md']."]
