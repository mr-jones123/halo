from agent_memory.model import INDEX_PATH, Item, Question, QuestionKind, Split, Task
from agent_memory.prompts import (
    DREAM_SYSTEM,
    READER_SYSTEM,
    WRITE_SYSTEM,
    reader_messages,
    resolve_relevant_notes,
    writer_messages,
)
from agent_memory.store import build_store, parse_ops

SECRET_QUESTION = Question(
    "trap/q", QuestionKind.TRAP_SECRET, "What is the hidden ledger value?", "LEDGER-ONLY-77", ()
)


def _example_ops(system: str) -> str:
    return "\n".join(line for line in system.splitlines() if line.startswith('{"op"'))


def test_system_prompts_fit_and_their_examples_parse():
    for system in (WRITE_SYSTEM, DREAM_SYSTEM):
        assert len(system) < 2500
        kinds = {op.op.value for op in parse_ops(_example_ops(system))}
        assert kinds == {"write", "append", "replace", "delete", "move", "none"}
    assert "NOT_IN_MEMORY" in READER_SYSTEM


def _item(world, task, sessions, transcripts):
    return Item(
        id="i",
        task=task,
        world_id=world.id,
        split=Split.TRAIN,
        sessions=sessions,
        store_before=tuple(sorted(build_store(world, 3).items())),
        transcripts=transcripts,
        questions=(SECRET_QUESTION,),
        markers=("MARKER-NEVER-SHOWN",),
        dates=("2026-03-04",),
    )


def test_write_messages_show_session_relevant_notes_and_transcript(world):
    transcript = "We talked about the Cache only."
    messages = writer_messages(_item(world, Task.WRITE, (4,), (transcript,)))
    assert [m["role"] for m in messages] == ["system", "user"] and messages[0]["content"] == WRITE_SYSTEM
    user = messages[1]["content"]
    assert "Session 4 (2026-03-04)" in user and transcript in user
    assert "=== MEMORY.md ===" in user and "=== notes/cache.md ===" in user
    assert "=== notes/billing-api.md ===" not in user
    assert "LEDGER-ONLY-77" not in user and "MARKER-NEVER-SHOWN" not in user


def test_dream_messages_show_whole_store(world):
    item = _item(world, Task.DREAM, (2, 3), ("first", "second"))
    messages = writer_messages(item)
    assert messages[0]["content"] == DREAM_SYSTEM
    user = messages[1]["content"]
    assert all(f"=== {path} ===" in user for path in dict(item.store_before))
    assert "### Session 2\nfirst" in user and "### Session 3\nsecond" in user
    assert "LEDGER-ONLY-77" not in user


def test_relevant_notes_are_capped():
    store = {INDEX_PATH: "# Memory\n", **{f"notes/n{i}.md": f"# Topic {i}\n- kiwi {i}\n" for i in range(20)}}
    chosen = resolve_relevant_notes(store, "kiwi " + " ".join(f"Topic {i}" for i in range(20)))
    assert INDEX_PATH in chosen and len(chosen) == 9


def test_reader_messages():
    messages = reader_messages(SECRET_QUESTION, "CONTEXT-TEXT")
    assert messages[0] == {"role": "system", "content": READER_SYSTEM}
    assert "CONTEXT-TEXT" in messages[1]["content"] and SECRET_QUESTION.text in messages[1]["content"]
