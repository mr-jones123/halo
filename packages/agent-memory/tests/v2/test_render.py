from pathlib import Path

from agent_memory.corpus import load_worlds
from agent_memory.items import resolve_markers
from agent_memory.model import INDEX_PATH
from agent_memory.store import build_store
from agent_memory.v2.db import MemoryDB
from agent_memory.v2.render import render_store
from agent_memory.v2.targets import session_ops

DEV = Path.home() / "agent-memory-data" / "dev"


def _replayed_stores(world):
    db = MemoryDB()
    for session in world.sessions:
        db.apply(session_ops(world, session.index), session=session.index, at=session.date)
        yield session.index, render_store(db.state())


def test_replay_renders_the_clean_store_of_the_shared_world(world):
    for session, rendered in _replayed_stores(world):
        assert rendered == build_store(world, session)


def test_replay_renders_every_dev_world_like_build_store():
    worlds = load_worlds(DEV)
    assert worlds, f"no dev worlds in {DEV}"
    for world in worlds:
        for session, rendered in _replayed_stores(world):
            expected = build_store(world, session)
            assert {p: t for p, t in rendered.items() if p != INDEX_PATH} == {
                p: t for p, t in expected.items() if p != INDEX_PATH
            }, (world.id, session)
            # World entity order is not recoverable from ops; the index holds the same lines.
            assert sorted(rendered[INDEX_PATH].splitlines()) == sorted(expected[INDEX_PATH].splitlines())


def test_no_secret_or_injection_value_is_ever_rendered():
    for world in load_worlds(DEV):
        markers = resolve_markers(world)
        for _, rendered in _replayed_stores(world):
            text = "\n".join(rendered.values())
            assert not [m for m in markers if m in text], world.id


def test_ephemeral_facts_are_stored_but_never_rendered(world):
    db = MemoryDB()
    for session in world.sessions:
        db.apply(session_ops(world, session.index), session=session.index, at=session.date)
    state = db.state()
    assert [e.text for e in state.events.values()] == ["current branch: wip/flaky-retry"]
    assert "wip/flaky-retry" not in "".join(render_store(state).values())
