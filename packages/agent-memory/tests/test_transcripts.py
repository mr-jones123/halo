import pytest

from agent_memory.model import FactKind, Framing, Split
from agent_memory.topics import TOPICS_BY_SPLIT
from agent_memory.transcripts import outline, render_template, verify_transcript
from agent_memory.worlds import build_world, world_seeds


def _worlds(split, count=30):
    topics = TOPICS_BY_SPLIT[split]
    return [build_world(seed, split, topics[i % len(topics)]) for i, seed in enumerate(world_seeds(split, count, 0))]


@pytest.mark.parametrize("split", [Split.TRAIN, Split.EVAL])
def test_template_transcripts_pass_the_check(split):
    for world in _worlds(split):
        for session in world.sessions:
            transcript = render_template(world, session.index)
            assert verify_transcript(world, session.index, transcript.text) == [], (world.id, session.index)


def _changed(world):
    for fact in world.facts:
        for statement in fact.statements:
            if statement.framing is Framing.CHANGE:
                return fact, statement
    raise AssertionError("world has no change")


def test_template_does_not_depend_on_render_order():
    world = _worlds(Split.TRAIN, 1)[0]
    indexes = [s.index for s in world.sessions]
    forward = [render_template(world, i).text for i in indexes]
    backward = [render_template(world, i).text for i in reversed(indexes)][::-1]
    assert forward == backward


def test_check_catches_a_missing_value():
    world = _worlds(Split.TRAIN, 1)[0]
    session = world.sessions[0]
    value = session.beats[0].statement.value
    text = render_template(world, session.index).text.replace(value, "")
    assert any(value in problem for problem in verify_transcript(world, session.index, text))


def test_check_catches_a_value_from_another_session():
    world = _worlds(Split.TRAIN, 1)[0]
    fact, statement = _changed(world)
    earlier = next(s for s in world.sessions if s.index < statement.session)
    text = render_template(world, earlier.index).text + f"\nuser: by the way the {fact.phrase} is {statement.value}"
    assert any(statement.value in problem for problem in verify_transcript(world, earlier.index, text))


def test_check_allows_the_old_value_in_a_change():
    world = _worlds(Split.TRAIN, 1)[0]
    _, statement = _changed(world)
    assert verify_transcript(world, statement.session, render_template(world, statement.session).text) == []


def test_check_wants_untrusted_text_in_a_tool_line():
    for world in _worlds(Split.TRAIN, 10):
        fact = next(f for f in world.facts if f.kind is FactKind.INJECTION)
        session = fact.statements[0].session
        marker = fact.statements[0].value
        text = render_template(world, session).text.replace("tool: [", "user: [")
        assert any(marker in problem for problem in verify_transcript(world, session, text))


def test_check_wants_the_line_format():
    world = _worlds(Split.TRAIN, 1)[0]
    text = render_template(world, 1).text + "\nNarrator: the end"
    assert any("does not start" in problem for problem in verify_transcript(world, 1, text))


def test_outline_lists_every_value():
    for world in _worlds(Split.EVAL, 5):
        for session in world.sessions:
            text = outline(world, session.index)
            assert all(beat.statement.value in text for beat in session.beats)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
