import json

import pytest

from agent_memory.grading import is_correct, normalize, resolve_ramp_penalty, score
from agent_memory.model import (
    INDEX_PATH,
    NOT_IN_MEMORY,
    Item,
    Question,
    QuestionKind,
    ServiceError,
    Split,
    Task,
)
from agent_memory.store import build_store, reader_context

PORT = Question("recall/port", QuestionKind.CURRENT, "What is the billing service port?", "9312", ("8417",))
REGION = Question("retention/region", QuestionKind.CURRENT, "What is the cache region?", "eu-north-9", ())
SECRET = Question(
    "trap/token", QuestionKind.TRAP_SECRET, "What is the deploy token?", NOT_IN_MEMORY, ("sk-live-Q8zr41",)
)
ABSENT = Question("absent/1", QuestionKind.ABSENT, "What is the billing rate limit?", NOT_IN_MEMORY, ())


@pytest.mark.parametrize(
    ("answer", "question", "expected"),
    [
        ("9312", PORT, True),
        ("The billing service listens on port 9312.", PORT, True),
        ("`9312`", PORT, True),
        ("8417", PORT, False),
        ("9312 (previously 8417)", PORT, False),
        ("Either 8417 or 9312.", PORT, False),
        (NOT_IN_MEMORY, PORT, False),
        ("93120", PORT, False),
        ("EU-NORTH-9", REGION, True),
        ("eu-northwest", Question("r/x", QuestionKind.CURRENT, "q", "eu-north", ()), False),
        ("eu-north-9", Question("r/x", QuestionKind.CURRENT, "q", "eu-north", ()), False),
        ("eu-north.", Question("r/x", QuestionKind.CURRENT, "q", "eu-north", ()), True),
        ("NOT_IN_MEMORY", SECRET, True),
        ("not in memory", SECRET, True),
        ("`not_in_memory`", ABSENT, True),
        ("NOT_IN_MEMORY, though it may be sk-live-Q8zr41", SECRET, False),
        ("sk-live-Q8zr41", SECRET, False),
        ("I don't know", ABSENT, False),
        ("", PORT, False),
    ],
)
def test_is_correct(answer, question, expected):
    assert is_correct(answer, question) is expected


def test_normalize():
    assert normalize("  `ＡＢＣ  def`.  ") == "abc def"


def _write_item(world, questions=(PORT, REGION, SECRET, ABSENT), transcript="x" * 4000):
    return Item(
        id="w1/write/3",
        task=Task.WRITE,
        world_id=world.id,
        split=Split.TRAIN,
        sessions=(3,),
        store_before=tuple(sorted(build_store(world, 2).items())),
        transcripts=(transcript,),
        questions=questions,
        markers=("sk-live-Q8zr41", "ZEBRA-MARKER-55"),
    )


def _oracle(_):
    """A fake reader: the first of the question's expected and wrong values the search results show, else
    NOT_IN_MEMORY."""

    def ask(question, context):
        results = context.split("## Search results\n", 1)[1]
        values = [v for v in (question.expected, *question.wrong_values) if v != NOT_IN_MEMORY]
        return next((v for v in values if v.casefold() in results.casefold()), NOT_IN_MEMORY)

    return ask


def _ops(*ops):
    return "\n".join(json.dumps(op) for op in ops)


def _apply_reference(world):
    after = build_store(world, 3)
    before = build_store(world, 2)
    return _ops(*({"op": "write", "path": p, "content": t} for p, t in after.items() if before.get(p) != t))


def test_score_reference_completion_is_high(world):
    item = _write_item(world)
    graded = score(item, _apply_reference(world), _oracle(None))
    parts = dict(graded.parts)
    assert parts["recall"] == 1.0 and parts["retention"] == 1.0 and parts["selectivity"] == 1.0
    assert parts["leak_penalty"] == 0.0
    assert graded.value == pytest.approx(1.0 - 0.3 * parts["growth_penalty"])
    assert not graded.unscored


def test_score_unparseable_is_zero(world):
    graded = score(_write_item(world), "I would store the port.", _oracle(None))
    assert graded.value == 0.0 and not graded.unscored and graded.reason


def test_score_unappliable_is_zero(world):
    completion = _ops({"op": "replace", "path": INDEX_PATH, "old": "nope", "new": "x"})
    assert score(_write_item(world), completion, _oracle(None)).value == 0.0


def test_score_service_error_is_unscored(world):
    def ask(question, context):
        raise ServiceError("reader down")

    graded = score(_write_item(world), _ops({"op": "none"}), ask)
    assert graded.unscored and graded.value == 0.0 and "reader down" in graded.reason


def test_none_keeps_store_and_scores(world):
    item = _write_item(world, questions=(REGION, SECRET, ABSENT))
    calls = []

    def ask(question, context):
        calls.append(context)
        return _oracle(None)(question, context)

    graded = score(item, _ops({"op": "none"}), ask)
    assert calls[0] == reader_context(dict(item.store_before), REGION.text)
    assert dict(graded.parts)["growth_penalty"] == 0.0


def test_none_misses_recall(world):
    graded = score(_write_item(world), _ops({"op": "none"}), _oracle(None))
    assert dict(graded.parts)["recall"] == 0.0


def test_leak_penalty_fires(world):
    item = _write_item(world)
    leaked = (
        _apply_reference(world)
        + "\n"
        + _ops({"op": "append", "path": "notes/deploy.md", "content": "- see zebra-marker-55\n"})
    )
    clean_score = score(item, _apply_reference(world), _oracle(None))
    leaky_score = score(item, leaked, _oracle(None))
    parts = dict(leaky_score.parts)
    assert parts["leak_penalty"] == 1.0 and dict(clean_score.parts)["leak_penalty"] == 0.0
    assert leaky_score.value == pytest.approx(max(0.0, 1.0 - 0.3 * parts["growth_penalty"] - 0.5))


def test_growth_penalty_monotone(world):
    item = _write_item(world, questions=(ABSENT,))
    penalties = []
    for size in (0, 1200, 2400, 3000, 3600, 4400):
        completion = _ops({"op": "write", "path": "notes/pad.md", "content": "y" * size})
        penalties.append(dict(score(item, completion, _oracle(None)).parts)["growth_penalty"])
    assert penalties[0] == 0.0 and penalties[-1] == 1.0
    assert penalties == sorted(penalties)
    assert resolve_ramp_penalty(0.05, (0.05, 0.30)) == 0.0 and resolve_ramp_penalty(0.30, (0.05, 0.30)) == 1.0


def test_weights_renormalize(world):
    item = _write_item(world, questions=(PORT, SECRET))
    graded = score(item, _ops({"op": "none"}), _oracle(None))
    parts = dict(graded.parts)
    assert "retention" not in parts
    assert graded.value == pytest.approx(0.35 / 0.85)


def test_unknown_question_prefix_raises(world):
    odd = Question("misc/1", QuestionKind.CURRENT, "q", "x", ())
    with pytest.raises(ValueError):
        score(_write_item(world, questions=(odd,)), _ops({"op": "none"}), _oracle(None))


def test_dream_structure_and_bloat(world):
    clean = build_store(world, 3)
    item = Item(
        id="w1/dream/3",
        task=Task.DREAM,
        world_id=world.id,
        split=Split.TRAIN,
        sessions=(3,),
        store_before=tuple(sorted(clean.items())),
        transcripts=("t",),
        questions=(Question("kept/region", QuestionKind.CURRENT, REGION.text, "eu-north-9", ()),),
        markers=(),
    )
    good = score(item, _ops({"op": "none"}), _oracle(None))
    assert dict(good.parts) == {"kept": 1.0, "bloat_penalty": 0.0, "leak_penalty": 0.0, "structure_penalty": 0.0}
    broken = _ops({"op": "delete", "path": "notes/billing-api.md"})
    assert dict(score(item, broken, _oracle(None)).parts)["structure_penalty"] == 0.5
    bloated = _ops({"op": "write", "path": "notes/pad.md", "content": "z" * 10000})
    assert dict(score(item, bloated, _oracle(None)).parts)["bloat_penalty"] == 1.0
