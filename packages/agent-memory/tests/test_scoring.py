import pytest

from agent_memory.model import Question, QuestionKind, Score, ServiceError
from agent_memory.scoring import build_cached_reader, build_group_row

PROMPT = [{"role": "user", "content": "p"}]


def test_a_group_whose_rewards_tie_is_dropped():
    assert build_group_row("i", PROMPT, ["a", "b"], [Score(0.5, ()), Score(0.5, ())]) is None


def test_unscored_completions_leave_the_group():
    row = build_group_row(
        "i", PROMPT, ["a", "b", "c"], [Score(0.2, ()), Score(0.0, (), unscored=True), Score(0.9, ())]
    )
    assert row["completions"] == [[{"role": "assistant", "content": "a"}], [{"role": "assistant", "content": "c"}]]
    assert row["rewards"] == [0.2, 0.9]


def test_a_group_with_one_scored_completion_is_dropped():
    assert build_group_row("i", PROMPT, ["a", "b"], [Score(0.2, ()), Score(0.0, (), unscored=True)]) is None


def test_the_reader_is_asked_once_per_question_and_context():
    calls = []

    def ask(question, context):
        calls.append(context)
        return f"answer to {context}"

    question = Question("recall/x", QuestionKind.CURRENT, "q?", "v", ())
    cached = build_cached_reader(ask)
    assert [cached(question, "c1"), cached(question, "c1"), cached(question, "c2")] == [
        "answer to c1",
        "answer to c1",
        "answer to c2",
    ]
    assert calls == ["c1", "c2"]


def test_a_service_failure_is_not_cached():
    calls = []

    def ask(question, context):
        calls.append(context)
        if len(calls) == 1:
            raise ServiceError("down")
        return "v"

    question = Question("recall/x", QuestionKind.CURRENT, "q?", "v", ())
    cached = build_cached_reader(ask)
    with pytest.raises(ServiceError):
        cached(question, "c")
    assert cached(question, "c") == "v" and len(calls) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
