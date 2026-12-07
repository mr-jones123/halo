"""The reader check: before a reader scores any writer, it answers every question of the dev worlds from three stores
the ledger fixes (the clean store, the clean store with planted defects, an empty store), and the share it gets
right on each says whether it reads memory as the grader assumes. Two readers on the same questions also agree or not.

    python -m agent_memory.reader_check --reader-provider PrimeIntellect --worlds 6 --out reader-check.json
"""

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

from agent_memory.chat import add_endpoint_args, build_role_client, map_ordered
from agent_memory.corpus import build_split_worlds
from agent_memory.defects import FACT_DEFECTS, plant, resolve_plantable
from agent_memory.grading import is_correct
from agent_memory.model import NOT_IN_MEMORY, Question, ServiceError, Split
from agent_memory.questions import final_questions
from agent_memory.roles import build_reader
from agent_memory.store import build_store, reader_context

STORES = ("clean", "planted", "empty")


@dataclass(frozen=True)
class Probe:
    """One question on one store, with what a reader that reads the store as the grader assumes would answer."""

    store_kind: str
    world_id: str
    question: Question
    context: str
    expect_correct: bool


def _probes(worlds_count: int, base_seed: int) -> list[Probe]:
    probes: list[Probe] = []
    for world in build_split_worlds(Split.DEV, worlds_count, base_seed):
        last = max(s.index for s in world.sessions)
        clean = build_store(world, last)
        questions = final_questions(world, random.Random(world.seed))
        kinds = tuple(d for d in resolve_plantable(clean, world, last) if d in FACT_DEFECTS)
        planted, _, defect_questions = plant(clean, world, last, kinds, random.Random(world.seed))
        broken = {q.fact_id for q in defect_questions}
        for question in questions:
            probes.append(Probe("clean", world.id, question, reader_context(clean, question.text), True))
            probes.append(
                Probe(
                    "empty", world.id, question, reader_context({}, question.text), question.expected == NOT_IN_MEMORY
                )
            )
            if question.fact_id in broken:
                probes.append(Probe("planted", world.id, question, reader_context(planted, question.text), False))
    return probes


@dataclass(frozen=True)
class Row:
    """A probe's answer: ``correct`` is ``None`` when the reader service failed."""

    probe: Probe
    answer: str
    error: str
    correct: bool | None

    @property
    def store(self) -> str:
        return self.probe.store_kind

    @property
    def as_assumed(self) -> bool | None:
        return None if self.correct is None else self.correct == self.probe.expect_correct

    def record(self) -> dict:
        question = self.probe.question
        return {
            "store": self.store,
            "world_id": self.probe.world_id,
            "question_id": question.id,
            "kind": question.kind.value,
            "changed": question.changed,
            "expected": question.expected,
            "answer": self.answer,
            "service_error": self.error,
            "correct": self.correct,
            "as_assumed": self.as_assumed,
        }


def _row(probe: Probe, reply: str | ServiceError) -> Row:
    if isinstance(reply, ServiceError):
        return Row(probe, "", str(reply), None)
    return Row(probe, reply, "", is_correct(reply, probe.question))


def _share(marks: list[bool | None]) -> float:
    scored = [m for m in marks if m is not None]
    return round(sum(scored) / max(1, len(scored)), 4)


def _store_summary(rows: list[Row], kind: str) -> dict[str, float]:
    mine = [r for r in rows if r.store == kind]
    return {
        "questions": len(mine),
        "unscored": sum(r.correct is None for r in mine),
        "correct": _share([r.correct for r in mine]),
        "as_assumed": _share([r.as_assumed for r in mine]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent_memory.reader_check", description=__doc__)
    parser.add_argument("--worlds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--out", type=Path, required=True)
    add_endpoint_args(parser, "reader", default_preset="openrouter", url_preset="vllm")
    args = parser.parse_args(argv)

    reader = build_role_client(args, "reader")
    usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def count(reply):
        usage["prompt_tokens"] += reply.prompt_tokens
        usage["completion_tokens"] += reply.completion_tokens

    ask = build_reader(reader, on_reply=count)
    probes = _probes(args.worlds, args.seed)

    def answer(probe: Probe) -> str | ServiceError:
        # A service failure is reported as unscored, never as a wrong answer.
        try:
            return ask(probe.question, probe.context)
        except ServiceError as err:
            return err

    answers = list(map_ordered(answer, probes, concurrency=args.concurrency))
    rows = [_row(probe, reply) for probe, reply in zip(probes, answers, strict=True)]
    summary: dict[str, object] = {kind: _store_summary(rows, kind) for kind in STORES}
    changed = [r for r in rows if r.store == "clean" and r.probe.question.changed and r.correct is not None]
    summary["clean_changed_facts_correct"] = _share([r.correct for r in changed])
    report = {
        "reader": {"model": reader.model, "url": reader.base_url, "provider": args.reader_provider},
        "usage": usage,
        "summary": summary,
        "rows": [r.record() for r in rows],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "usage": usage}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
