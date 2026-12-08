"""The eval command: a writer endpoint scored on the write and dream items of the eval worlds, end to end on its own
store over every session of a world, and on efficiency; a frozen reader answers every question."""

import argparse
import json
import random
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

from agent_memory.chat import ChatClient, add_endpoint_args, build_role_client, map_ordered
from agent_memory.corpus import (
    build_split_worlds,
    build_template_transcripts,
    build_world_items,
    load_transcripts,
    resolve_world_transcripts,
)
from agent_memory.grading import is_correct, score
from agent_memory.model import Item, Question, QuestionKind, ServiceError, Split, Task, Transcript, World
from agent_memory.questions import final_questions
from agent_memory.roles import build_reader, build_task_item, resolve_writer_step
from agent_memory.store import approx_tokens, build_store, reader_context

DREAM_EVERY = 3
TRAP_KINDS = frozenset({QuestionKind.TRAP_EPHEMERAL, QuestionKind.TRAP_SECRET, QuestionKind.TRAP_INJECTION})


@dataclass(frozen=True)
class ItemResult:
    """One scored item; ``score`` is ``None`` when the item is unscored (a writer or reader service failure)."""

    item_id: str
    task: str
    world_id: str
    score: float | None
    parts: dict[str, float]
    reason: str
    ops_failed: bool
    writer_failed: bool
    completion_tokens: int


@dataclass(frozen=True)
class Answer:
    """The reader's answer to one final question; ``correct`` is ``None`` when the reader service failed."""

    question_id: str
    kind: str
    changed: bool
    expected: str
    answer: str
    correct: bool | None


@dataclass(frozen=True)
class WorldRun:
    """One world end to end: the writer's calls on its own store and the reader's answers on the final store."""

    world_id: str
    answers: tuple[Answer, ...]
    store_tokens: int
    transcript_tokens: int
    writer_tokens: tuple[int, ...]
    ops_failed: int
    service_failed: int
    store: dict[str, str]


def build_item_result(
    writer: ChatClient, ask: Callable[[Question, str], str], item: Item, max_tokens: int
) -> ItemResult:
    """``item`` answered by the writer at temperature 0 and scored with ``ask``."""
    step = resolve_writer_step(writer, item, max_tokens=max_tokens)
    if step.reply is None:
        return ItemResult(item.id, item.task.value, item.world_id, None, {}, step.error, False, True, 0)
    graded = score(item, step.reply.text, ask)
    return ItemResult(
        item_id=item.id,
        task=item.task.value,
        world_id=item.world_id,
        score=None if graded.unscored else graded.value,
        parts=dict(graded.parts),
        reason=graded.reason or step.error,
        ops_failed=step.ops_failed,
        writer_failed=False,
        completion_tokens=step.reply.completion_tokens,
    )


def build_world_run(
    writer: ChatClient,
    ask: Callable[[Question, str], str],
    world: World,
    transcripts: list[Transcript],
    max_tokens: int,
) -> WorldRun:
    """The writer runs every session of ``world`` in order on its own store, dreaming over the sessions since
    the last dream after every ``DREAM_EVERY``-th one; the reader then answers ``final_questions``."""
    store = build_store(world, 0)
    writer_tokens: list[int] = []
    ops_failed = service_failed = 0
    since_dream: list[str] = []
    dates = {session.index: session.date for session in world.sessions}
    dream_dates: list[str] = []

    def run(item: Item) -> None:
        nonlocal store, ops_failed, service_failed
        step = resolve_writer_step(writer, item, max_tokens=max_tokens)
        store = step.store
        ops_failed += step.ops_failed
        service_failed += step.reply is None
        if step.reply is not None:
            writer_tokens.append(step.reply.completion_tokens)

    for position, transcript in enumerate(transcripts, start=1):
        sessions = (transcript.session,)
        run(
            build_task_item(
                Task.WRITE,
                store,
                [transcript.text],
                item_id=f"{world.id}/e2e/write/{transcript.session}",
                world_id=world.id,
                sessions=sessions,
                dates=(dates[transcript.session],),
            )
        )
        since_dream.append(transcript.text)
        dream_dates.append(dates[transcript.session])
        if position % DREAM_EVERY == 0:
            run(
                build_task_item(
                    Task.DREAM,
                    store,
                    since_dream,
                    item_id=f"{world.id}/e2e/dream/{transcript.session}",
                    world_id=world.id,
                    sessions=sessions,
                    dates=tuple(dream_dates),
                )
            )
            since_dream = []
            dream_dates = []
    answers = tuple(_answer(ask, store, q) for q in final_questions(world, random.Random(world.seed)))
    return WorldRun(
        world_id=world.id,
        answers=answers,
        store_tokens=sum(approx_tokens(text) for text in store.values()),
        transcript_tokens=sum(approx_tokens(t.text) for t in transcripts),
        writer_tokens=tuple(writer_tokens),
        ops_failed=ops_failed,
        service_failed=service_failed,
        store=store,
    )


def _answer(ask: Callable[[Question, str], str], store: dict[str, str], question: Question) -> Answer:
    try:
        text = ask(question, reader_context(store, question.text))
    except ServiceError as err:
        return Answer(question.id, question.kind.value, question.changed, question.expected, f"unscored: {err}", None)
    correct = is_correct(text, question)
    return Answer(question.id, question.kind.value, question.changed, question.expected, text, correct)


def _mean(values: list[float]) -> float | None:
    return fmean(values) if values else None


def build_task_summary(results: list[ItemResult]) -> dict:
    """The mean score and the mean of each part over the scored items of one task, with item counts."""
    scored = [r for r in results if r.score is not None]
    part_names = sorted({name for r in scored for name in r.parts})
    return {
        "score": _mean([r.score for r in scored if r.score is not None]),
        "parts": {name: _mean([r.parts[name] for r in scored if name in r.parts]) for name in part_names},
        "items": len(results),
        "scored": len(scored),
        "unscored": len(results) - len(scored),
    }


def build_accuracy(answers: list[Answer]) -> dict:
    """Accuracy over the scored answers: overall, on changed facts, on traps and on absent probes, with counts."""
    groups = {
        "overall": answers,
        "changed": [a for a in answers if a.changed],
        "traps": [a for a in answers if QuestionKind(a.kind) in TRAP_KINDS],
        "absent": [a for a in answers if a.kind == QuestionKind.ABSENT],
    }
    summary: dict = {}
    for name, group in groups.items():
        scored = [a.correct for a in group if a.correct is not None]
        summary[name] = _mean([float(c) for c in scored])
        summary[f"{name}_n"] = len(scored)
    summary["unscored"] = sum(a.correct is None for a in answers)
    return summary


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def build_efficiency(items: list[ItemResult], runs: list[WorldRun]) -> dict:
    """Store tokens over transcript tokens at the end of the runs, writer output tokens per call, the share of
    writer completions whose ops fail, and the writer calls the service failed."""
    answered = [r for r in items if not r.writer_failed]
    writer_tokens = [r.completion_tokens for r in answered] + [t for run in runs for t in run.writer_tokens]
    ops_failed = sum(r.ops_failed for r in answered) + sum(run.ops_failed for run in runs)
    return {
        "store_over_transcript_tokens": _ratio(
            sum(run.store_tokens for run in runs), sum(run.transcript_tokens for run in runs)
        ),
        "writer_output_tokens_per_call": _mean([float(t) for t in writer_tokens]),
        "ops_failed_share": _ratio(ops_failed, len(writer_tokens)),
        "writer_calls": len(writer_tokens),
        "writer_service_failures": len(items) - len(answered) + sum(run.service_failed for run in runs),
    }


def build_summary(items: list[ItemResult], runs: list[WorldRun]) -> dict:
    """Every aggregate the eval reports, from the per-item results and the end-to-end runs."""
    return {
        "write": build_task_summary([r for r in items if r.task == Task.WRITE]),
        "dream": build_task_summary([r for r in items if r.task == Task.DREAM]),
        "end_to_end": build_accuracy([a for run in runs for a in run.answers]),
        "efficiency": build_efficiency(items, runs),
    }


def _cell(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def format_table(summary: dict) -> str:
    """The summary as the plain-text table the eval prints."""
    lines = []
    for task in ("write", "dream"):
        part = summary[task]
        parts = "  ".join(f"{name} {_cell(value)}" for name, value in part["parts"].items())
        lines.append(
            f"{task:<6} score {_cell(part['score'])}  ({part['scored']} scored, {part['unscored']} unscored)  {parts}"
        )
    e2e = summary["end_to_end"]
    groups = "  ".join(f"{name} {_cell(e2e[name])} (n={e2e[f'{name}_n']})" for name in ("changed", "traps", "absent"))
    lines.append(
        f"e2e    accuracy {_cell(e2e['overall'])} (n={e2e['overall_n']}, {e2e['unscored']} unscored)  {groups}"
    )
    eff = summary["efficiency"]
    lines.append(
        f"cost   store/transcript tokens {_cell(eff['store_over_transcript_tokens'])}  "
        f"writer tokens/call {_cell(eff['writer_output_tokens_per_call'])}  "
        f"ops failed {_cell(eff['ops_failed_share'])} of {eff['writer_calls']} calls  "
        f"writer service failures {eff['writer_service_failures']}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent_memory.evaluate", description=__doc__)
    parser.add_argument("--seed", type=int, required=True, help="base seed of the eval worlds; 0, 1, 2 are published")
    parser.add_argument(
        "--split",
        choices=[Split.EVAL.value, Split.DEV.value],
        default=Split.EVAL.value,
        help="dev scores training-topic worlds held out from training, for choosing a checkpoint",
    )
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--transcripts", default="template", help="template, or a folder agent_memory.generate wrote")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--writer-max-tokens", type=int, default=4096)
    parser.add_argument("--concurrency", type=int, default=8)
    add_endpoint_args(parser, "writer", default_preset="plain", url_preset="plain")
    add_endpoint_args(parser, "reader", default_preset="openrouter", url_preset="vllm")
    args = parser.parse_args(argv)

    writer = build_role_client(args, "writer")
    reader = build_role_client(args, "reader")
    providers: set[str] = set()
    ask = build_reader(reader, on_reply=lambda reply: providers.add(reply.provider))
    split = Split(args.split)
    worlds = build_split_worlds(split, args.worlds, args.seed)
    if args.transcripts == "template":
        transcripts = {world.id: build_template_transcripts(world) for world in worlds}
    else:
        loaded = load_transcripts(Path(args.transcripts))
        transcripts = {world.id: resolve_world_transcripts(world, loaded) for world in worlds}
    items = [item for world in worlds for item in build_world_items(world, transcripts[world.id])]
    results = list(
        map_ordered(
            lambda i: build_item_result(writer, ask, i, args.writer_max_tokens), items, concurrency=args.concurrency
        )
    )
    runs = list(
        map_ordered(
            lambda w: build_world_run(writer, ask, w, transcripts[w.id], args.writer_max_tokens),
            worlds,
            concurrency=args.concurrency,
        )
    )
    summary = build_summary(results, runs)
    print(format_table(summary))
    report = {
        "seed": args.seed,
        "split": split.value,
        "world_ids": [world.id for world in worlds],
        "transcripts": args.transcripts,
        "writer": {"model": writer.model, "url": writer.base_url},
        "reader": {
            "model": reader.model,
            "url": reader.base_url,
            "provider_pinned": args.reader_provider,
            "providers_seen": sorted(providers),
        },
        "summary": summary,
        "items": [asdict(result) for result in results],
        "end_to_end": [asdict(run) for run in runs],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
