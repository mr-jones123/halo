"""The SFT and GRPO prompt sets: the teacher's answer to every write and dream item of a generated dataset, kept when
the reader scores it high enough and replaced by the item's reference ops otherwise, as Halo SFT rows."""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from agent_memory.chat import ChatClient, add_endpoint_args, build_client, build_role_client, map_ordered
from agent_memory.corpus import build_world_items, load_transcripts, load_worlds, resolve_world_transcripts
from agent_memory.grading import score
from agent_memory.items import reference_ops
from agent_memory.model import Item, Question, Score, ServiceError, World
from agent_memory.prompts import writer_messages
from agent_memory.records import build_record, format_ops, save_jsonl
from agent_memory.roles import build_reader, resolve_writer_reply

KEEP_SCORE = 0.95
TEACHER_MAX_TOKENS = 4096


@dataclass(frozen=True)
class Answer:
    """The assistant turn an item's SFT row trains on, where it came from and the teacher's score; ``score`` is
    ``None`` when the teacher's answer was not scored."""

    text: str
    source: str
    score: float | None
    reason: str


def build_dataset_items(data_dir: Path) -> list[tuple[World, Item]]:
    """Every write and dream item of the dataset in ``data_dir``, each with its world."""
    by_world = load_transcripts(data_dir)
    return [
        (world, item)
        for world in load_worlds(data_dir)
        for item in build_world_items(world, resolve_world_transcripts(world, by_world))
    ]


def resolve_answer(
    teacher: ChatClient | None, ask: Callable[[Question, str], str], world: World, item: Item
) -> Answer:
    """The teacher's answer when it scores at least ``KEEP_SCORE``; the item's reference ops otherwise, or when
    there is no teacher, its service fails or the reader cannot score it."""
    reference = format_ops(reference_ops(item, world))
    if teacher is None:
        return Answer(reference, "reference", None, "no teacher")
    try:
        completion = resolve_writer_reply(teacher, item, max_tokens=TEACHER_MAX_TOKENS, temperature=0.0).text
    except ServiceError as err:
        return Answer(reference, "reference", None, f"teacher service: {err}")
    graded: Score = score(item, completion, ask)
    if graded.unscored:
        return Answer(reference, "reference", None, f"unscored: {graded.reason}")
    if graded.value >= KEEP_SCORE:
        return Answer(completion, "teacher", graded.value, "")
    return Answer(reference, "reference", graded.value, graded.reason or "teacher scored below the bar")


def build_sft_row(item: Item, answer: Answer) -> dict:
    """A Halo SFT row: the writer's system and user turns with ``answer`` as the assistant turn."""
    return {
        "prompt": [*writer_messages(item), {"role": "assistant", "content": answer.text}],
        "task": item.task.value,
        "world_id": item.world_id,
        "item_id": item.id,
        "source": answer.source,
        "score": answer.score,
    }


def build_grpo_row(item: Item) -> dict:
    """An offline GRPO prompt row: the writer's turns and the whole item the reward is computed from."""
    return {"item_id": item.id, "prompt": writer_messages(item), "item": build_record(item)}


def _no_reader(question: Question, context: str) -> str:
    raise ServiceError("no reader: rows from references are not scored")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent_memory.sft", description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="a folder agent_memory.generate wrote")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="SFT rows to write")
    mode.add_argument("--grpo-prompts", type=Path, help="GRPO prompt rows to write instead")
    parser.add_argument("--teacher", choices=["nebius", "none"], default="nebius", help="none keeps every reference")
    parser.add_argument("--concurrency", type=int, default=16)
    add_endpoint_args(parser, "reader", default_preset="openrouter", url_preset="vllm")
    args = parser.parse_args(argv)

    pairs = build_dataset_items(args.data)
    if args.grpo_prompts:
        save_jsonl(args.grpo_prompts, (build_grpo_row(item) for _, item in pairs))
        print(f"{len(pairs)} GRPO prompts written to {args.grpo_prompts}")
        return 0

    teacher = build_client("nebius") if args.teacher == "nebius" else None
    ask = build_reader(build_role_client(args, "reader")) if teacher is not None else _no_reader
    answers = map_ordered(lambda pair: resolve_answer(teacher, ask, *pair), pairs, concurrency=args.concurrency)
    counts: dict[str, int] = {}
    rows = []
    for (_, item), answer in zip(pairs, answers, strict=True):
        counts[answer.source] = counts.get(answer.source, 0) + 1
        rows.append(build_sft_row(item, answer))
    save_jsonl(args.out, rows)
    print(f"{len(rows)} SFT rows written to {args.out}: {json.dumps(counts, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
