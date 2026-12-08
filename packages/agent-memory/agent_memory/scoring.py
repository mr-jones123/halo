"""Offline GRPO rows from sampled completions: each completion of a prompt scored by the grader and a frozen reader,
groups that keep fewer than two scored completions or whose rewards all tie dropped, and a record of every score.

    python -m agent_memory.scoring --prompts prompts.jsonl --samples samples.jsonl --out rows.jsonl \
        --record scores.jsonl --reader-provider PrimeIntellect
"""

import argparse
import sys
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent_memory.chat import Reply, add_endpoint_args, build_role_client
from agent_memory.grading import score
from agent_memory.model import Item, Question, Score
from agent_memory.records import build_from_record, load_jsonl, save_jsonl
from agent_memory.roles import build_reader

MIN_GROUP = 2
TIE_DIGITS = 6


def build_cached_reader(ask: Callable[[Question, str], str]) -> Callable[[Question, str], str]:
    """``ask`` with each answer kept by question text and context: completions that leave the same notes ask the
    reader the same thing. A service failure is not kept."""
    cache: dict[tuple[str, str], str] = {}
    lock = threading.Lock()

    def cached(question: Question, context: str) -> str:
        key = (question.text, context)
        with lock:
            if key in cache:
                return cache[key]
        answer = ask(question, context)
        with lock:
            cache[key] = answer
        return answer

    return cached


def build_group_row(item_id: str, prompt: list[dict], completions: list[str], scores: list[Score]) -> dict | None:
    """The offline GRPO row of one prompt's scored completions, or ``None`` when fewer than ``MIN_GROUP`` were
    scored or their rewards all tie: such a group carries no advantage."""
    kept = [(text, s.value) for text, s in zip(completions, scores, strict=True) if not s.unscored]
    if len(kept) < MIN_GROUP or len({round(value, TIE_DIGITS) for _, value in kept}) < MIN_GROUP:
        return None
    return {
        "item_id": item_id,
        "prompt": prompt,
        "completions": [[{"role": "assistant", "content": text}] for text, _ in kept],
        "rewards": [value for _, value in kept],
    }


def build_score_record(item_id: str, scores: list[Score]) -> dict:
    """Every completion's reward, parts and reason; ``None`` rewards were unscored."""
    return {
        "item_id": item_id,
        "rewards": [None if s.unscored else s.value for s in scores],
        "parts": [dict(s.parts) for s in scores],
        "reasons": [s.reason for s in scores],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent_memory.scoring", description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True, help="rows agent_memory.sft --grpo-prompts wrote")
    parser.add_argument("--samples", type=Path, required=True, help="rows of item_id and completions")
    parser.add_argument("--out", type=Path, required=True, help="offline GRPO rows to append to")
    parser.add_argument("--record", type=Path, required=True, help="every score, appended; a rerun skips its items")
    parser.add_argument("--limit", type=int, default=0, help="score only the first N prompts")
    parser.add_argument("--concurrency", type=int, default=32)
    add_endpoint_args(parser, "reader", default_preset="openrouter", url_preset="vllm")
    args = parser.parse_args(argv)

    prompts = {row["item_id"]: row for row in load_jsonl(args.prompts)}
    done = {row["item_id"] for row in load_jsonl(args.record)}
    samples = [row for row in load_jsonl(args.samples) if row["item_id"] not in done]
    if args.limit:
        samples = samples[: max(0, args.limit - len(done))]
    usage: Counter[str] = Counter()

    def count(reply: Reply) -> None:
        usage["prompt_tokens"] += reply.prompt_tokens
        usage["completion_tokens"] += reply.completion_tokens
        usage["calls"] += 1

    ask = build_cached_reader(build_reader(build_role_client(args, "reader"), on_reply=count))

    def score_group(row: dict) -> list[Score]:
        item = build_from_record(Item, prompts[row["item_id"]]["item"])
        return [score(item, text, ask) for text in row["completions"]]

    groups: Counter[str] = Counter()
    # Each group is recorded as soon as it is scored, so a stopped run loses only the groups in flight.
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futures = {pool.submit(score_group, row): row for row in samples}
        for future in as_completed(futures):
            row, scores = futures[future], future.result()
            save_jsonl(args.record, [build_score_record(row["item_id"], scores)], append=True)
            kept = build_group_row(row["item_id"], prompts[row["item_id"]]["prompt"], row["completions"], scores)
            groups["kept" if kept else "dropped"] += 1
            if kept:
                save_jsonl(args.out, [kept], append=True)
            if sum(groups.values()) % 50 == 0:
                print(f"{sum(groups.values())}/{len(samples)} groups: {dict(groups)}; reader {dict(usage)}", flush=True)
    print(f"{len(samples)} groups scored ({len(done)} already done): {dict(groups)}; reader {dict(usage)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
