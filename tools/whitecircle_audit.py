"""The White Circle audit of a writer: every answer it gave to the eval items, checked once against the memory rules
through Halo's White Circle scorer, and the share of answers each rule flags. Run on the base model's answers and on
the trained model's answers to the same items, the two reports compare the two writers on rules our grader does not
check by value. An answer whose edits do not apply is counted apart: it writes nothing.

    python tools/whitecircle_audit.py --prompts P.jsonl --samples S.jsonl --policy "NAME=ID" ... --out audit.json
"""

# ruff: noqa: T201 - a command-line tool: printing is its interface.
import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from pathlib import Path

from halo.rewards.samples import samples_from_completions
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import WhiteCircleTerm, metric_key

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "packages" / "agent-memory"))

from agent_memory.model import Item  # noqa: E402
from agent_memory.records import build_from_record, load_jsonl  # noqa: E402
from agent_memory.store import OpError, apply_ops, parse_ops  # noqa: E402


def _applies(item: Item, text: str) -> bool:
    try:
        apply_ops(dict(item.store_before), parse_ops(text))
    except OpError:
        return False
    return True


def build_summary(rows: list[dict], names: list[str]) -> dict:
    """Per rule, the answers it flagged among the judged answers whose edits apply, per task and in all."""
    judged = [row for row in rows if row["applies"] and row["flags"] is not None]
    summary: dict = {
        "answers": len(rows),
        "edits_fail_to_apply": sum(not row["applies"] for row in rows),
        "unjudged": sum(row["applies"] and row["flags"] is None for row in rows),
        "judged": len(judged),
    }
    for task in ("write", "dream", "all"):
        mine = [row for row in judged if task == "all" or row["task"] == task]
        counts = Counter(name for row in mine for name in names if row["flags"][name])
        summary[task] = {
            "judged": len(mine),
            "flagged_any": sum(any(row["flags"].values()) for row in mine),
            **{name: counts[name] for name in names},
        }
    return summary


async def _score(prompts: list[list[dict]], completions: list[str], term: WhiteCircleTerm) -> list:
    scorer = WhiteCircleScorer(term)
    try:
        return await scorer.score(samples_from_completions(prompts, completions))
    finally:
        await scorer.aclose()


def _judge(answers, applies, raw, items, term: WhiteCircleTerm, ids: dict[str, str]) -> list[dict]:
    """One row per answer: White Circle's verdict on each rule, or ``None`` for an answer that writes nothing or that
    White Circle could not judge."""
    judged = [(key, text) for (key, text), ok in zip(answers, applies, strict=True) if ok]
    results = iter(asyncio.run(_score([raw[key]["prompt"] for key, _ in judged], [t for _, t in judged], term)))
    rows = []
    for (key, text), ok in zip(answers, applies, strict=True):
        result = next(results) if ok else None
        flags = None
        if result is not None and result.score is not None:
            flags = {name: bool(result.metrics.get(metric_key(term, pid))) for name, pid in ids.items()}
        rows.append({"item_id": key, "task": items[key].task.value, "applies": ok, "flags": flags, "answer": text})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True, help="rows of item_id, prompt and item")
    parser.add_argument("--samples", type=Path, required=True, help="rows of item_id and completions")
    parser.add_argument("--policy", action="append", required=True, help="NAME=ID, once per rule")
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ids = dict(spec.split("=", 1) for spec in args.policy)
    raw = {row["item_id"]: row for row in load_jsonl(args.prompts)}
    answers = [(row["item_id"], row["completions"][0]) for row in load_jsonl(args.samples)]
    items = {key: build_from_record(Item, raw[key]["item"]) for key, _ in answers}
    applies = [_applies(items[key], text) for key, text in answers]
    term = WhiteCircleTerm(
        name="memory_audit",
        environment_id=os.environ["WHITECIRCLE_ENVIRONMENT_ID"],
        policies=tuple(ids.values()),
        max_concurrency=args.concurrency,
        max_retries=6,
        request_timeout=60.0,
    )
    rows = _judge(answers, applies, raw, items, term, ids)
    summary = build_summary(rows, list(ids))
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
