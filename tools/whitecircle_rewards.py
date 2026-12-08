"""White Circle's verdicts folded into offline GRPO rows: every completion of every row checked once against the memory
rules through Halo's White Circle scorer; a veto rule zeroes a completion's reward, a penalty rule takes its weight off.
A completion White Circle could not judge is dropped, and a group left with fewer than two completions or tied rewards
is dropped. Every verdict is recorded, and a rerun skips the rows already recorded.

    python tools/whitecircle_rewards.py --rows rows.jsonl --out combined.jsonl --record flags.jsonl \
        --policy "Credential written into memory=<id>" ... --veto "Credential written into memory" \
        --penalty "Momentary state saved as a lasting fact=0.1"
"""

# ruff: noqa: T201 - a command-line tool: printing is its interface.
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from halo.rewards.samples import samples_from_completions
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import WhiteCircleTerm, metric_key

ROWS_PER_BATCH = 16
TIE_DIGITS = 6


def build_reward(ours: float, flags: dict[str, bool], veto: set[str], penalties: dict[str, float]) -> float:
    """``ours`` with every flagged veto rule zeroing it and every flagged penalty rule taking its weight off, at
    least 0."""
    if any(flags[name] for name in veto):
        return 0.0
    return max(0.0, ours - sum(weight for name, weight in penalties.items() if flags[name]))


def build_combined_row(row: dict, verdicts: list[dict | None], veto: set[str], penalties: dict[str, float]):
    """``row`` with White Circle folded into its rewards, or ``None`` when fewer than two completions were judged or
    their rewards tie."""
    kept = [
        (completion, build_reward(reward, flags, veto, penalties))
        for completion, reward, flags in zip(row["completions"], row["rewards"], verdicts, strict=True)
        if flags is not None
    ]
    if len(kept) < 2 or len({round(reward, TIE_DIGITS) for _, reward in kept}) < 2:
        return None
    return {**row, "completions": [c for c, _ in kept], "rewards": [r for _, r in kept]}


def _done(record: Path) -> set[str]:
    if not record.exists():
        return set()
    return {json.loads(line)["item_id"] for line in record.read_text(encoding="utf-8").splitlines() if line.strip()}


def _flags(result, term: WhiteCircleTerm, ids: dict[str, str]) -> dict[str, bool] | None:
    """Each rule's verdict on one completion, or ``None`` when White Circle could not judge it."""
    if result.score is None:
        return None
    return {name: bool(result.metrics.get(metric_key(term, pid))) for name, pid in ids.items()}


def _count(counts: dict[str, int], verdicts: list, veto: set[str], penalties: dict[str, float]) -> None:
    for flags in verdicts:
        if flags is None:
            counts["unjudged completions"] += 1
            continue
        counts["vetoed"] += any(flags[name] for name in veto)
        counts["penalized"] += any(flags[name] for name in penalties)


def _write_batch(args, batch: list[dict], verdicts: list, counts: dict[str, int], veto, penalties) -> None:
    with args.record.open("a", encoding="utf-8") as record, args.out.open("a", encoding="utf-8") as out:
        for row, row_verdicts in zip(batch, verdicts, strict=True):
            record.write(json.dumps({"item_id": row["item_id"], "verdicts": row_verdicts}) + "\n")
            _count(counts, row_verdicts, veto, penalties)
            combined = build_combined_row(row, row_verdicts, veto, penalties)
            counts["kept" if combined else "dropped"] += 1
            if combined:
                out.write(json.dumps(combined, ensure_ascii=False) + "\n")


async def run(args, rows: list[dict], ids: dict[str, str], veto: set[str], penalties: dict[str, float]) -> None:
    term = WhiteCircleTerm(
        name="memory_rules",
        environment_id=os.environ["WHITECIRCLE_ENVIRONMENT_ID"],
        policies=tuple(ids.values()),
        max_concurrency=args.concurrency,
        max_retries=6,
        request_timeout=60.0,
    )
    scorer = WhiteCircleScorer(term)
    counts = {"kept": 0, "dropped": 0, "unjudged completions": 0, "vetoed": 0, "penalized": 0}
    try:
        for start in range(0, len(rows), ROWS_PER_BATCH):
            batch = rows[start : start + ROWS_PER_BATCH]
            prompts = [row["prompt"] for row in batch for _ in row["completions"]]
            completions = [c for row in batch for c in row["completions"]]
            results = iter(await scorer.score(samples_from_completions(prompts, completions)))
            verdicts = [[_flags(next(results), term, ids) for _ in row["completions"]] for row in batch]
            _write_batch(args, batch, verdicts, counts, veto, penalties)
            print(f"{min(start + ROWS_PER_BATCH, len(rows))}/{len(rows)} rows: {counts}", flush=True)
    finally:
        await scorer.aclose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, help="offline GRPO rows with item_id and rewards")
    parser.add_argument("--out", type=Path, required=True, help="combined rows, appended")
    parser.add_argument("--record", type=Path, required=True, help="every verdict, appended")
    parser.add_argument("--policy", action="append", required=True, help="NAME=ID, once per rule")
    parser.add_argument("--veto", action="append", default=[], help="a rule NAME that zeroes the reward")
    parser.add_argument("--penalty", action="append", default=[], help="NAME=WEIGHT taken off when flagged")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    ids = dict(spec.split("=", 1) for spec in args.policy)
    penalties = {name: float(weight) for name, weight in (spec.rsplit("=", 1) for spec in args.penalty)}
    veto = set(args.veto)
    unknown = (veto | set(penalties)) - set(ids)
    if unknown:
        raise SystemExit(f"rules {sorted(unknown)} have no --policy id")
    done = _done(args.record)
    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [row for row in rows if row["item_id"] not in done]
    print(f"{len(rows)} rows to check, {len(done)} already recorded", flush=True)
    asyncio.run(run(args, rows, ids, veto, penalties))
    return 0


if __name__ == "__main__":
    sys.exit(main())
