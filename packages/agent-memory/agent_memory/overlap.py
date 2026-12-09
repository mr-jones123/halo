"""The overlap check between the training data and the published eval: exact duplicate transcripts, the largest share
of an eval transcript's 13-word shingles that any one training transcript holds, planted values the two share, and
topics and world ids. Training data is the folders agent_memory.generate wrote for the train and grpo splits.

    python -m agent_memory.overlap --train DIR [DIR ...] --eval eval-data/seed0 eval-data/seed1 eval-data/seed2
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from agent_memory.records import load_jsonl
from agent_memory.worlds import resolve_folded

SHINGLE_WORDS = 13


def build_shingles(text: str) -> set[str]:
    """The text's runs of ``SHINGLE_WORDS`` lowercase words."""
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i : i + SHINGLE_WORDS]) for i in range(max(0, len(words) - SHINGLE_WORDS + 1))}


def is_unguessable(value: str) -> bool:
    """A value with letters and digits mixed, long enough that two worlds share it only by copying."""
    return len(value) >= 8 and any(c.isdigit() for c in value) and any(c.isalpha() for c in value)


def _load(folders: list[Path], name: str) -> list[dict]:
    return [row for folder in folders for row in load_jsonl(folder / name)]


def _shingle_shares(train_texts: list[str], eval_texts: list[str]) -> list[float]:
    """For each eval transcript, the largest share of its shingles that one training transcript holds."""
    index: dict[str, set[int]] = {}
    for number, text in enumerate(train_texts):
        for shingle in build_shingles(text):
            index.setdefault(shingle, set()).add(number)
    shares = []
    for text in eval_texts:
        shingles = build_shingles(text)
        hits = Counter(number for shingle in shingles for number in index.get(shingle, ()))
        shares.append(max(hits.values(), default=0) / max(1, len(shingles)))
    return shares


def _values(worlds: list[dict]) -> list[str]:
    return [s["value"] for w in worlds for f in w["facts"] for s in f["statements"]]


def build_report(train: list[Path], held_out: list[Path]) -> dict:
    """Every overlap count between the training folders ``train`` and the eval folders ``held_out``."""
    train_texts = [row["text"] for row in _load(train, "transcripts.jsonl")]
    eval_texts = [row["text"] for row in _load(held_out, "transcripts.jsonl")]
    train_worlds, eval_worlds = _load(train, "worlds.jsonl"), _load(held_out, "worlds.jsonl")
    shares = _shingle_shares(train_texts, eval_texts)
    train_values = {resolve_folded(value) for value in _values(train_worlds)}
    shared = [value for value in _values(eval_worlds) if resolve_folded(value) in train_values]
    stripped = {text.strip() for text in train_texts}
    eval_topics, train_topics = {w["topic"] for w in eval_worlds}, {w["topic"] for w in train_worlds}
    return {
        "train_transcripts": len(train_texts),
        "eval_transcripts": len(eval_texts),
        "exact_duplicate_transcripts": sum(text.strip() in stripped for text in eval_texts),
        "max_shingle_share": round(max(shares, default=0.0), 4),
        "eval_transcripts_over_0.2_shingle_share": sum(share > 0.2 for share in shares),
        "eval_values": len(_values(eval_worlds)),
        "eval_values_in_training": len(shared),
        "unguessable_eval_values_in_training": [value for value in shared if is_unguessable(value)],
        "eval_topics": sorted(eval_topics),
        "train_topics": sorted(train_topics),
        "shared_topics": sorted(eval_topics & train_topics),
        "shared_world_ids": sorted({w["id"] for w in eval_worlds} & {w["id"] for w in train_worlds}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent_memory.overlap", description=__doc__)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--eval", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    report = build_report(args.train, args.eval)
    text = json.dumps(report, indent=1)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
