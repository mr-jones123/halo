"""v2 SFT rows: for every session of every world in a generated dataset, the writer prompt on the state the
reference ops reach before it, with that session's reference ops as the assistant turn."""

import argparse
import sys
from collections.abc import Iterator
from pathlib import Path
from statistics import fmean

from agent_memory.corpus import load_transcripts, load_worlds, resolve_world_transcripts
from agent_memory.model import Task, World
from agent_memory.records import save_jsonl
from agent_memory.v2.db import MemoryDB
from agent_memory.v2.ops import format_ops
from agent_memory.v2.prompts import writer_messages
from agent_memory.v2.targets import session_ops


def world_rows(world: World, transcripts: dict[int, str]) -> Iterator[dict]:
    """One SFT row per session of ``world``, in session order."""
    db = MemoryDB()
    for session in world.sessions:
        ops = session_ops(world, session.index)
        messages = writer_messages(db.state(), session.index, session.date, transcripts[session.index])
        yield {
            "prompt": [*messages, {"role": "assistant", "content": format_ops(ops)}],
            "task": Task.WRITE.value,
            "world_id": world.id,
            "item_id": f"{world.id}/write/{session.index}",
            "source": "reference",
        }
        db.apply(ops, session=session.index, at=session.date)


def dataset_rows(data_dir: Path) -> list[dict]:
    """The SFT rows of every world in ``data_dir``."""
    by_world = load_transcripts(data_dir)
    rows: list[dict] = []
    for world in load_worlds(data_dir):
        texts = {t.session: t.text for t in resolve_world_transcripts(world, by_world)}
        rows.extend(world_rows(world, texts))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent_memory.v2.sft", description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="a folder agent_memory.generate wrote")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = dataset_rows(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(args.out, rows)
    mean = fmean(len(row["prompt"][-1]["content"]) for row in rows) if rows else 0.0
    print(f"{len(rows)} SFT rows written to {args.out}; mean assistant length {mean:.1f} characters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
