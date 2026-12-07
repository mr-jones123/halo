"""The worlds of a split, a generated dataset on disk (its worlds and their transcripts), the template transcripts that stand in for one,
and the write and dream items a world yields."""

import random
from pathlib import Path

from agent_memory.items import dream_items, write_items
from agent_memory.model import Item, Split, Transcript, World
from agent_memory.records import build_from_record, load_jsonl
from agent_memory.store import build_store
from agent_memory.topics import TOPICS_BY_SPLIT
from agent_memory.transcripts import render_template
from agent_memory.worlds import build_world, world_seeds

WORLDS_FILE = "worlds.jsonl"
TRANSCRIPTS_FILE = "transcripts.jsonl"


def build_split_worlds(split: Split, count: int, base_seed: int) -> list[World]:
    """The first ``count`` worlds of ``split`` for ``base_seed``; world ``i`` takes the split's topics in turn."""
    topics = TOPICS_BY_SPLIT[split]
    seeds = world_seeds(split, count, base_seed)
    return [build_world(seed, split, topics[i % len(topics)]) for i, seed in enumerate(seeds)]


def load_worlds(data_dir: Path) -> list[World]:
    """The worlds of a generated dataset, in file order."""
    return [build_from_record(World, row) for row in load_jsonl(data_dir / WORLDS_FILE)]


def load_transcripts(data_dir: Path) -> dict[str, list[Transcript]]:
    """A generated dataset's transcripts by world id, each list in session order."""
    by_world: dict[str, list[Transcript]] = {}
    for row in load_jsonl(data_dir / TRANSCRIPTS_FILE):
        transcript = Transcript(row["world_id"], int(row["session"]), row["text"], row["renderer"])
        by_world.setdefault(transcript.world_id, []).append(transcript)
    for transcripts in by_world.values():
        transcripts.sort(key=lambda t: t.session)
    return by_world


def build_template_transcripts(world: World) -> list[Transcript]:
    """Every session of ``world`` from the template renderer, in session order."""
    return [render_template(world, session.index) for session in world.sessions]


def resolve_world_transcripts(world: World, by_world: dict[str, list[Transcript]]) -> list[Transcript]:
    """``world``'s transcripts from a loaded dataset; raises ``ValueError`` when a session has none."""
    transcripts = by_world.get(world.id, [])
    missing = sorted({s.index for s in world.sessions} - {t.session for t in transcripts})
    if missing:
        raise ValueError(f"world {world.id} has no transcript for sessions {missing}; regenerate it.")
    return transcripts


def build_world_items(world: World, transcripts: list[Transcript]) -> list[Item]:
    """The world's write items (one per session, the store before it built from the world) and its dream items,
    drawn with a generator seeded by the world's seed."""
    stores = {session.index: build_store(world, session.index - 1) for session in world.sessions}
    return [*write_items(world, transcripts, stores), *dream_items(world, transcripts, random.Random(world.seed))]
