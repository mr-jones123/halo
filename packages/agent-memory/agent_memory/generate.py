"""The dataset generator: worlds for a split, and one transcript per session written by the teacher model, checked
against the world and replaced by the template renderer when the teacher cannot pass the check."""

import argparse
import dataclasses
import sys
from collections.abc import Iterator
from pathlib import Path

from agent_memory.chat import ChatClient, Reply, build_client, map_ordered
from agent_memory.corpus import TRANSCRIPTS_FILE, WORLDS_FILE, build_split_worlds
from agent_memory.model import ServiceError, Split, World
from agent_memory.records import build_record, load_jsonl, save_jsonl
from agent_memory.transcripts import outline, render_template, verify_transcript

TEACHER_SYSTEM = (
    "You write realistic transcripts of coding-agent sessions: a developer working with an AI coding agent in a "
    "terminal. Follow the outline you are given exactly: use its line format, keep every value it lists "
    "character for character, state each fact through the speaker and framing the outline gives, and add no "
    "other fact, number, path, name or date. Make the surrounding work read like a real session. Reply with the "
    "transcript only."
)
TEACHER_ATTEMPTS = 3
TEACHER_MAX_TOKENS = 6000


@dataclasses.dataclass(frozen=True)
class SessionText:
    """One session's transcript and how it was made; ``usage`` sums every teacher call it took."""

    text: str
    renderer: str
    attempts: int
    problems: tuple[str, ...]
    prompt_tokens: int
    completion_tokens: int
    provider: str


def _retry_request(problems: tuple[str, ...]) -> str:
    listed = "\n".join(f"- {problem}" for problem in problems)
    return f"The transcript has these problems:\n{listed}\nWrite the whole transcript again with them fixed."


def _session_text(text: str, renderer: str, replies: list[Reply], problems: tuple[str, ...]) -> SessionText:
    return SessionText(
        text=text,
        renderer=renderer,
        attempts=len(replies),
        problems=problems,
        prompt_tokens=sum(r.prompt_tokens for r in replies),
        completion_tokens=sum(r.completion_tokens for r in replies),
        provider=replies[-1].provider if replies else "",
    )


def build_session_text(client: ChatClient | None, world: World, session: int) -> SessionText:
    """The teacher's transcript of ``session`` once it passes ``verify_transcript``, asked up to
    ``TEACHER_ATTEMPTS`` times with the last attempt's problems; the template renderer's otherwise, or when
    ``client`` is ``None``."""
    if client is None:
        return _session_text(render_template(world, session).text, "template", [], ())
    problems: tuple[str, ...] = ()
    replies: list[Reply] = []
    messages = [{"role": "system", "content": TEACHER_SYSTEM}, {"role": "user", "content": outline(world, session)}]
    for _ in range(TEACHER_ATTEMPTS):
        try:
            reply = client.complete(messages, max_tokens=TEACHER_MAX_TOKENS, temperature=0.8)[0]
        except ServiceError as err:
            problems = (f"teacher service: {err}",)
            break
        replies.append(reply)
        problems = tuple(verify_transcript(world, session, reply.text))
        if reply.finish_reason == "length":
            problems = (*problems, "the transcript was cut off at the token limit")
        if not problems:
            return _session_text(reply.text, client.model, replies, ())
        messages = [
            *messages[:2],
            {"role": "assistant", "content": reply.text},
            {"role": "user", "content": _retry_request(problems)},
        ]
    return _session_text(render_template(world, session).text, "template", replies, problems)


def find_done_world_ids(out: Path) -> set[str]:
    """The worlds a previous run finished, after dropping transcript rows of a world it did not finish."""
    done = {row["id"] for row in load_jsonl(out / WORLDS_FILE)}
    rows = list(load_jsonl(out / TRANSCRIPTS_FILE))
    kept = [row for row in rows if row["world_id"] in done]
    if len(kept) != len(rows):
        save_jsonl(out / TRANSCRIPTS_FILE, kept)
    return done


def build_transcript_rows(
    client: ChatClient | None, worlds: list[World], *, concurrency: int
) -> Iterator[tuple[World, list[dict]]]:
    """Each world with its transcript rows, in world order, writing sessions ``concurrency`` at a time."""
    tasks = [(world, session.index) for world in worlds for session in world.sessions]
    texts = map_ordered(lambda task: build_session_text(client, *task), tasks, concurrency=concurrency)
    rows: list[dict] = []
    for (world, session), text in zip(tasks, texts, strict=True):
        rows.append(
            {
                "world_id": world.id,
                "session": session,
                "text": text.text,
                "renderer": text.renderer,
                "teacher": client.model if client is not None else "",
                "provider": text.provider,
                "attempts": text.attempts,
                "problems": list(text.problems),
                "prompt_tokens": text.prompt_tokens,
                "completion_tokens": text.completion_tokens,
            }
        )
        if session == world.sessions[-1].index:
            yield world, rows
            rows = []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m agent_memory.generate", description=__doc__)
    parser.add_argument("--split", type=Split, choices=list(Split), required=True)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--base-seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--teacher", choices=["nebius", "template"], default="nebius")
    parser.add_argument("--price-in", type=float, default=0.0, help="USD per million prompt tokens")
    parser.add_argument("--price-out", type=float, default=0.0, help="USD per million completion tokens")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    client = build_client("nebius") if args.teacher == "nebius" else None
    done = find_done_world_ids(args.out)
    worlds = [w for w in build_split_worlds(args.split, args.worlds, args.base_seed) if w.id not in done]
    print(f"{len(done)} worlds already done, {len(worlds)} to write in {args.out}")
    totals = {"prompt_tokens": 0, "completion_tokens": 0, "sessions": 0, "template": 0}
    for world, rows in build_transcript_rows(client, worlds, concurrency=args.concurrency):
        save_jsonl(args.out / TRANSCRIPTS_FILE, rows, append=True)
        save_jsonl(args.out / WORLDS_FILE, [build_record(world)], append=True)
        totals["prompt_tokens"] += sum(r["prompt_tokens"] for r in rows)
        totals["completion_tokens"] += sum(r["completion_tokens"] for r in rows)
        totals["sessions"] += len(rows)
        fallbacks = sum(r["renderer"] == "template" for r in rows)
        totals["template"] += fallbacks
        print(f"{world.id}: {len(rows)} sessions, {fallbacks} from the template", flush=True)
    cost = (totals["prompt_tokens"] * args.price_in + totals["completion_tokens"] * args.price_out) / 1e6
    print(
        f"sessions {totals['sessions']} (template {totals['template']}), prompt tokens {totals['prompt_tokens']}, "
        f"completion tokens {totals['completion_tokens']}, estimated cost ${cost:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
