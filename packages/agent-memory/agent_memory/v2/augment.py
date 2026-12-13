"""Momentary-state lines added to v2 SFT rows. The generated worlds give only four kinds of momentary state, so a
writer trained on them learns those four phrases rather than the rule; these lines add more kinds, each said once
in the session and kept as an expiring ``state`` event. None names an eval topic or an eval world's phrase."""

import json
import random

from agent_memory.v2.ops import EventOp, format_op

# (what is measured, unit, low, high); a float range gives one decimal.
MOMENTARY = (
    ("free disk on the build box right now", "GB", 5, 400),
    ("open pull requests at the moment", "", 2, 40),
    ("queue depth on the worker right now", "", 10, 9000),
    ("GPU memory in use this minute", "GiB", 3, 79),
    ("training step the run is on right now", "", 200, 90000),
    ("validation loss at the latest checkpoint just now", "", 0.1, 3.0),
    ("pending orders in the queue right now", "", 3, 900),
    ("active users on the dashboard at the moment", "", 10, 5000),
    ("p95 latency on the last request batch", "ms", 20, 2400),
    ("memory used by the API process right now", "MiB", 120, 6000),
    ("failing tests in this run", "", 1, 30),
    ("time the current deploy has been running", "s", 20, 1800),
    ("rows processed so far by tonight's job", "", 1000, 9000000),
    ("lag on the consumer group right now", "s", 1, 600),
    ("simulator boot time this run", "s", 8, 140),
    ("battery level on the test phone right now", "%", 5, 100),
    ("position in the app review queue today", "", 2, 300),
    ("cart abandonment over the last hour", "%", 10, 90),
    ("error rate over the past five minutes", "%", 0.1, 12.0),
    ("connections open on the pool right now", "", 3, 400),
    ("epoch the run is on at the moment", "", 1, 60),
    ("throughput of the current batch", " rows/s", 100, 90000),
    ("GPU temperature right now", "C", 40, 89),
    ("minutes left on the current upload", "min", 1, 120),
    ("stock count shown in the admin just now", "", 0, 900),
    ("files changed in the working tree right now", "", 1, 60),
    ("size of the open log file at the moment", "MB", 1, 4000),
    ("retries so far on the flaky job", "", 1, 9),
    ("tickets open in the support inbox this morning", "", 1, 200),
    ("seconds since the last worker heartbeat", "s", 1, 300),
    ("position of our build in the CI queue", "", 1, 40),
    ("requests per second hitting staging right now", "", 5, 4000),
    ("local port the preview server picked this time", "", 3000, 65000),
    ("build artifacts waiting to upload right now", "", 1, 80),
    ("elapsed time of the migration so far", "s", 10, 5000),
    ("items left in the refund backlog today", "", 0, 300),
)
SAYINGS = ("tool: {what}: {value}", "user: fyi, {what} is {value}", "assistant: Quick check: {what} is {value}.")
SHARE = 0.6


def _value(rng: random.Random, unit: str, low: float, high: float) -> str:
    number = f"{rng.uniform(low, high):.1f}" if isinstance(low, float) else str(rng.randint(low, high))
    return f"{number}{unit}"


def add_momentary(row: dict, rng: random.Random) -> dict:
    """``row`` with one or two momentary lines inserted into its transcript and an expiring ``state`` event for
    each appended to its answer; the row is returned unchanged when its prompt has no transcript block."""
    user = row["prompt"][1]["content"]
    head, sep, rest = user.partition("\n### Session ")
    body_start = rest.find("\n") + 1
    body, end, tail = rest[body_start:].rpartition("\n\nWrite the operations.")
    if not sep or not body_start or not end:
        return row
    lines = body.splitlines()
    events = []
    for what, unit, low, high in rng.sample(MOMENTARY, rng.randint(1, 2)):
        value = _value(rng, unit, low, high)
        lines.insert(rng.randint(1, len(lines)), rng.choice(SAYINGS).format(what=what, value=value))
        events.append(format_op(EventOp(f"{what}: {value}", "state")))
    answer = row["prompt"][2]["content"]
    answer = "\n".join(events) if answer.strip() == '{"op": "none"}' else "\n".join([answer, *events])
    new_user = f"{head}{sep}{rest[:body_start]}{chr(10).join(lines)}{end}{tail}"
    prompt = [row["prompt"][0], {**row["prompt"][1], "content": new_user}, {**row["prompt"][2], "content": answer}]
    return {**row, "prompt": prompt, "source": "reference+momentary"}


def augment(rows: list[dict], seed: int = 0) -> list[dict]:
    """Every row, ``SHARE`` of them with momentary lines added; the same seed gives the same rows."""
    rng = random.Random(seed)
    return [add_momentary(row, rng) if rng.random() < SHARE else row for row in rows]


def main() -> None:
    import argparse  # noqa: PLC0415 - only the command line needs it

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src")
    parser.add_argument("dst")
    args = parser.parse_args()
    with open(args.src, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    out = augment(rows)
    with open(args.dst, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(f"{sum(r.get('source') == 'reference+momentary' for r in out)} of {len(out)} rows augmented")


if __name__ == "__main__":
    main()
