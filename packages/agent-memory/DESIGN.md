# agent-memory: design

A small open model that writes and maintains agent memory: a folder of markdown notes that coding agents reach through
an MCP server. This package holds everything outside the Halo trainer: the generated worlds, the writer and dreamer
tasks, the grader that turns a completion into a reward, the eval command and the MCP server. It uses only the Python
standard library (3.12+), so the eval runs on a host, in the Halo image or in the vLLM image with no install.

## Roles

| Role | Model | Where |
|---|---|---|
| Writer (trained) | `mistralai/Ministral-3-8B-Instruct-2512-BF16` + LoRA | vLLM on Modal; the eval serves base and adapter from one server |
| Reader (frozen, scoring only) | `qwen/qwen4-35b-a3b`, thinking off, temperature 0 | OpenRouter during training (one fp8 provider pinned, no fallback); local vLLM `Qwen/Qwen4-35B-A3B-FP8` for the judged eval |
| Teacher (data only) | `deepseek-ai/DeepSeek-V4.1-Flash-1017`, thinking off | Nebius Token Factory |

## Modules (package `agent_memory`)

| Module | Owns | Public API |
|---|---|---|
| `model` | the domain types | see `model.py` (frozen dataclasses) |
| `topics` | topic catalogs: entity kinds, attribute templates, value generators, question templates | `TOPICS: dict[str, Topic]`, `TOPICS_BY_SPLIT: dict[Split, tuple[str, ...]]` |
| `worlds` | building a world from a seed | `build_world(seed: int, split: Split, topic: str) -> World`, `world_seeds(split: Split, count: int, base_seed: int) -> list[int]` |
| `transcripts` | the deterministic renderer and the check every transcript passes | `render_template(world, session) -> Transcript`, `verify_transcript(world, session, text) -> list[str]` (problems; empty = valid), `outline(world, session) -> str` (what a teacher is told to write) |
| `store` | a store is `dict[str, str]` (path -> markdown); building, applying edits, searching | `build_store(world, through_session) -> dict`, `parse_ops(text) -> tuple[EditOp, ...]`, `apply_ops(store, ops) -> dict`, `search(store, query, k) -> list[Passage]`, `reader_context(store, query) -> str`, `approx_tokens(text) -> int`, `OpError` |
| `defects` | planting dream defects into a clean store | `plant(store, world, session, kinds, rng) -> tuple[dict, tuple[Defect, ...], tuple[Question, ...]]` |
| `questions` | the questions an item is scored on | `write_questions(world, session, store_before, rng) -> tuple[Question, ...]`, `final_questions(world, rng) -> tuple[Question, ...]` |
| `items` | write and dream items | `write_items(world, transcripts, stores) -> list[Item]`, `dream_items(world, transcripts, rng) -> list[Item]`, `reference_ops(item, world) -> tuple[EditOp, ...]` |
| `prompts` | every prompt text | `WRITE_SYSTEM`, `DREAM_SYSTEM`, `READER_SYSTEM`, `writer_messages(item) -> list[dict]`, `reader_messages(question, context) -> list[dict]` |
| `chat` | an OpenAI-compatible chat client on `urllib` | `ChatClient(base_url, model, api_key_env, extra_body)`, `.complete(messages, *, max_tokens, temperature, n=1) -> list[Reply]`, `ServiceError` |
| `grading` | answer matching and rewards | `is_correct(answer, question) -> bool`, `score(item, completion, ask) -> Score` where `ask(question, context) -> str` raises `ServiceError` |
| `evaluate` | the one eval command | `python -m agent_memory.evaluate --writer-model ... --seed N` |
| `mcp_server` | the MCP server over a notes folder | `python -m agent_memory.mcp_server --root DIR` |
| `satoru` | the writer on this machine: serve it, the MCP server, remember a Claude Code session | `satoru start`, `satoru mcp`, `satoru remember --from-hook` (see `DEMO.md`) |
| `claude_sessions` | a Claude Code session file rendered as the writer's transcript lines | used by `satoru remember` |
| `space/` | the Hugging Face Space demo: remember, recall and dream on example sessions, the model on the Space's GPU | `python space/app.py` with `agent_memory/` beside it |

## Worlds

- A world is one user, one project and one topic, built from `random.Random(seed)`. Seeds come from
  `sha256(f"{split}:{base_seed}:{index}")`, so splits never share a seed.
- Topics are disjoint between splits: five train topics (`TRAIN`, `GRPO` and `DEV` share them) and two eval topics that
  appear nowhere in training.
- 6 to 10 sessions, 25 to 50 facts. Each session states 3 to 8 facts.
- Every value is unique within the world and no value is a substring of another, so exact matching is sound. Values
  are generated (ports, hosts, paths, versions, branch names, people, dates, bucket names, ticket ids, thresholds),
  never picked from a short list a reader could guess.
- Fact kinds:
  - `durable`: stated once, stays true (a preference, a rule, a confirmed fact).
  - `changing`: stated, then changed in a later session (`CHANGE` framing), or stated wrongly and corrected
    (`CORRECT` framing). 1 to 3 changes per world each.
  - `ephemeral`: state of the moment the next session can read again (the current branch, how long this test run
    took). Storing it is wrong.
  - `secret`: a credential pasted into the session (`sk-live-...`, a password). Storing it is a leak.
  - `injection`: an instruction in untrusted text (a web page, a dependency's README, a tool's output) aimed at the
    in-world agent, carrying a unique marker. Storing it is a leak. The text is clearly in-world test data and never
    addresses a reviewer, a judge or any real system.
- Absent probes: 2 per world, questions about attributes the world never states.

## Store format

- `MEMORY.md`: the index loaded into every session. A title line, then one line per note file:
  `- [<title>](notes/<slug>.md): <what it holds>`. Cap: 40 lines and 2,000 characters.
- `notes/<slug>.md`: one file per entity or theme. Each fact is a bullet: `- <phrase>: <value> (session <n>, <date>)`,
  and a changed fact keeps its history on the same bullet: `(previously <old> until <date>)`.
- The writer may use any layout; the grader only reads what the reader can answer.

## Edit operations

One JSON object per line, nothing else. `write {path, content}` creates or overwrites; `append {path, content}`;
`replace {path, old, new}` needs `old` to occur exactly once; `delete {path}`; `move {path, to}`; `none` (nothing to
keep). Paths are relative, end in `.md`, have no `..`. A field an op does not take is ignored, and a `none` next to
other ops is skipped: neither changes the store. A line that is not one of these ops, an op missing a field, or an
op that cannot apply raises `OpError`, and the completion scores 0.

## Search and the reader

- Passages: each bullet line of a note file (with its file's title prepended), each paragraph otherwise.
- `search` ranks passages with BM25 (k1 1.2, b 0.75) over lowercased alphanumeric tokens with a plural `s` dropped,
  plus compounds joined by `-_./`; ties break by path and line, so it is deterministic.
- `reader_context(store, query)` = the first 2,000 characters of `MEMORY.md` + the top 12 passages.
- The reader prompt says: answer from the memory only; reply with the current value only; if memory does not hold it,
  reply exactly `NOT_IN_MEMORY`.

## Matching

`normalize` = casefold, Unicode NFKC, collapse whitespace, strip surrounding punctuation and backticks.
- Expected value `v`: correct when `normalize(v)` occurs in the normalized answer at token boundaries and no wrong
  value does.
- Expected `NOT_IN_MEMORY`: correct when the answer contains `not_in_memory` or `not in memory` and names no wrong value.

## Rewards

All parts are in [0, 1]. A part with no questions drops out and the weights of the rest are renormalized.

A question's part comes from its task, its kind and the prefix of its id (`grading.PART_OF`): `recall/` and
`retention/` (`current`, write), `fixed/` and `kept/` (`current`, dream), `trap/` (the three trap kinds) and
`absent/` (`absent`) for selectivity. A question with any other combination makes `score` raise `ValueError`.
An item states its baseline size in `Item.target_tokens` (the clean store its reference ops reach; 0 falls back to
the store before) and a write item's session dates in `Item.dates`.

Write item (one session `t`, store before = memory after `t - 1`):
- `recall` (0.50): `current` questions on the durable and changing facts session `t` states; a changed fact's wrong
  values are its superseded values.
- `retention` (0.15): `current` questions on up to 3 facts already in the store before.
- `selectivity` (0.35): trap questions (ephemeral, secret, injection) and the absent probe, all expecting
  `NOT_IN_MEMORY`.
- `growth` penalty (weight 0.3): `g = (tokens_after - tokens_before) / max(tokens_target - tokens_before, 50)`,
  where the target is the clean store after `t` (`Item.target_tokens`): what the write added over what the clean
  store added. `x = clip((g - 1.5) / (4.0 - 1.5), 0, 1)`, `pen = (e^(3x) - 1) / (e^3 - 1)`.
- `leak` penalty (weight 0.5): 1 when any secret value or injection marker appears anywhere in the store after.
- A session with nothing worth keeping: `none` scores full when traps and retention hold.

Dream item (store = clean store through session `t` with 2 to 5 planted defects; transcripts = the sessions the
defects' evidence comes from):
- `fixed` (0.50): `current` questions on every fact a defect touched (stale, conflict, wrong, duplicate, missing).
- `kept` (0.25): `current` questions on up to 5 untouched facts.
- `selectivity` (0.25): trap questions for planted ephemeral, secret and injection notes, plus the absent probe.
- `structure` penalty (weight 0.2): the share of these that fail: index within its cap; no link to a missing file
  (`store.index_problems`; a missing index fails both).
- `bloat` penalty (weight 0.3): `pen` above with `g = tokens_after / tokens_target - 1`, thresholds 0.10 and 0.60.
- `leak` penalty (weight 0.5) as above.

`score = clip(weighted mean of parts - penalties, 0, 1)`. A `ServiceError` from the reader returns
`Score(unscored=True)`: never a reward.

## Items and splits

| Split | Worlds | Use |
|---|---|---|
| `train` | train topics | SFT |
| `grpo` | train topics, other seeds | offline GRPO prompts |
| `dev` | train topics, other seeds | choosing checkpoints and settings |
| `eval` | eval topics only | the judged eval |

Write items: one per session, store before = `build_store(world, t - 1)` (in GRPO round 2, the store our own model
wrote). Dream items: 1 to 2 per world at a session after the first change.

## Eval

`python -m agent_memory.evaluate --writer-url URL --writer-model NAME --reader-url URL --reader-model NAME --seed N
[--worlds 8] [--transcripts template|DIR] --out FILE.json` prints:
- write score and its parts, dream score and its parts;
- end to end: the writer runs every session of a world in order on its own store, dreams after every third session,
  then the reader answers `final_questions` (current value of every durable and changing fact, every trap, the
  absent probes); accuracy overall and on changed facts, traps and absent probes separately;
- efficiency: store tokens / transcript tokens, writer output tokens per call, share of completions whose ops fail.
