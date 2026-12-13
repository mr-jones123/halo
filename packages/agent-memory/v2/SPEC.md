# Satoru v2: memory in SQLite, semantic and episodic

v1 writes text edits to markdown notes. v2 writes structured operations into an append-only SQLite store with two
memory types, semantic and episodic. Procedural memory is out of scope for v2.

## Decision rule, set before any result

v2 replaces v1 as the submission only if, on eval seeds 0 to 2 with the same reader, its mean end-to-end accuracy
is above v1's 0.911 and its failed-operation share is at most v1's 5.6%, measured and documented by Dec 14, 12:00
PM (UTC+8). Otherwise v1 stays and v2 continues after the cutoff.

## Memory types

| Type | Holds | From |
|---|---|---|
| semantic | durable facts about entities, and the user profile; a changed value supersedes the old one | the world's durable and changing facts |
| episodic | dated events and short-lived states; a state expires at the end of its session | session tasks, ephemeral facts, and the fact that a secret was shared (never its value) |

Nothing is stored for an instruction found in tool output or other untrusted text.

## Storage

Every table is append-only: a change appends a row, nothing is updated or deleted. The current state is the latest
row per key whose op is not a retraction.

Shared columns on every memory table: `row_id`, `hash` (SHA-256 of the row's canonical content and `parent_hash`),
`parent_hash` (the previous row for the same key, null for the first), `session`, `at`, `actor`
(`remember`, `dream`, `user`, `import`), `op` (`add`, `set`, `retract`, `merge`, `expire`).

| Table | Key | Own columns |
|---|---|---|
| `entities` | `entity_id` | `name`, `type` (host, service, project, person, file, decision, other), `aliases` (JSON) |
| `semantic` | `entity_id`, `attribute` | `value`, `source` (user, assistant, tool) |
| `episodic` | `event_id` | `entity_id` (nullable), `kind` (event, state, secret_shared), `text`, `happened_session`, `expires_session` |
| `links` | `src`, `relation`, `dst` | none |
| `records` | `type`, `key` | `data` (JSON): a memory whose shape is not settled yet |

Schema changes are numbered migrations (`001_core.sql`, ...) recorded in `schema_version` and applied at start.
A migration only adds tables or columns. A new memory type is a registry entry: its table, its fields, how it
renders for the reader and how dreaming checks it.

## Operations the model writes

One JSON object per line, as in v1. The harness supplies the session and date, so the model writes neither.

| Op | Fields | Task |
|---|---|---|
| `entity` | `id`, `name`, `type`, `aliases` | write, dream |
| `set` | `entity`, `attribute`, `value`, `source` | write, dream |
| `retract` | `entity`, `attribute` | write, dream |
| `event` | `text`, `kind`, optional `entity` | write |
| `link` | `src`, `relation`, `dst` | write, dream |
| `merge` | `from`, `into` (entities) | dream |
| `expire` | `event` | dream |
| `none` | none | write, dream |

An op that names an unknown entity, retracts a missing fact or does not parse makes the whole answer fail, as in v1.

## Rendering for the reader

The reader stays the same model with the same prompt, so v1 and v2 are scored on equal terms. The current state
renders as one page per entity in v1's note shape (value, the session it was set, earlier values as history),
plus an index, plus a "Recent sessions" timeline of episodic events. Expired states render only in the timeline,
worded as past ("in session 3 the VPN was being debugged"), never as a current value.

## Training targets

Computed from each world's fact table, with no teacher model:

| World fact | v2 op |
|---|---|
| durable, changing (state, change, correct) | `set`; a later value is a new `set` that supersedes the old |
| ephemeral | `event` of kind `state` |
| secret | nothing (decision D3: a `secret_shared` event is left out of v2, so trap answers stay NOT_IN_MEMORY) |
| injection, untrusted channel | nothing |
| session task | `event` of kind `event` |
| entity first mentioned | `entity` |
| dream defects (stale, conflict, wrong, duplicate, missing, broken link) | `set`, `retract`, `merge`, `link`, `expire` |

## Eval

The same 24 eval worlds, seeds and questions as v1; the headline is end-to-end accuracy on v1's questions, so
the two compare directly. New episodic questions ("what was being worked on in session N?") are scored apart and
are not in the headline.

## Checks before training

1. Replaying the reference ops of every dev world and rendering them lets the reader answer 100% of clean
   questions and 100% NOT_IN_MEMORY on empty stores, as the v1 reader check did.
2. No trap question is answered from a rendered expired state or a `secret_shared` event.
3. Store tests: replay is deterministic, hashes chain, a failed answer writes no row, two writers do not
   interleave, migrations apply to an older database.

## Steps and cost

| Step | Where | Cost |
|---|---|---|
| Store, migrations, op parser and applier, renderer, tests | Mac | $0 |
| Targets from worlds, reader check on rendered references | Mac, then Modal or OpenRouter | about $1 |
| SFT, same recipe as v1 | Modal H200, about 65 min | about $6 |
| Checkpoint pick on dev | Modal | about $3 |
| Eval seeds 0 to 2 | Modal and OpenRouter | about $5 |

About $15 per attempt; Modal credit left covers about three.

## Index order

`MEMORY.md` lists entities in the order the writer first wrote them, while v1's `build_store` lists them in the
world's entity order. The lines are the same; only their order differs, in 1,767 of 3,414 dev and train sessions.
The reader never depends on index order: `reader_context` gives it the whole index and the top search passages,
and search ranks passages by score. The world's entity order is generator bookkeeping a writer cannot see, so
neither side is changed.
