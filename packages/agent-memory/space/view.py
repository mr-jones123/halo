"""HTML for the Satoru Space: the notes as file cards marked new or changed, and the writer's edit operations as
readable rows. Pure functions of the notes and the writer's output, so they are tested without a browser."""

import html
import json

STATUS_ADDED = "new"
STATUS_CHANGED = "changed"


def render_notes(store: dict[str, str], before: dict[str, str] | None = None) -> str:
    """Each note as a card, the index first; a note ``before`` lacks or holds differently is marked, and notes
    ``before`` held that ``store`` lacks are listed as deleted."""
    before = store if before is None else before
    paths = sorted(store, key=lambda path: (path != "MEMORY.md", path))
    cards = [_note_card(path, store[path], _status(path, store, before)) for path in paths]
    deleted = sorted(before.keys() - store.keys())
    if deleted:
        names = ", ".join(f"<code>{html.escape(path)}</code>" for path in deleted)
        cards.append(f'<div class="sat-deleted">deleted {names}</div>')
    return f'<div class="sat-notes">{"".join(cards)}</div>'


def render_ops(output: str) -> str:
    """The writer's output as one row per edit operation; a line that is not an operation is shown as it is."""
    if not output.strip():
        return '<div class="sat-empty">The model\'s edit operations appear here.</div>'
    rows = [_op_row(line) for line in output.strip().strip("`").splitlines() if line.strip()]
    return f'<div class="sat-ops">{"".join(rows)}</div>'


def render_summary(summary: str, seconds: float) -> str:
    failed = summary.startswith("nothing changed")
    tone = "sat-summary sat-failed" if failed else "sat-summary"
    lines = "".join(f"<li>{html.escape(line)}</li>" for line in summary.splitlines())
    return f'<div class="{tone}"><ul>{lines}</ul><span class="sat-time">{seconds:.0f} s</span></div>'


def _status(path: str, store: dict[str, str], before: dict[str, str]) -> str:
    if path not in before:
        return STATUS_ADDED
    return STATUS_CHANGED if before[path] != store[path] else ""


def _note_card(path: str, text: str, status: str) -> str:
    tag = f'<span class="sat-tag sat-{status}">{status}</span>' if status else ""
    return (
        f'<div class="sat-note{" sat-touched" if status else ""}"><div class="sat-path">{html.escape(path)}{tag}</div>'
        f"<pre>{html.escape(text.rstrip())}</pre></div>"
    )


def _op_row(line: str) -> str:
    try:
        op = json.loads(line)
    except json.JSONDecodeError:
        return f'<div class="sat-op"><span class="sat-kind">?</span><pre>{html.escape(line)}</pre></div>'
    if not isinstance(op, dict):
        return f'<div class="sat-op"><span class="sat-kind">?</span><pre>{html.escape(line)}</pre></div>'
    kind = str(op.get("op", "?"))
    path = html.escape(str(op.get("path", "")))
    if kind == "replace":
        body = (
            f'<pre class="sat-old">{html.escape(str(op.get("old", "")))}</pre>'
            f'<pre class="sat-new">{html.escape(str(op.get("new", "")))}</pre>'
        )
    elif kind in ("write", "append"):
        body = f"<pre>{html.escape(str(op.get('content', '')).rstrip())}</pre>"
    else:
        body = ""
    return (
        f'<div class="sat-op"><div class="sat-op-head"><span class="sat-kind sat-k-{html.escape(kind)}">'
        f"{html.escape(kind)}</span><code>{path}</code></div>{body}</div>"
    )


_KEY_FIELDS = {
    "entity": ("id", "type"),
    "set": ("entity", "attribute"),
    "retract": ("entity", "attribute"),
    "event": ("kind", "entity"),
    "link": ("src", "relation", "dst"),
}


def _v2_op_row(line: str) -> str:
    try:
        op = json.loads(line)
    except json.JSONDecodeError:
        op = None
    if not isinstance(op, dict):
        return f'<div class="sat-op"><span class="sat-kind">?</span><pre>{html.escape(line)}</pre></div>'
    kind = str(op.get("op", "?"))
    key = " · ".join(str(op[f]) for f in _KEY_FIELDS.get(kind, ()) if op.get(f))
    value = op.get("value") or op.get("text") or ", ".join(op.get("aliases") or [])
    body = f"<pre>{html.escape(str(value))}</pre>" if value else ""
    return (
        f'<div class="sat-op"><div class="sat-op-head"><span class="sat-kind sat-k-{html.escape(kind)}">'
        f"{html.escape(kind)}</span><code>{html.escape(key)}</code></div>{body}</div>"
    )


def render_v2_ops(output: str) -> str:
    """A v2 writer's output as one row per operation: its kind, its key and its value; a line that is not an
    operation is shown as it is."""
    if not output.strip():
        return '<div class="sat-empty">The model\'s operations appear here.</div>'
    rows = [_v2_op_row(line) for line in output.strip().strip("`").splitlines() if line.strip()]
    return f'<div class="sat-ops">{"".join(rows)}</div>'


def _history_key(row: dict) -> str:
    if row["table"] == "semantic":
        return f"{row['entity_id']} · {row['attribute']}"
    return str(row.get("event_id") or row.get("entity_id") or "")


def _history_value(row: dict) -> str:
    value = str(row.get("value") or row.get("text") or row.get("name") or "")
    if row["table"] == "episodic" and row.get("expires_session") is not None:
        value = f"{value} (expires after session {row['expires_session']})"
    return value


def _history_row(row: dict) -> str:
    parent = (row.get("parent_hash") or "")[:8] or "—"
    return (
        f"<tr><td>{row['session']}</td><td>{html.escape(row['table'])}</td><td>{html.escape(row['op'])}</td>"
        f"<td>{html.escape(_history_key(row))}</td><td>{html.escape(_history_value(row))}</td>"
        f"<td><code>{row['hash'][:8]}</code> ← <code>{html.escape(parent)}</code></td></tr>"
    )


def render_history(rows: list[dict]) -> str:
    """The store's rows as a table, oldest first: session, table, operation, key, value, and each row's hash with
    its parent's, so the chain is visible."""
    if not rows:
        return '<div class="sat-empty">Nothing stored yet. Remember a session first.</div>'
    head = "<tr><th>session</th><th>table</th><th>op</th><th>key</th><th>value</th><th>hash ← parent</th></tr>"
    return f'<div class="sat-history"><table>{head}{"".join(_history_row(r) for r in rows)}</table></div>'
