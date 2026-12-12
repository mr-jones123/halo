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
