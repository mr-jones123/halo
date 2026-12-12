import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "space"))

from view import render_notes, render_ops, render_summary


def test_notes_mark_new_changed_and_deleted_and_escape_html():
    before = {"MEMORY.md": "# Memory\n", "notes/a.md": "# a\n", "notes/gone.md": "# gone\n"}
    after = {"MEMORY.md": "# Memory\n- a\n", "notes/a.md": "# a\n", "notes/b.md": "<b>x</b>\n"}
    out = render_notes(after, before)
    assert out.index("MEMORY.md") < out.index("notes/a.md") < out.index("notes/b.md")
    assert 'sat-changed">changed' in out.split("notes/a.md")[0]
    assert 'sat-new">new' in out.split("notes/b.md")[1]
    assert "notes/a.md</div>" in out
    assert "deleted <code>notes/gone.md</code>" in out
    assert "&lt;b&gt;x&lt;/b&gt;" in out and "<b>x</b>" not in out


def test_ops_rows_show_each_kind_and_keep_unparseable_lines():
    output = (
        '{"op": "replace", "path": "notes/a.md", "old": "port 80", "new": "port 8443"}\n'
        '{"op": "delete", "path": "notes/b.md"}\n'
        "not an op"
    )
    out = render_ops(output)
    assert out.count('class="sat-op"') == 3
    assert 'sat-old">port 80' in out and 'sat-new">port 8443' in out
    assert "<code>notes/b.md</code>" in out and "not an op" in out
    assert "appear here" in render_ops("  ")


def test_summary_flags_a_failed_call():
    assert "sat-failed" in render_summary("nothing changed: ops failed", 3.2)
    assert "sat-failed" not in render_summary("added notes/a.md", 48.0)
    assert ">48 s<" in render_summary("added notes/a.md", 48.0)
