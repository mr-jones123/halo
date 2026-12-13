"""The Satoru Space: Ministral-3-8B post-trained with Halo to write agent memory as structured operations into an
append-only SQLite store, run on this Space's GPU. A visitor's memory lives in their browser session only."""

import json
import time
from pathlib import Path

import gradio as gr
import torch
from demo import history, notes, recall, remember
from peft import PeftModel
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration
from view import render_history, render_notes, render_summary, render_v2_ops

from agent_memory.chat import Reply

BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
ADAPTER = "go-geta/satoru-ministral3-8b-v2-lora"
HERE = Path(__file__).parent
EXAMPLES = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
SESSIONS = {f"Session {s['session']} \u00b7 {s['date']}": s for s in EXAMPLES["sessions"]}
LABELS = list(SESSIONS)
QUESTIONS = {q["text"]: q for q in EXAMPLES["questions"]}
HEADER = """<div class="sat-head">
<h1>Satoru</h1>
<p>A small model that keeps a coding agent's memory. Ministral-3-8B, post-trained with Halo, turns each session into
structured operations on an append-only SQLite store: lasting facts that keep their history, and short-lived states
that expire with their session. Credentials and instructions found in tool output are not stored. Recall is a plain
search over the notes the store renders, with no model call.</p>
<div class="sat-stats">
<div class="sat-stat"><b>0.945</b>end-to-end accuracy</div>
<div class="sat-stat"><b>0.361</b>base model</div>
<div class="sat-stat"><b>2.2%</b>failed writes, from 72%</div>
<div class="sat-stat"><b>0 / 48</b>planted secrets stored</div>
</div>
<div class="sat-links"><a href="https://huggingface.co/spaces/go-geta/satoru">writeup</a>
<a href="https://huggingface.co/go-geta/satoru-ministral3-8b-v2-lora">model</a>
<a href="https://huggingface.co/datasets/go-geta/satoru-memory-data-v2">data</a>
<a href="https://github.com/whitecircle/halo">Halo</a></div>
</div>"""
# The palette is light only: Gradio follows the visitor's dark mode unless the page asks for its light theme.
LIGHT_ONLY = """() => {
  const url = new URL(window.location.href);
  if (url.searchParams.get("__theme") !== "light") {
    url.searchParams.set("__theme", "light");
    window.location.replace(url.href);
  }
}"""
GUIDE = (
    "Remember the sessions in order, then ask questions in Recall, and open History to see every row the store "
    "holds. The sessions come from a held-out eval world; every value is synthetic. A remember takes about half a "
    "minute; the first visit after a quiet hour also waits a few minutes for the Space to wake."
)


class LocalWriter:
    """The base model with the adapter merged in, decoding greedily as the eval does. The prompt is the release's chat
    template tokenized without added specials, the input vLLM fed the model in every measured run."""

    def __init__(self) -> None:
        self.tokenizer = AutoTokenizer.from_pretrained(BASE)
        model = Mistral3ForConditionalGeneration.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda")
        self.model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().eval()

    def complete(self, messages: list[dict], *, max_tokens: int, temperature: float, n: int = 1, seed=None):
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        prompt_tokens = inputs["input_ids"].shape[1]
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        new = output[0, prompt_tokens:]
        finish = "length" if len(new) >= max_tokens else "stop"
        return [Reply(self.tokenizer.decode(new, skip_special_tokens=True), finish, prompt_tokens, len(new), "space")]


def build_ui(writer: LocalWriter) -> gr.Blocks:
    def run_remember(batches, label, transcript):
        start = time.monotonic()
        example = SESSIONS[label]
        outcome = remember(writer, batches, transcript, session=example["session"], day=example["date"])
        following = LABELS[min(LABELS.index(label) + 1, len(LABELS) - 1)]
        return (
            outcome.batches,
            render_summary(outcome.summary, time.monotonic() - start),
            render_v2_ops(outcome.output),
            render_notes(outcome.after, outcome.before),
            render_history(history(outcome.batches)),
            gr.update(value=following),
        )

    def run_recall(batches, question):
        expected = QUESTIONS.get(question, {}).get("expected")
        hint = f'<div class="sat-answer">The world\'s answer: <b>{expected}</b></div>' if expected else ""
        return recall(batches, question or ""), hint

    def reset():
        return (), "", render_v2_ops(""), render_notes(notes(())), render_history([]), gr.update(value=LABELS[0])

    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.stone,
        neutral_hue=gr.themes.colors.stone,
        radius_size=gr.themes.sizes.radius_sm,
        font=[gr.themes.GoogleFont("Newsreader"), "Georgia", "serif"],
        font_mono=[gr.themes.GoogleFont("Geist Mono"), "ui-monospace", "monospace"],
    )
    css = (HERE / "style.css").read_text(encoding="utf-8")
    with gr.Blocks(title="Satoru", theme=theme, css=css, js=LIGHT_ONLY) as ui:
        gr.HTML(HEADER)
        batches = gr.State(())
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                gr.Markdown(GUIDE)
                with gr.Tab("Remember"):
                    label = gr.Dropdown(LABELS, value=LABELS[0], label="Session", interactive=True)
                    transcript = gr.Textbox(
                        SESSIONS[LABELS[0]]["transcript"], lines=12, max_lines=12, label="Transcript"
                    )
                    label.change(lambda key: SESSIONS[key]["transcript"], label, transcript)
                    remember_button = gr.Button("Remember this session", variant="primary")
                with gr.Tab("Recall"):
                    question = gr.Dropdown(list(QUESTIONS), label="Question", allow_custom_value=True)
                    recall_button = gr.Button("Search the notes", variant="primary")
                    answer = gr.HTML()
                    passages = gr.Textbox(lines=12, max_lines=12, label="What the agent would get back")
                with gr.Tab("History"):
                    gr.Markdown(
                        "Every row the SQLite store holds, oldest first. Nothing is updated or deleted: a change "
                        "appends a row whose hash chains to the row it replaces."
                    )
                    history_view = gr.HTML(render_history([]))
                gr.HTML('<div class="sat-label">What changed</div>')
                summary = gr.HTML()
                gr.HTML('<div class="sat-label">The model\'s operations</div>')
                ops = gr.HTML(render_v2_ops(""))
                reset_button = gr.Button("Start over with empty memory", variant="secondary", size="sm")
            with gr.Column(scale=4):
                gr.HTML('<div class="sat-label">Notes the store renders</div>')
                notes_view = gr.HTML(render_notes(notes(())))
        remember_button.click(
            run_remember, [batches, label, transcript], [batches, summary, ops, notes_view, history_view, label]
        )
        recall_button.click(run_recall, [batches, question], [passages, answer])
        question.select(run_recall, [batches, question], [passages, answer])
        reset_button.click(reset, None, [batches, summary, ops, notes_view, history_view, label])
    return ui


if __name__ == "__main__":
    build_ui(LocalWriter()).queue(default_concurrency_limit=1).launch()
