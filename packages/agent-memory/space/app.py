"""The Satoru Space: Ministral-3-8B post-trained with Halo to write and maintain agent memory, run on this Space's
GPU. A visitor's notes live in their browser session only."""

import json
import time
from pathlib import Path

import gradio as gr
import torch
from demo import EMPTY_STORE, dream, remember
from peft import PeftModel
from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

from agent_memory.chat import Reply
from agent_memory.store import reader_context

BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
ADAPTER = "the-Xy/satoru-ministral3-8b-lora"
EXAMPLES = json.loads((Path(__file__).parent / "examples.json").read_text(encoding="utf-8"))
SESSIONS = {f"Session {s['session']} ({s['date']})": s for s in EXAMPLES["sessions"]}
QUESTIONS = {q["text"]: q for q in EXAMPLES["questions"]}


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


def render_notes(store: dict[str, str]) -> str:
    return "\n\n".join(f"**{path}**\n```markdown\n{text.rstrip()}\n```" for path, text in sorted(store.items()))


def build_ui(writer: LocalWriter) -> gr.Blocks:
    def run_remember(store, label, transcript):
        start = time.monotonic()
        example = SESSIONS[label]
        outcome = remember(writer, store, transcript, session=example["session"], day=example["date"])
        took = f"{outcome.summary}\n\n({time.monotonic() - start:.0f} s)"
        return outcome.store, took, outcome.output, render_notes(outcome.store)

    def load_planted():
        planted = dict(EXAMPLES["dream"]["store"])
        problems = ", ".join(EXAMPLES["dream"]["defects"])
        return planted, f"Loaded notes with planted problems: {problems}.", render_notes(planted)

    def run_dream(store):
        start = time.monotonic()
        d = EXAMPLES["dream"]
        outcome = dream(writer, store, d["transcripts"], sessions=tuple(d["sessions"]), dates=tuple(d["dates"]))
        took = f"{outcome.summary}\n\n({time.monotonic() - start:.0f} s)"
        return outcome.store, took, outcome.output, render_notes(outcome.store)

    def run_recall(store, question):
        expected = QUESTIONS.get(question, {}).get("expected")
        hint = f"Answer the world holds: **{expected}**" if expected else ""
        return reader_context(store, question), hint

    def reset():
        return dict(EMPTY_STORE), render_notes(EMPTY_STORE)

    with gr.Blocks(title="Satoru") as ui:
        gr.Markdown(
            "# Satoru: a small model that writes and maintains agent memory\n"
            "Ministral-3-8B post-trained with [Halo](https://github.com/whitecircle/halo) for the White Circle Halo "
            "Competition. Memory is a folder of markdown notes. **Remember** turns a session into edits, **Recall** "
            "searches the notes with no model call, **Dream** fixes stale, wrong and duplicated notes. The sessions "
            "come from the held-out eval worlds; every value in them is synthetic. A model call takes under a minute."
        )
        store = gr.State(dict(EMPTY_STORE))
        with gr.Row():
            with gr.Column(scale=3):
                with gr.Tab("1. Remember"):
                    label = gr.Dropdown(list(SESSIONS), value=next(iter(SESSIONS)), label="Example session")
                    transcript = gr.Textbox(next(iter(SESSIONS.values()))["transcript"], lines=14, label="Transcript")
                    label.change(lambda key: SESSIONS[key]["transcript"], label, transcript)
                    remember_button = gr.Button("Remember this session", variant="primary")
                with gr.Tab("2. Recall"):
                    question = gr.Dropdown(list(QUESTIONS), label="Question", allow_custom_value=True)
                    recall_button = gr.Button("Search the notes", variant="primary")
                    expected = gr.Markdown()
                    passages = gr.Textbox(lines=14, label="What recall returns")
                with gr.Tab("3. Dream"):
                    planted_button = gr.Button("Load notes with planted problems")
                    dream_button = gr.Button("Dream over the notes", variant="primary")
                summary = gr.Textbox(label="What changed", lines=6)
                output = gr.Code(label="The model's edit operations", language="json")
                reset_button = gr.Button("Start over with empty notes")
            with gr.Column(scale=2):
                notes = gr.Markdown(render_notes(EMPTY_STORE), label="Notes")
        remember_button.click(run_remember, [store, label, transcript], [store, summary, output, notes])
        recall_button.click(run_recall, [store, question], [passages, expected])
        planted_button.click(load_planted, None, [store, summary, notes])
        dream_button.click(run_dream, [store], [store, summary, output, notes])
        reset_button.click(reset, None, [store, notes])
    return ui


if __name__ == "__main__":
    build_ui(LocalWriter()).queue(default_concurrency_limit=1).launch()
