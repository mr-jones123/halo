---
title: Satoru
emoji: 🗂️
colorFrom: gray
colorTo: blue
sdk: gradio
sdk_version: 5.50.0
python_version: "3.12"
app_file: app.py
suggested_hardware: l4x1
license: apache-2.0
short_description: A small model that writes and maintains agent memory
models:
- mistralai/Ministral-3-8B-Instruct-2512-BF16
- the-Xy/satoru-ministral3-8b-lora
datasets:
- the-Xy/satoru-memory-data
tags:
- agent-memory
- halo
- white-circle-halo-competition
---

# Satoru demo

Made for the **White Circle Halo Competition** (`ft-mistral` track). Ministral-3-8B with the
[Satoru LoRA](https://huggingface.co/the-Xy/satoru-ministral3-8b-lora) merged in, run with `transformers` at bf16
on this Space's GPU, decoding greedily as the eval does. The measured runs used vLLM, so an output here can differ
slightly from the one the eval scored.

The code is `packages/agent-memory/space` in the submission; `agent_memory/` is a copy of the package next to it.
