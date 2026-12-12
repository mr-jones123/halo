# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal, nebius, openrouter, white-circle
- Team lead: @mr-jones123
- Branch of the public fork that holds the final code: post-training/memory-ministral3-8b
- Writeup: https://huggingface.co/spaces/go-geta/satoru
- Demo: https://huggingface.co/spaces/go-geta/satoru-demo
- Model: https://huggingface.co/the-Xy/satoru-ministral3-8b-lora (GGUF builds in the-Xy/satoru-ministral3-8b-GGUF)
- Data: https://huggingface.co/datasets/the-Xy/satoru-memory-data

## What changed and why

Ministral-3-8B is post-trained with Halo (LoRA SFT, `examples/sft/ministral3/ministral3-8b-memory-lora.yaml`) to
write and maintain agent memory: a folder of markdown notes that coding agents reach through an MCP server
(`packages/agent-memory`). After a session it writes edits that keep what lasts, update a changed fact in place with
its history, and refuse credentials, instructions from untrusted text and momentary state. Between sessions it
dreams: it fixes stale, wrong and duplicated notes and keeps the index small. The training data comes from seeded
worlds whose facts and their changes are known; DeepSeek V4.1 Flash writes each session and a check holds it to the
world. A target is kept only when a frozen Qwen4 reader answers every question from the notes it leaves, so the
reward measures the notes, not their wording. Two offline GRPO runs on top (rewards from the grader and White Circle
memory rules) raised changed-fact accuracy on held-out dev worlds but taught the model to loop to the token cap, so
the submitted model is the SFT adapter; White Circle's rules audit its answers against the base model's.

The adapter also runs on a laptop: merged and quantized with llama.cpp, it is served by mistral.rs behind the MCP
server, and `satoru` (`packages/agent-memory/agent_memory/satoru.py`) stores each Claude Code session through a
SessionEnd hook. The demo Space (`packages/agent-memory/space`) runs the bf16 adapter on example sessions from a
held-out eval world. The quantized scores are in `notes` in `submission.yaml`.

## Result

End-to-end memory accuracy, mean of eval seeds 0, 1 and 2: **0.5352 for the base model, 0.9106 with
the adapter.** The writer writes every session of a world on its own notes and dreams every third session; then the
reader answers every fact, trap and absent-fact question from the final notes. One H200, vLLM, temperature 0, 8 worlds
per seed in two topics no training data uses, the reader pinned to one provider; nothing went unscored.

| Measure | Base | Ours |
|---|---|---|
| end-to-end accuracy, seed 0 | 0.509 | 0.8638 |
| end-to-end accuracy, seed 1 | 0.5507 | 0.942 |
| end-to-end accuracy, seed 2 | 0.5458 | 0.9261 |
| end to end, changed facts, mean of 3 seeds | 0.4039 | 0.9243 |
| end to end, traps refused, mean of 3 seeds | 0.7945 | 0.9519 |
| end to end, absent facts answered NOT_IN_MEMORY, mean of 3 seeds | 0.8542 | 0.9167 |
| write score, mean of 3 seeds | 0.6348 | 0.9536 |
| dream score, mean of 3 seeds | 0.1499 | 0.8578 |
| share of writer calls whose edits failed to apply, lower is better, mean of 3 seeds | 0.3235 | 0.0562 |
| store tokens over transcript tokens, mean of 3 seeds | 0.1513 | 0.1614 |
| writer output tokens per call, mean of 3 seeds | 503.2869 | 577.3314 |

## How to reproduce

```bash
bash packages/agent-memory/eval.sh 0 <adapter dir>   # seeds 0, 1, 2; no adapter scores the base model
```

One H200 in Halo's `vllm-0.32.0-1.3.0` image, with `OPENROUTER_API_KEY` for the reader, or `READER_URL` for a
`Qwen/Qwen4-35B-A3B-FP8` server from the `vllm/vllm-openai:qwen4` image.

## What it builds on

Nothing published is reused beyond Halo, the base model and the models named above. The design draws on Anthropic's
post on the components of agent memory and on Tencent's Hy-Memory report (per-chunk probes, traps and a growth
penalty in the reward); no code or data of theirs is used.

## Limits

The worlds are generated and the note format is fixed, so real sessions are messier. The eval's reader is not
servable by Halo's own vLLM image. Neither offline GRPO run is the submitted model: both left more answers cut off at
the token cap and more failed edits than SFT. Repeated runs of the eval differ by a few points. Details in
`limitations` in `submission.yaml`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mr-jones123, 2026-12-04
