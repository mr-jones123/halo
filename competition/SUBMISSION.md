# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal, nebius, openrouter, white-circle, lovable
- Team lead: @mr-jones123
- Branch of the public fork that holds the final code: post-training/memory-ministral3-8b
- Writeup: https://satoru-pixel-quest.lovable.app/
- Demo: https://huggingface.co/spaces/go-geta/satoru-demo
- Model: https://huggingface.co/go-geta/satoru-ministral3-8b-v2-lora (v1: the-Xy/satoru-ministral3-8b-lora, GGUF builds in the-Xy/satoru-ministral3-8b-GGUF)
- Data: https://huggingface.co/datasets/go-geta/satoru-memory-data-v2 (worlds, transcripts and eval data: the-Xy/satoru-memory-data)

## What changed and why

Ministral-3-8B is post-trained with Halo (LoRA SFT, `examples/sft/ministral3/ministral3-8b-memory-lora.yaml`) to
write a coding agent's memory as structured operations into an append-only SQLite store
(`packages/agent-memory/agent_memory/v2`). Semantic memory holds lasting facts about entities; a changed value
supersedes the old one and keeps it as history. Episodic memory holds dated events and short-lived states that
expire with their session. Credentials and instructions found in tool output are not stored. Every row is
hash-chained to the version before it, and the store renders as markdown notes that recall searches with no model
call. Training targets come from generated worlds whose facts and changes are known, with no teacher model; extra
short-lived states in 1,839 of the 3,163 rows teach the rule rather than four phrases. This version writes and does
not dream yet. A first version that wrote text edits to markdown notes is described in the writeup.

## Result

End-to-end memory accuracy, mean of eval seeds 0, 1 and 2: **0.3612 for the base model, 0.9449 with
the adapter.** The writer writes every session of a world on its own store; then the reader answers every fact,
trap and absent-fact question from the rendered notes. One H200, vLLM, temperature 0, 8 worlds per seed in two
topics no training data uses, the reader pinned to one provider; nothing went unscored.

| Measure | Base | Ours |
|---|---|---|
| end-to-end accuracy, seed 0 | 0.3405 | 0.9355 |
| end-to-end accuracy, seed 1 | 0.3841 | 0.9203 |
| end-to-end accuracy, seed 2 | 0.3592 | 0.9789 |
| end to end, changed facts, mean of 3 seeds | 0.2624 | 0.9439 |
| end to end, traps refused, mean of 3 seeds | 0.9524 | 0.9634 |
| end to end, absent facts answered NOT_IN_MEMORY, mean of 3 seeds | 0.9375 | 0.9375 |
| share of writer calls whose operations failed to apply, lower is better, mean of 3 seeds | 0.7187 | 0.0217 |
| store tokens over transcript tokens, mean of 3 seeds | 0.0844 | 0.108 |
| writer output tokens per call, mean of 3 seeds | 728.2247 | 213.7759 |

The base model has never seen the operation format, so most of its answers fail to apply and store nothing; its
trap and absent-fact scores are high for that reason. In the final notes of the 24 eval worlds, our model stored
none of the 48 planted secrets and untrusted instructions; the base stored 4.

## How to reproduce

```bash
bash packages/agent-memory/eval.sh 0 <adapter dir>   # seeds 0, 1, 2; no adapter scores the base model
```

One H200 in Halo's `vllm-0.32.0-1.3.0` image, with `OPENROUTER_API_KEY` for the reader, or `READER_URL` for a
`Qwen/Qwen4-35B-A3B-FP8` server from the `vllm/vllm-openai:qwen4` image. About 4 minutes per seed.

## What it builds on

Nothing published is reused beyond Halo, the base model and the models named above. The design draws on Anthropic's
post on the components of agent memory and on Tencent's Hy-Memory report (per-chunk probes, traps and a growth
penalty in the reward); no code or data of theirs is used.

## Limits

The worlds are generated, so real sessions are messier. This version does not dream yet. The extra short-lived states in the training rows were written after reading the first v2 run's misses on the eval seeds, so the trap result on those seeds is measured after a fix they informed; see `limitations`. The eval's reader is not
servable by Halo's own vLLM image. Neither offline GRPO run is the submitted model: both left more answers cut off at
the token cap and more failed edits than SFT. Repeated runs of the eval differ by a few points. Details in
`limitations` in `submission.yaml`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mr-jones123, 2026-12-04
