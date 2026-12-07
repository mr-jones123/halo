# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Best-use tracks: modal, nebius, openrouter, white-circle
- Team lead: @mr-jones123
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Work in progress. Ministral-3-8B is post-trained with Halo to do two jobs on agent memory, a folder of markdown notes that coding agents reach through an MCP server. Writing turns a session into edits to the notes: keep what lasts, update what changed, skip the rest. Dreaming runs between sessions and fixes wrong or stale notes, merges duplicates and keeps the index small. Training is LoRA SFT, then offline GRPO, and both the rewards and the eval score the notes by what a fixed reader model can answer from them.

## Result

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mr-jones123, 2026-12-04
