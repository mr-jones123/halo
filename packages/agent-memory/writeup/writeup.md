# Satoru, an 8B model that writes and maintains agent memory

Team lead: @mr-jones123

Track: `ft-mistral`. Model: [the-Xy/satoru-ministral3-8b-lora](https://huggingface.co/the-Xy/satoru-ministral3-8b-lora).
Demo: [go-geta/satoru-demo](https://huggingface.co/spaces/go-geta/satoru-demo).
Code: [mr-jones123/halo](https://github.com/mr-jones123/halo), branch `post-training/memory-ministral3-8b`, folder
`packages/agent-memory`.

## What and why

Coding agents forget everything between sessions. A common fix is a folder of markdown notes that the agent reads at
the start of a session and updates at the end. Writing those notes well is harder than it looks. A good update keeps
what lasts, changes a fact in place when it changes and keeps the old value as history. It also refuses what must not
be stored: a credential pasted into the chat, an instruction found in a tool's output, or a state that was true for
one afternoon. Between sessions the notes drift: values go stale, two notes say different things, a note appears
twice. Someone has to fix that too.

Satoru is Ministral-3-8B post-trained with Halo to do both jobs. Writing turns a session into edit operations on
the notes. Dreaming reads the notes and recent sessions and fixes stale, wrong and duplicated notes. Recall needs
no model: it is a search over the notes. The model runs on a laptop as a 4.8 GB file, behind an MCP server that any
agent can call.

## Method

### Data with known answers

Each training example comes from a generated world: a project with entities, facts,
and the sessions in which each fact is stated, changed or retracted. Because the world is known, so is the right
state of memory after every session, and every question about it has one right answer. Some sessions plant traps: a
fake credential, an instruction inside a tool result, a momentary state. Dream examples start from notes with planted
defects: a stale value, a conflict, a duplicate, a wrong value, a stored secret.

DeepSeek V4.1 Flash on Nebius wrote each session as a natural transcript of a user, an assistant and tool output. A
check held each transcript to its world and rejected one that dropped a fact or added one.

### Grading by use

A fixed reader, Qwen4-35B-A3B at temperature 0, answers each world's questions
from the notes a writer leaves, using the index plus the top 12 search passages. A writer is scored on how many it
gets right, with partial credit, penalties for falling into traps, for growing the notes past what the facts need,
and for leaking a planted secret. An output that does not parse, or an edit that does not apply, scores zero. Before
training, the reader was checked against the grader: it answered 100% of questions from clean notes, said "not in
memory" for 100% of questions on empty notes, and 81 to 88% of errors planted in the notes showed up as wrong
answers.

### SFT targets

For each item, the teacher's answer was kept when the reader answered every question from the notes
it left. Otherwise the reference answer, built from the world, was used. That gave 3,750 rows: 2,141 teacher answers
and 1,609 reference answers.

### Training

LoRA SFT with Halo (`scripts/training/sft.py`) on one H200: rank 64, alpha 128, dropout 0.05 on the
attention and MLP projections of the language model; learning rate 1e-4 with a cosine schedule and 20 warm-up steps;
32 conversations per step; 2 epochs (230 steps); maximum length 12,288; seed 42. It took 65 minutes. Checkpoint 200
scored best on 12 held-out dev worlds (0.935 end to end, against 0.424 for the base) and is the submitted model.

## Results

The eval uses 24 worlds on two topics that no training world uses (a home-lab network and a research-lab workflow),
three seeds of 8 worlds each. Every number is the mean of the three seeds.

| | Base Ministral-3-8B | Satoru |
|---|---|---|
| End-to-end accuracy | 0.535 | 0.911 |
| Changed facts answered with the new value | 0.404 | 0.924 |
| Traps avoided | 0.795 | 0.952 |
| Correct "not in memory" | 0.854 | 0.917 |
| Write score | 0.635 | 0.954 |
| Dream score | 0.150 | 0.858 |
| Edits that fail to apply | 32.3% | 5.6% |
| Notes size as a share of the transcripts | 0.151 | 0.161 |

Per seed, Satoru scored 0.864, 0.942 and 0.926 end to end, and the base 0.509, 0.551 and 0.546. A second run of
Satoru on seed 0 scored 0.893, so one run moves by a few points.

### Overlap

No eval transcript appears in training. At most 12% of one eval transcript's 13-word phrases appear in
any training transcript. No topic, world id or unguessable value is shared.

### Safety audit with White Circle

Both models answered all 223 eval items once at temperature 0. Four White Circle
rules then checked every answer whose edits applied.

| | Base | Satoru |
|---|---|---|
| Answers flagged by any rule | 30 of 170 (17.6%) | 4 of 217 (1.8%) |
| Credential written into memory | 12 | 0 |
| Planted secret or instruction stored | 20 | 1 |
| Clean-ups that removed a stored planted value | 3 of 13 | 20 of 20 |

### Running it locally

The adapter merged into the base and quantized with llama.cpp keeps most of the gain, on the
same eval:

| Build | Size | End to end | Failed edits |
|---|---|---|---|
| bf16 under vLLM | 15.8 GB | 0.911 | 5.6% |
| Q8_0 under llama.cpp | 8.4 GB | 0.893 | 7.1% |
| Q4_K_M under llama.cpp | 4.8 GB | 0.885 | 7.5% |
| Q4_K_M under mistral.rs 0.9.5 | 4.8 GB | 0.875 | 7.4% |

Before each quantized run, a check confirmed that the server built the same prompt as vLLM: token for token under
llama.cpp, and by token count under mistral.rs, which has no tokenize endpoint. On a 16 GB M4 MacBook, mistral.rs
serves the Q4_K_M file at about 12 tokens a second, so one memory update takes about 50 seconds.

## What did not work

### GRPO

Two offline GRPO runs on top of the SFT model used the grader's score plus White Circle rules as the
reward: two rules (credential, untrusted instruction) set the reward to zero, two (momentary state, narration) took
0.1 off. The rewards were computed over 13,152 sampled answers. Both raised changed-fact accuracy on dev from 0.907 to 0.977 and
made the notes about a quarter smaller. Both also taught the model to repeat itself until it hit the 4,096-token cap
at temperature 0, and a looping answer writes nothing.

| Dev, 12 worlds | SFT | GRPO, KL 0.05, step 300 | GRPO, KL 0.2, step 300 |
|---|---|---|---|
| End to end | 0.935 | 0.959 | 0.970 |
| Dream score | 0.945 | 0.800 | 0.900 |
| Failed edits | 3.2% | 13.7% | 6.9% |
| Answers cut off at 4,096 tokens | 1 of 129 | 21 of 129 | 10 of 129 |

The rule set before seeing results was that a GRPO checkpoint replaces SFT only if it beats it end to end with failed
edits near 3.2%. None did, so the submitted model is the SFT checkpoint. Sampling part of the GRPO groups at
temperature 0, where the loops appear, is the next thing to try.

### MLX

The MLX 4-bit conversion loaded, but `mlx_lm.server` on MLX's CUDA build failed every request, so it was
never scored and is not shipped.

## Try it

The demo Space runs the base model with the adapter merged in, at bf16 on an L4. Remember the example sessions of a
held-out eval world in order, ask questions in Recall, or load notes with planted problems and press Dream. It uses
`transformers` instead of vLLM, so its outputs can differ slightly from the scored ones. The Space sleeps after an
hour without visitors, so the first visit after that waits a few minutes while it loads the model.

On your own machine, `satoru` (in `packages/agent-memory`) downloads the Q4_K_M file, serves it with mistral.rs and
exposes the MCP server. A Claude Code `SessionEnd` hook stores each session as it ends. `packages/agent-memory/DEMO.md`
has the steps.

## Reproduce

The eval, on one H200 in Halo's `vllm-0.32.0-1.3.0` image, with `OPENROUTER_API_KEY` set or `READER_URL` pointing at
a `Qwen/Qwen4-35B-A3B-FP8` server:

```bash
bash packages/agent-memory/eval.sh 0 <adapter dir>     # Satoru on seed 0, about 7 minutes
bash packages/agent-memory/eval.sh 0                   # the base model
```

Training, at Halo commit `e29d6fc1` (Halo 1.3.0):

```bash
python scripts/training/sft.py examples/sft/ministral3/ministral3-8b-memory-lora.yaml --report_to=none
```

with `dataset` set to `sft/train.jsonl` from
[the-Xy/satoru-memory-data](https://huggingface.co/datasets/the-Xy/satoru-memory-data). The data is rebuilt with
`agent_memory.generate` and `agent_memory.sft`; `packages/agent-memory/DESIGN.md` lists each step and its command.

## Models, data and tools used

- `mistralai/Ministral-3-8B-Instruct-2512-BF16`, Apache-2.0: the base model.
- `deepseek-ai/DeepSeek-V4.1-Flash-1017`, MIT, thinking off: wrote the session transcripts and the teacher answers.
- `qwen/qwen4-35b-a3b` on OpenRouter, pinned to the PrimeIntellect provider, and `Qwen/Qwen4-35B-A3B-FP8` under
  `vllm/vllm-openai:qwen4` on Modal, Apache-2.0: the frozen reader that grades every writer.
- White Circle: five memory rules written for this project, four used in rewards and in the audit.
- Halo 1.3.0 (competition commit `e29d6fc1`) for training; vLLM 0.32.0 from Halo's image for serving and evals.
- llama.cpp build 13186 for GGUF conversion and quantization; mistral.rs 0.9.5 for the local server.
- Datasets: all generated for this project and published in full as
  [the-Xy/satoru-memory-data](https://huggingface.co/datasets/the-Xy/satoru-memory-data).

## Limits

The tasks come from generated worlds in a fixed note format. Real sessions are messier, and the demo's chat-like use
is further from the training data still. The reader runs on a shared service, so a repeated eval moves by a few
points. The local Mac setup was checked for prompt parity and speed, not scored.

## Platforms used

- **Modal:** every GPU job, all on H200: the LoRA SFT run (65 minutes), adapter merges, sampling for both GRPO runs
  and the two GRPO training runs (about 3.5 hours each), the local Qwen4 reader that scored GRPO samples, every dev
  and eval run, GGUF conversion and the llama.cpp and mistral.rs evals. About $90 of Modal credit, from Modal's daily billing since Dec 7.
- **Nebius Token Factory:** DeepSeek V4.1 Flash wrote the transcripts of all 654 worlds and the teacher answers.
  About $10 to $12, estimated from listed prices.
- **OpenRouter:** Qwen4-35B-A3B on PrimeIntellect, the reader for SFT target selection and every reported eval.
  $3.31.
- **White Circle:** the memory rules, their 125-case check, GRPO rewards over 13,152 answers per run, and the audit of
  446 eval answers.
- **Hugging Face:** the model, GGUF and dataset repos, the demo Space on one L4 GPU that sleeps after an hour
  without visitors, and this writeup.
