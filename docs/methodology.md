# Methodology

## The row

`inkling2-mini-sft-lora-1gpu` trains `thinkingmachines/Inkling-2-Mini` (pinned revision) with LoRA r16 on the text
tower's attention, frozen bf16 experts, reentrant gradient checkpointing, batch 1 or the largest batch that fits, on
one GPU. Its config is `scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml`. Neither the config nor
any file under `scripts/benchmarks/reference/` is edited: the kit prints no result block when one differs from the base.

Data is `HuggingFaceH4/ultrachat_200k`, split `train_sft`, tokenized by the base commit and cut to exactly the
sequence length. Only assistant turns carry labels (`train_on_completions_only: true`): 76.6% of tokens at 8k and 72.1%
at 1k.

## The comparison

`scripts/benchmarks/reference/compare.py run <row> --base <commit> --repeats 3 --points <seq>x<batch>,...` exports the
base commit to a tree of its own, then launches base and head in turn, with one discarded warm-up launch per side. A
launch is a model load and 25 optimizer steps; throughput counts steps 6 to 25. Per point the kit judges:

- **Speed.** The head's median tokens per second against the base's, against that point's noise margin. Inside the
  margin the speedup is reported as 1.000.
- **Loss.** The first loss within a band around the base's, each later step within a band, and the mean of steps 2 on.
  Losses do not have to be bit-identical.
- **Memory.** A point the base fits and the head does not fails the row.
- **Data.** Both sides must train the same rows in the same order.

## Noise floor

Base against base, same command, checkout at the base commit:

| Point | Side A tokens/s | Side B tokens/s | Kit's noise margin | Peak GiB |
|---|---|---|---|---|
| seq 1k, batch 1 | 914.3 | 946.7 | 5.1% | 53.6 |
| seq 8k, batch 1 | 2,733.4 | 2,727.6 | 1.0% | 84.2 |

Identical code gave identical losses on every launch. The margin is recomputed in every run from that run's repeats: at
1k it has ranged from 4.3% to 32.9% across our runs, at 8k from 1.0% to 3.2%. A 1k result needs a large gain to count.

## Where it ran

`tools/modal_run.py` runs the kit on one Modal H200 in `public.ecr.aws/whitecircle/halo:hopper`.

- The image holds its own Halo at `/workspace`. The runner mounts a git bundle of the checkout, clones `--ref`
  (default `HEAD`) to `/repo` and runs there, so only committed code is measured. Every job prints the commit it cloned.
- It refuses a GPU that is not an H200 or a driver below R580.
- `REF_BASE` is set to the base commit; the Hugging Face cache and every `--out` live on Modal volumes.
- Long runs use `modal run --detach`: a dropped local connection otherwise stops the app.

```bash
modal run --detach tools/modal_run.py --cmd "run inkling2-mini-sft-lora-1gpu --base 85b2d5569cf6 --repeats 3 --points 1024x1,8192x1 --out /vol/results/<name>"
```

## Order of work for one idea

1. **Share of the step.** Read it off the profile. An idea cannot gain more than `1 / (1 - share)`.
2. **Microbenchmark the operation alone**, forward and backward, at the 8k shapes, with the difference from the
   current result and the transient memory.
3. **Tests.** CPU tests for the function against upstream's, then the GPU test of any kernel touched.
4. **The kit at 1k and 8k, batch 1**, against base.
5. **The full row**, once.

## Tests on Modal

52 CPU tests fail on Modal at the base commit and at the head alike: the sandbox's ephemeral port range starts at
16000, which the two-rank gloo tests refuse, and `/proc/self/clear_refs` is missing. They include the 10 two-rank cases
of `tests/cpu/parallelism/test_cp_fused_head_loss.py`, so the CP fused-head path is not verified for these changes.
