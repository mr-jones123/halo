# Summary

The `opt-inkling` entry in one page, as of Dec 6, 2026. Details: [Methods](methods.md),
[Methodology](methodology.md), [Profile of one step](research/step-profile.md),
[What did not work](research/negative-results.md), [Related work](research/related-work.md).

## The answer

Yes. On the reference row `inkling2-mini-sft-lora-1gpu`, one H200, Halo trains Inkling-2-Mini **18.4% faster** by the
organizers' own benchmark (gain 1.184, the geometric mean over 9 points), with every loss and data check passing and
lower peak memory at every point. 8 of the 9 points are outside noise.

Base `85b2d556` against `e52d326f`, 3 repeats per side, one `compare.py run` over the whole row:

| Point | Base tokens/s | Ours tokens/s | Kit's speedup | Base peak GiB | Our peak GiB |
|---|---|---|---|---|---|
| seq 1k, batch 1 | 1,087.0 | 1,129.4 | 1.000 (within noise) | 53.6 | 51.9 |
| seq 1k, batch 16 | 2,693.8 | 3,294.7 | 1.223 | 119.2 | 91.8 |
| seq 2k, batch 1 | 2,095.3 | 2,238.1 | 1.068 | 58.0 | 54.6 |
| seq 2k, batch 8 | 2,859.1 | 3,563.1 | 1.246 | 119.2 | 91.8 |
| seq 4k, batch 1 | 2,660.0 | 3,209.6 | 1.207 | 66.7 | 59.9 |
| seq 4k, batch 5 | 2,889.9 | 3,603.5 | 1.247 | 136.6 | 102.4 |
| seq 8k, batch 1 | 2,730.2 | 3,387.4 | 1.241 | 84.2 | 70.5 |
| seq 8k, batch 2 | 2,804.9 | 3,478.9 | 1.240 | 119.2 | 91.8 |
| seq 16k, batch 1 | 2,603.1 | 3,169.3 | 1.218 | 119.2 | 91.8 |

- The gain is 22 to 25% wherever the GPU is kept busy.
- seq 1k at batch 1 is within noise, and seq 2k at batch 1 gains 6.8%. Short rows at batch 1 are limited by the host.
- seq 32k does not fit on the base. Ours fits it at 134.2 GiB, which the kit does not count.
- The losses are close to the base's but not bit-identical: the fused norm and the fused SwiGLU round differently.

## What we changed

| # | Method | Where | What it did |
|---|---|---|---|
| 1 | Fused output head | `halo/model_loading/liger/` | Removed the logits table: 11.8 GiB less at 8k, identical losses, no speed change by itself |
| 2 | Weightless RMSNorm as one operation | `halo/models/families/inkling2.py` | Six small fp32 operations became one, about 695 times a step |
| 3 | Relative logits in the attention kernel's layout | `inkling2.py`, `inkling2_relative_flex.py` | Removed a full gradient copy per layer call, bit-equal |
| 4 | Softcapped SwiGLU on the fused GLU kernel | `halo/kernels/fused_glu.py` | The experts' activation became one Triton kernel per direction |

They are stacked on one branch and were measured together across the row. The only per-method view is at 8k, batch 1:

| Code measured | 8k, batch 1, against base |
|---|---|
| Method 1 | within noise |
| Methods 1 to 3 | 1.103 |
| Methods 1 to 4 | 1.240 |

Methods 2 and 3 were only measured as a pair.

## Findings

1. **The first idea gave no speed.** The output head is 3.1% of a step, and the fused kernel still runs its matmul.
   It was worth keeping for memory only.
2. **The time is spread out.** At 8k a step is 27% a no-gradient forward (gradient checkpointing), 24% the same
   forward again, and 49% backward. No single kernel is above 12%.
3. **The wins came from fewer operations, not faster kernels.** Each of methods 2 to 4 replaced several small fp32
   operations with one, in code that runs hundreds of times a step.
4. **Short rows are a different problem.** At 1k about half the step is host time, so kernel work barely shows.
5. **A microbenchmark of the operation alone is a cheap filter.** It dropped the residual-mix rewrite before any model
   run: slower with four queries and three to six times the transient memory.

## What did not work or was not tried

- Dropped: the residual mix as a multiply and a sum; gathering only labeled rows before the head.
- Not tried: relaxing gradient checkpointing (the row's config may not be edited), FlexAttention kernel options, the
  two-phase block residual from the Attention Residuals paper, fused short convolutions, anything aimed at 1k.

## How far the evidence goes

- Measured: one H200, EP1, the kit's row, 3 repeats. The reproduce command ran from a fresh clone on both commits,
  warm and with an empty cache (about 6 minutes), with matching batch digests.
- Tests at the code's last change: CPU 631 passed, GPU kernel test 42 of 42 checks, GPU attention test 7 of 7.
- Also measured: two points on one B300 in the Blackwell image, 1.242 at 8k and 1.184 at 32k, batch 1
  ([Methods](methods.md#two-points-on-a-b300)).
- Not verified: the ten two-rank CP fused-head tests, which cannot run on Modal; Inkling 2 (Small) beyond tests;
  multi-GPU layouts; any single method alone across the row.

## Still to do before the cutoff (Dec 10, 11:59 PM CET)

- Create the public fork and push the final code to it.
- Publish the writeup and put its address in the manifest.
- Attach trajectories with secrets removed, if wanted.
- Set `final_review: true` in the final commit.
