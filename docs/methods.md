# Methods

Four changes, all under `halo/`, stacked in this order. Each row of the first table is one `compare.py` run against the
base commit at batch 1, 3 repeats per side, on one H200.

| Head commit | Holds | 8k tokens/s, base to head | 8k speedup | 8k peak GiB | 1k |
|---|---|---|---|---|---|
| `281a4a0b` | method 1 | 2,740.0 to 2,754.5 | 1.000 (within noise) | 84.2 to 72.4 | within noise |
| `bc5336f7` | methods 1 to 3 | 2,746.5 to 3,028.7 | 1.103 | 84.2 to 72.4 | within noise |
| `3ee87b79` | methods 1 to 4 | 2,759.3 to 3,422.7 | 1.240 | 84.2 to 70.5 | within noise |

Methods 2 and 3 were only measured together.

## 1. Fused output head

**Before.** Inkling 2's head softcaps its logits and cuts the padded vocabulary columns. The Liger fused-loss forward
refused both, so the row built the `[tokens, 200058]` logits plane, upcast it to fp32, applied `tanh`, and ran the
cross-entropy over it.

**After.** `_fused_causal_lm_loss` hands `LigerForCausalLMLoss` the head's kept rows and the softcap
(`final_logit_softcapping`), so the kernel computes the same loss in row chunks. The Inkling 2 specs name the CausalLM
and the composite class, since the row loads `Inkling2LoopForConditionalGeneration`; Mini turns the fused loss on by
default, Inkling 2 keeps it opt-in. An `lm_head` bias and a PEFT adapter on `lm_head` are refused.

**Files.** `halo/model_loading/liger/cross_entropy.py`, `halo/model_loading/liger/family_specs.py`,
`halo/models/head_transform.py`.

**Result.** Peak memory at 8k falls by 11.8 GiB with identical losses. No speed change: the head is 3.1% of the step and
the fused kernel still does the matmul.

## 2. Weightless RMSNorm on one kernel

**Before.** `Inkling2UnweightedRMSNorm` and Mini's copy ran a cast to fp32, a square, a mean, an `rsqrt`, a multiply and
a cast back, each recording its own backward node, about 695 times a step.

**After.** `_unweighted_rms_norm_forward` calls `F.rms_norm` on the fp32 input and casts back. It is patched in the
family module, not listed on the Liger spec: the spec's norm path reads a `weight` these classes do not have.

**File.** `halo/models/families/inkling2.py`.

| Shape, dtype | Before | After | Max difference |
|---|---|---|---|
| `[1, 8192, 2304]` fp32 | 0.546 ms | 0.262 ms | 1.4e-6 |
| `[1, 8192, 5, 2304]` fp32 | 2.402 ms | 0.991 ms | 1.4e-6 |
| `[1, 8192, 2304]` bf16 | 0.812 ms | 0.419 ms | one bf16 step |
| `[1, 8192, 24, 16]` bf16 | 0.323 ms | 0.333 ms | one bf16 step |

Forward plus backward per call. The result is not bit-identical, so the losses move in the fourth digit and are held by
the kit's bands, not by equality.

## 3. Relative logits in the kernel's layout

**Before.** The compact relative logits were `(relative_states @ proj).transpose(1, 2)`, a transposed view. The
attention kernel returns their gradient contiguous in `[batch, heads, q_len, rel_extent]`, so the backward copied all of
it into the matmul's layout on every layer call.

**After.** `relative_states.transpose(1, 2) @ proj`: the small input is transposed, and the logits are contiguous in the
kernel's layout. The kernel's padding and its warm-up call use the same layout, since the compiled graph guards on
strides.

**Files.** `halo/models/families/inkling2.py`, `halo/models/attention/inkling2_relative_flex.py`.

**Microbenchmark.** 2.324 ms to 1.390 ms per call, bit-equal values, transient memory 768 MiB to 390 MiB.

## 4. Softcapped SwiGLU on the fused GLU kernel

**Before.** The expert combine ran upstream's `Inkling2SoftcappedSwiGLU`: both halves of the
`[tokens x top_k, width]` projection upcast to fp32, then `tanh`, `sigmoid`, multiplies and divides as separate kernels
(5.08 ms and 2.7 GiB of transients per call at 8k, forward plus backward).

**After.** Halo's fused GLU Triton kernel pair gains a softcapped mode,
`softcap(gate) * sigmoid(gate) * softcap(up)`, which reads the packed `[gate | up]` projection in place and writes its
gradient as one buffer. `resolve_softcapped_glu_mul` refuses a module that does not compute that expression bit for bit
over a probe grid. The EP layer's existing warm-up compiles it at load; CPU runs and `HALO_FUSED_GLU=0` take the eager
form.

**Files.** `halo/kernels/fused_glu.py`, `halo/distributed/expert_parallel/families/inkling2.py`.

**Result.** Measured on top of methods 1 to 3 (`bc5336f7` against `42f33ade`): 3,026.2 to 3,394.6 tokens/s at 8k, 1.122,
peak 72.4 to 70.5 GiB.

## Loss against base, all four methods

| Point | Base step-1 loss | Head step-1 loss | Base mean loss | Head mean loss |
|---|---|---|---|---|
| seq 1k, batch 1 | 1.27436 | 1.27383 | 0.79657 | 0.79563 |
| seq 8k, batch 1 | 1.07912 | 1.07934 | 0.85094 | 0.85105 |

Every head repeat gave the same losses as the other head repeats.


## Full row

`compare.py run` over the whole row in one container, base `85b2d556` against `e52d326f` (methods 1 to 4), 3 repeats
per side, one H200. The largest batch is the largest the base fits. The kit's record is
[`result.json`](results/inkling2-mini-sft-lora-1gpu/result.json), its printed block
[`report.txt`](results/inkling2-mini-sft-lora-1gpu/report.txt). The 57 launch logs are in
[`launch-logs.tar.gz`](results/inkling2-mini-sft-lora-1gpu/launch-logs.tar.gz).

| Point | Base tokens/s | Head tokens/s | Kit's speedup | Noise margin | Base peak GiB | Head peak GiB |
|---|---|---|---|---|---|---|
| seq 1k, batch 1 | 1,087.0 | 1,129.4 | 1.000 (within noise) | 26.5% | 53.6 | 51.9 |
| seq 1k, batch 16 | 2,693.8 | 3,294.7 | 1.223 | 1.0% | 119.2 | 91.8 |
| seq 2k, batch 1 | 2,095.3 | 2,238.1 | 1.068 | 2.5% | 58.0 | 54.6 |
| seq 2k, batch 8 | 2,859.1 | 3,563.1 | 1.246 | 1.0% | 119.2 | 91.8 |
| seq 4k, batch 1 | 2,660.0 | 3,209.6 | 1.207 | 1.0% | 66.7 | 59.9 |
| seq 4k, batch 5 | 2,889.9 | 3,603.5 | 1.247 | 1.0% | 136.6 | 102.4 |
| seq 8k, batch 1 | 2,730.2 | 3,387.4 | 1.241 | 1.0% | 84.2 | 70.5 |
| seq 8k, batch 2 | 2,804.9 | 3,478.9 | 1.240 | 1.0% | 119.2 | 91.8 |
| seq 16k, batch 1 | 2,603.1 | 3,169.3 | 1.218 | 1.0% | 119.2 | 91.8 |

Gain: 1.184 (+18.4%), the geometric mean over the 9 points both sides fit, 8 of them outside noise. Every check (finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean) passed on every repeat. seq 32k does not fit on the base at batch 1; the head fits it at 134.2 GiB and 2,668.9 tokens/s, which is not counted.

## Two points on a B300

The same comparison on one `NVIDIA B300` in Halo's Blackwell image, base `85b2d556` against `7bb88a82`, 3 repeats per
side. It is supporting evidence, not part of the H200 result; the kit's record is
[`result.json`](results/b300-quick/result.json).

| Point | Base tokens/s | Head tokens/s | Kit's speedup | Noise margin | Base peak GiB | Head peak GiB |
|---|---|---|---|---|---|---|
| seq 8k, batch 1 | 3,909.0 | 4,853.5 | 1.242 | 1.0% | 84.2 | 70.5 |
| seq 32k, batch 1 | 3,223.8 | 3,818.2 | 1.184 | 1.0% | 189.0 | 134.2 |

Every check passed at both points. The base fits seq 32k on this card, which it does not on an H200.

## Tests

| Test | Result at `3ee87b79` |
|---|---|
| CPU: `tests/cpu/kernels`, the fused GLU activation gates, the Inkling 2 model tests | 631 passed, 15 skipped |
| GPU: `tests/gpu/kernels/test_fused_glu.py` | 42 of 42 checks |
| GPU: `tests/gpu/models/test_inkling2_relative_flex.py` | 7 of 7 checks |
| CPU: the Liger tests of method 1, at `281a4a0b` | pass; see [Methodology](methodology.md#tests-on-modal) for the 52 that fail at base too |

## Not covered

- seq 32k, which does not fit on the base.
- Inkling 2 (Small): methods 2 to 4 patch its classes too, and only its CPU and kernel tests ran.
- Multi-GPU layouts.
