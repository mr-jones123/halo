# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: lovable
- Team lead: @mr-jones123
- Branch of the public fork that holds the final code: optimization/inkling-2-mini

## What changed and why

Four changes make Inkling 2 and Inkling-2-Mini SFT run fewer, larger operations per layer call. The Liger fused linear cross-entropy now takes the head's softcap and vocabulary cut, and Mini uses it by default, so the fp32 logits plane is never built (`halo/model_loading/liger`). The weightless RMSNorm runs on torch's fused `rms_norm`, and the compact relative logits are built contiguous in the attention kernel's layout, which removes a gradient copy per layer call (`halo/models/families/inkling2.py`). The experts' softcapped SwiGLU runs on the fused GLU Triton kernel pair (`halo/kernels/fused_glu.py`). The loss stays inside every check of the reference row, and peak memory falls at every point.

## Result

Geometric mean over the reference row's points: 2404.6 to 2848.3 tokens/s/GPU, gain 1.1845, on one H200, thinkingmachines/Inkling-2-Mini, seed 42, 3 repeats per side, 25 steps. seq 1k at batch 1 is within noise and counted as 1.0. seq 32k does not fit on the base and is not measured.

- seq 1k, batch 1: 1087.0 to 1129.4 tokens/s/GPU
- seq 1k, largest batch that fits (16): 2693.8 to 3294.7 tokens/s/GPU
- seq 2k, batch 1: 2095.3 to 2238.1 tokens/s/GPU
- seq 2k, largest batch that fits (8): 2859.1 to 3563.1 tokens/s/GPU
- seq 4k, batch 1: 2660.0 to 3209.6 tokens/s/GPU
- seq 4k, largest batch that fits (5): 2889.9 to 3603.5 tokens/s/GPU
- seq 8k, batch 1: 2730.2 to 3387.4 tokens/s/GPU
- seq 8k, largest batch that fits (2): 2804.9 to 3478.9 tokens/s/GPU
- seq 16k, batch 1: 2603.1 to 3169.3 tokens/s/GPU
- seq 16k, largest batch that fits (1): 2603.1 to 3169.3 tokens/s/GPU

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

One GPU, measured on H200. About 6 minutes from an empty scratch root and model cache.

## What it builds on

Nothing listed yet.

## Limits

seq 1k at batch 1 is within noise. seq 32k does not fit on the base on an H200. Only one H200 at EP1 was measured; Inkling 2 (Small) and multi-GPU layouts ran tests only. The losses are not bit-identical to the base.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @mr-jones123, 2026-12-04
