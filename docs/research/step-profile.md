# Profile of one step

One optimizer step of the row's own config on the base commit, `torch.profiler` with one warm-up step, one H200. The
profiler adds host overhead, so read the shares, not the wall time.

## 8k tokens, batch 1

3,128 ms wall, 2,925 ms of GPU kernel time: the GPU is busy 93% of the step.

| Phase | GPU time | Share |
|---|---|---|
| First forward, without gradients (reentrant checkpointing) | 797 ms | 27.3% |
| Recompute forward, with gradients | 697 ms | 23.8% |
| Backward | 1,423 ms | 48.6% |

Each of the 48 layer calls (24 layers, layers 6 to 17 run three times) runs twice, once in each forward.

One forward pass by component:

| Component | GPU time |
|---|---|
| Sliding attention | 182 ms |
| Full attention | 81 ms |
| Block attention residual | 94 ms |
| Message gates | 81 ms |
| Expert grouped matmul | 87 ms |
| Short convolutions | 42 ms |

The backward by autograd node:

| Node | GPU time | Share of step |
|---|---|---|
| FlexAttention compiled backward | 370.5 ms | 12.7% |
| `MulBackward0` (fp32 multiplies) | 221.3 ms | 7.6% |
| `BmmBackward0` | 110.5 ms | 3.8% |
| `PowBackward0` | 108.8 ms | 3.7% |
| `MmBackward0` | 98.4 ms | 3.4% |
| `ToCopyBackward0` (bf16 and fp32 casts) | 97.6 ms | 3.3% |
| Expert grouped matmul backward | 87.6 ms | 3.0% |

The output head (matmul to 200,058 columns, fp32 upcast, softcap, cross-entropy, forward and backward) is 91.4 ms,
3.1% of the step; 56.0 ms of it is the matmul.

## 1k tokens, batch 1

469 ms of GPU kernel time in a profiled step of 2,561 ms. An unprofiled 1k step takes about 1 s, so about half of it is
host time: Python and operator dispatch across 48 layer calls, each run twice. At 1k a faster kernel changes little;
fewer operations do.

## What the profile says

- No single kernel dominates. The largest, the FlexAttention backward, is 11.4%.
- About 15% of the step is small fp32 operations and casts in the backward (`MulBackward0`, `PowBackward0`,
  `ToCopyBackward0`), spread over modules that run several small operations where one would do.
- The first forward is the largest repeated block, and the row's config sets it.

## Limits

- One step per length, one profile each.
- Backward time is attributed to autograd nodes, not to modules: the link from a backward node to the module that
  recorded it did not survive the checkpoint's reentrant backward.
- The per-function CPU table summed inclusive time over nested calls and is not usable; no CPU ranking is drawn from it.
