# Optimization research notes

Working notes for the `opt-inkling` entry: making Halo train the reference row `inkling2-mini-sft-lora-1gpu` faster on
one H200 with the same loss and no higher peak memory. Base commit: `85b2d5569cf63d621ebe72243f0675e353854675`.

| Page | What it holds |
|---|---|
| [Methodology](methodology.md) | How every number here was measured, and what the kit accepts as a speedup |
| [Profile of one step](research/step-profile.md) | Where a training step's time goes at 8k and at 1k |
| [Methods](methods.md) | Each change: mechanism, files, microbenchmark, measured result |
| [What did not work](research/negative-results.md) | Ideas dropped, with the measurement that dropped them, and ideas not yet tested |
| [Related work](research/related-work.md) | The papers behind the model and the methods, and one untested lead from them |

## Status on Dec 5, 2026

Base against commit `3ee87b79`, 3 repeats per side, one H200. Only two of the row's twelve points are measured.

| Point | Base tokens/s | Head tokens/s | Kit's speedup | Noise margin | Base peak GiB | Head peak GiB | Loss checks |
|---|---|---|---|---|---|---|---|
| seq 1k, batch 1 | 1,129.7 | 1,130.9 | 1.000 (within noise) | 6.3% | 53.6 | 51.9 | pass |
| seq 8k, batch 1 | 2,759.3 | 3,422.7 | 1.240 | 1.1% | 84.2 | 70.5 | pass |

Every other point has launches saved and a preliminary ratio between 1.02 and 1.25 ([Methods](methods.md#full-row-preliminary)); the kit's result block for the whole row is not produced yet.
