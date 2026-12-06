# Optimization research notes

Working notes for the `opt-inkling` entry: making Halo train the reference row `inkling2-mini-sft-lora-1gpu` faster on
one H200 with the same loss and no higher peak memory. Base commit: `85b2d5569cf63d621ebe72243f0675e353854675`.

| Page | What it holds |
|---|---|
| [Summary](summary.md) | The result, the four changes and the findings on one page |
| [Methodology](methodology.md) | How every number here was measured, and what the kit accepts as a speedup |
| [Profile of one step](research/step-profile.md) | Where a training step's time goes at 8k and at 1k |
| [Methods](methods.md) | Each change: mechanism, files, microbenchmark, measured result |
| [What did not work](research/negative-results.md) | Ideas dropped, with the measurement that dropped them, and ideas not yet tested |
| [Related work](research/related-work.md) | The papers behind the model and the methods, and one untested lead from them |

## Result on Dec 6, 2026

Base against commit `e52d326f`, the whole row, 3 repeats per side, one H200.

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
