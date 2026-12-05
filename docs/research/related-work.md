# Related work

Sources behind the model and behind each method, read on Dec 5, 2026. The release post and the Attention Residuals
paper were read in full; for the others only the title, authors and abstract were checked on arXiv.

## What Inkling-2-Mini is built on

The [release post](https://thinkingmachines.ai/news/inkling-2-mini/) (Thinking Machines, Nov 20, 2026) cites six
papers. Two describe the architecture:

- [Universal Transformers](https://arxiv.org/abs/1807.03819), Dehghani et al., 2018: the same layers applied several
  times. Mini runs its two middle blocks (layers 6 to 17) three times. The post reports that looping the middle 12
  layers beat looping the last 12 on 27 of 28 evaluations.
- [Attention Residuals](https://arxiv.org/abs/2603.15031), Kimi Team, 2026: each layer reads the outputs of the earlier
  blocks through a small softmax attention with a learned query, in place of one running sum. This is
  `Inkling2BlockAttentionResidual`. Mini also uses it to pass the previous pass's block states into the next pass, as
  the messages.

The other four cover chain-of-thought monitoring and local-inference efficiency and do not bear on training speed.

From the post: the model was pruned from 384 to 128 experts per layer mid-training, then healed on 1T distilled tokens.
It was trained in NVFP4 on 20 layers and MXFP8 on the last 4, which is why the release is about 20 GB and
`from_pretrained` expands it to a 52.8 GB bf16 model on our row.

The Attention Residuals paper builds on [Kimi Linear](https://arxiv.org/abs/2510.26692) (Kimi Team, 2025), an MoE
transformer in the [DeepSeek-V3](https://arxiv.org/abs/2412.19437) design. It states that activation checkpointing
removes the residual mix's intermediates from the per-layer footprint: the architecture is meant to train checkpointed.

## Sources for the methods

| Our method | Source | What it supports |
|---|---|---|
| 1, 2, 4: fused head loss, fused norm, fused SwiGLU | [Liger Kernel](https://arxiv.org/abs/2410.10989), Hsu et al., 2024 | Triton kernels that fuse several training operations into one, including the fused linear cross-entropy Halo uses |
| 1: softcapped logits | [Gemma 2](https://arxiv.org/abs/2408.00118), Gemma Team, 2024 | The `cap * tanh(x / cap)` softcap on logits |
| 3: the compiled attention kernel | [FlexAttention](https://arxiv.org/abs/2412.05496), Dong et al., 2024 | The programming model behind `inkling2_relative_flex` |
| The first forward we could not remove | [Training Deep Nets with Sublinear Memory Cost](https://arxiv.org/abs/1604.06174), Chen et al., 2016 | Gradient checkpointing: memory traded for one extra forward |
| The two-phase merge below | [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867), Milakov and Gimelshein, 2018 | Merging two partial softmaxes from their maxima and sums |
| The weightless norm | [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467), Zhang and Sennrich, 2019 | The function `F.rms_norm` computes |
| What trains on the row | [LoRA](https://arxiv.org/abs/2106.09685), Hu et al., 2021 | Low-rank adapters on frozen weights |

## A lead from the paper: two-phase block residuals

The paper computes the residual mix in two phases (its Algorithm 1):

- **Phase 1.** The finished blocks do not change while a block runs, and the layer queries are learned vectors that do
  not depend on the forward. So every layer query of a block is batched into one matmul against the finished blocks,
  once per block, returning the outputs with their softmax statistics.
- **Phase 2.** Each layer attends only over the one partial state that does change, and merges that with its Phase 1
  result through an online softmax. The paper notes the merge is elementwise and can be fused with the RMSNorm.

The paper reports marginal training overhead without pipeline parallelism and under 2% inference latency overhead.

Inkling 2's code, and Halo's patch of it, does neither phase: every layer call concatenates all block states with the
partial one, normalises all of them, and runs the full mix, once before attention and once before the experts. The norm
and the matmul over the finished blocks are therefore repeated for identical inputs across the layers of a block, in
both forwards and in the backward.

Open questions before building it:

- Each layer call is its own checkpointing frame, so work shared across layers has to live outside the frames, and its
  memory has to stay below what it replaces.
- A full-attention layer uses three queries, and passes 2 and 3 of the loop read messages too.
- The merge changes the order of the sums, so the result will not be bit-identical.
- The gain is not estimated. The residual mix was about 94 ms per forward pass at 8k in the base profile.

Status: not built, not measured.
