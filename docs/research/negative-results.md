# What did not work, and what is untested

## Dropped after measurement

### The output head, for speed

The fused head removes the logits plane and 11.8 GiB at 8k, and leaves throughput inside the noise at 1k and 8k
(2,740.0 against 2,754.5 tokens/s at 8k). The head is 3.1% of the step, and 56 of its 91 ms is a matmul the fused kernel
still runs. The kit also measures the largest-batch points at the largest batch the base fits, so the freed memory buys
no throughput there. The change stays for its memory.

### Residual mixing as a multiply and a sum

The block and message attention residuals weight a few block states per token with a batched matmul. A broadcast
multiply and sum computes the same values (difference 4.8e-7):

| Blocks, queries | Matmul | Multiply and sum | Transient memory |
|---|---|---|---|
| 3, 1 | 1.722 ms | 1.126 ms | 72 to 288 MiB |
| 5, 1 | 1.988 ms | 1.727 ms | 72 to 432 MiB |
| 3, 4 (Mini's messages) | 2.594 ms | 3.813 ms | 288 to 576 MiB |

Slower with four queries and three to six times the transient memory, against a rule that peak memory must not rise.
`torch.einsum` matched the matmul's time exactly. Not built.

### Gathering only labeled rows before the head

Not built. 76.6% of tokens at 8k carry a label, so it could skip at most a quarter of a 3.1% slice.

## Not tested

| Idea | Why it is open |
|---|---|
| Relaxing gradient checkpointing (the first forward is 27.3% of the step) | The row's config turns it on and may not be edited, and `gradient_checkpointing_plan: auto` refuses Mini by name. Running without checkpointing, or with `every_n_layers`, was never measured. |
| Kernel options of the compiled FlexAttention forward and backward (about 21% of the step together) | No sweep run on H200. |
| Full-attention layers split into a band with the relative bias and a far region without | Rests on an unmeasured assumption about the kernel without the bias; no gain possible at 1k. |
| One kernel per short convolution | Needs a new kernel; about 42 ms per forward pass at 8k. |
| The L2 clips on the attention heads | Same shape of problem as the weightless norm, about 23 ms of backward at 8k. |
| Anything aimed at 1k | Half of a 1k step is host time; no change so far moves it outside the noise. |
