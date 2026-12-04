"""Inkling 2's weightless RMSNorm patch: upstream's output and input gradient on torch's fused kernel, on both
families' classes; and the compact relative logits in the attention kernel's layout."""

import pytest
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2UnweightedRMSNorm
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopUnweightedRMSNorm

from halo.models.families.inkling2 import (
    UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD,
    _unweighted_rms_norm_forward,
    apply_inkling2_patches,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# One bf16 step at the norm's output scale; fp32 differs in the last bits.
TOLERANCES = {torch.float32: {"rtol": 1e-5, "atol": 1e-6}, torch.bfloat16: {"rtol": 2e-2, "atol": 2e-2}}


def _scored(forward, module, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    hidden = hidden.clone().requires_grad_()
    out = forward(module, hidden)
    weights = torch.linspace(-1.0, 1.0, hidden.shape[-1]).to(hidden.dtype)
    (out * weights).float().sum().backward()
    return out.detach(), hidden.grad


@pytest.mark.parametrize("dtype", list(TOLERANCES), ids=["fp32", "bf16"])
@pytest.mark.parametrize("shape", [(2, 7, 64), (2, 7, 3, 64), (1, 5, 4, 16)])
def test_the_patch_is_the_upstream_norm(shape, dtype):
    torch.manual_seed(0)
    module = Inkling2UnweightedRMSNorm(eps=1e-5)
    hidden = (torch.randn(*shape) * 3).to(dtype)
    expected = _scored(UPSTREAM_UNWEIGHTED_RMS_NORM_FORWARD, module, hidden)
    actual = _scored(_unweighted_rms_norm_forward, module, hidden)
    assert actual[0].dtype == expected[0].dtype == dtype
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, **TOLERANCES[dtype])


def test_apply_installs_the_norm_on_both_families():
    apply_inkling2_patches()
    assert Inkling2UnweightedRMSNorm.forward is _unweighted_rms_norm_forward
    assert Inkling2LoopUnweightedRMSNorm.forward is _unweighted_rms_norm_forward


@pytest.mark.parametrize("family", ["inkling2_text", "inkling2_loop_text"])
def test_the_compact_relative_logits_are_upstreams_values_in_the_kernels_layout(family):
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES[family])
    bias = next(m for m in model.modules() if type(m).__name__.endswith("RelativePositionBias"))
    length = 12
    hidden = torch.randn(2, length, model.config.hidden_size)
    positions = torch.arange(length).unsqueeze(0).expand(2, -1)
    distance = torch.zeros((), dtype=torch.long).expand(length, length)
    bias.emits_compact_logits = True
    try:
        logits = bias(hidden, distance, positions)
    finally:
        del bias.emits_compact_logits
    states = bias.norm(bias.linear(hidden).view(2, length, bias.num_heads, -1), positions)
    assert logits.shape == (2, bias.num_heads, length, bias.rel_extent) and logits.is_contiguous()
    torch.testing.assert_close(logits, (states @ bias.proj).transpose(1, 2))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
