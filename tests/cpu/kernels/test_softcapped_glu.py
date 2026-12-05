#!/usr/bin/env python
"""Inkling 2's EP layer latches its softcapped SwiGLU as the fused combine; the latch's eager form is the upstream
module bit for bit, and a module computing anything else is refused rather than replaced. The Triton body is
`tests/gpu/kernels/test_fused_glu.py`'s."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer, EPInkling2MoELayer
from halo.kernels.fused_glu import GluCombine, resolve_softcapped_glu_mul

# Off the defaults (4, 25), so a cap read from anywhere but the module shows.
GATE_SOFTCAP, UP_SOFTCAP = 3.0, 20.0
CASES = (
    (EPInkling2MoELayer, Inkling2SoftcappedSwiGLU, Inkling2TextConfig),
    (EPInkling2LoopMoELayer, Inkling2LoopSoftcappedSwiGLU, Inkling2LoopTextConfig),
)


def _act(module_cls, config_cls):
    return module_cls(config_cls(mlp_gate_softcap=GATE_SOFTCAP, mlp_up_softcap=UP_SOFTCAP))


@pytest.mark.cpu
@pytest.mark.parametrize(("layer_cls", "module_cls", "config_cls"), CASES)
def test_the_layer_latches_the_softcapped_kernel_with_the_modules_caps(layer_cls, module_cls, config_cls):
    act = _act(module_cls, config_cls)
    layer = SimpleNamespace()
    layer_cls._adopt_expert_compute(layer, None, SimpleNamespace(act_fn=act))
    assert layer.act_fn is act
    assert layer._fused_glu_mul == GluCombine.softcapped_silu(GATE_SOFTCAP, UP_SOFTCAP)
    assert layer._fused_glu_mul.name == "softcapped_silu"


@pytest.mark.cpu
@pytest.mark.parametrize(("layer_cls", "module_cls", "config_cls"), CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_latch_computes_the_upstream_module_bit_for_bit(layer_cls, module_cls, config_cls, dtype):
    act = _act(module_cls, config_cls)
    combine = resolve_softcapped_glu_mul(act, GATE_SOFTCAP, UP_SOFTCAP)
    generator = torch.Generator().manual_seed(0)
    gate_up = (torch.randn(64, 2 * 48, generator=generator) * 30).to(dtype)
    grad = torch.randn(64, 48, generator=generator).to(dtype)

    def forward_backward(fn):
        x = gate_up.clone().requires_grad_(True)
        out = fn(*x.chunk(2, dim=-1))
        out.backward(grad)
        return out, x.grad

    expected_out, expected_grad = forward_backward(act)
    out, grad_in = forward_backward(combine)
    assert out.dtype == dtype
    assert torch.equal(out, expected_out)
    assert torch.equal(grad_in, expected_grad)
    assert torch.equal(combine.packed(gate_up), expected_out)


@pytest.mark.cpu
def test_a_module_computing_another_function_is_refused():
    act = _act(Inkling2SoftcappedSwiGLU, Inkling2TextConfig)
    with pytest.raises(ValueError, match="cannot stand in"):
        resolve_softcapped_glu_mul(act, UP_SOFTCAP, GATE_SOFTCAP)

    def uncapped_gate(gate, up):
        return (gate.float() * torch.sigmoid(gate.float()) * act.up_softcap(up.float())).to(gate.dtype)

    with pytest.raises(ValueError, match="cannot stand in"):
        resolve_softcapped_glu_mul(uncapped_gate, GATE_SOFTCAP, UP_SOFTCAP)
