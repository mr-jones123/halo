#!/usr/bin/env python
"""Liger's fused loss trains the head transform each family declares on its ``HeadTransformSpec``. The kernel is
Triton-only, so torch computes its contract here, under Liger's own ``LigerForCausalLMLoss``."""

import inspect
import types

import pytest
import torch
import torch.nn.functional as F
from liger_kernel.transformers import functional as liger_functional
from liger_kernel.transformers.functional import CrossEntropyOutput
from peft import LoraConfig, get_peft_model
from transformers import Cohere2Config, Cohere2ForCausalLM, NemotronHConfig, NemotronHForCausalLM
from transformers.loss.loss_utils import ForCausalLMLoss
from transformers.models.cohere2_moe import Cohere2MoeConfig, Cohere2MoeForCausalLM
from transformers.models.glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.head_transform import HeadTransform
from tests.common.composite_rows import composite_model_and_rows
from tests.common.models import (
    TINY_ALTERNATING_SLIDING_CONFIG,
    TINY_COHERE2_MOE_CONFIG,
    TINY_GLM4_MOE_LITE_CONFIG,
    TINY_NEMOTRON_H_CONFIG,
)
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

# Four times the class default (0.0625), so a stale default would train a different loss.
LOGIT_SCALE = 0.25
FAMILIES = {
    "cohere2": (Cohere2Config, Cohere2ForCausalLM, TINY_ALTERNATING_SLIDING_CONFIG),
    "cohere2_moe": (Cohere2MoeConfig, Cohere2MoeForCausalLM, TINY_COHERE2_MOE_CONFIG),
    "glm4_moe_lite": (Glm4MoeLiteConfig, Glm4MoeLiteForCausalLM, TINY_GLM4_MOE_LITE_CONFIG),
    "nemotron_h": (NemotronHConfig, NemotronHForCausalLM, TINY_NEMOTRON_H_CONFIG),
}


# Narrow enough that the tiny heads' logits reach the bend of the tanh.
SOFTCAP = 0.1
DECLARED_TRANSFORMS = {
    "softcap": lambda vocab: HeadTransform(softcap=SOFTCAP),
    "vocab_cut": lambda vocab: HeadTransform(vocab_size=vocab // 2),
    "softcap_and_vocab_cut": lambda vocab: HeadTransform(softcap=SOFTCAP, vocab_size=vocab // 2),
}
# (tiny family, composite) per Inkling 2 head class the fused forward replaces.
INKLING2_HEADS = {
    "Inkling2ForCausalLM": ("inkling2_text", False),
    "Inkling2ForConditionalGeneration": ("inkling2", True),
    "Inkling2LoopForCausalLM": ("inkling2_loop_text", False),
    "Inkling2LoopForConditionalGeneration": ("inkling2_loop", True),
}


def _torch_fused_linear_cross_entropy(
    input,
    weight,
    target,
    bias=None,
    ce_weight=None,
    ignore_index=-100,
    lse_square_scale=0.0,
    label_smoothing=0.0,
    reduction="mean",
    softcap=None,
    return_z_loss=False,
    accum_dtype=None,
    use_token_scaling=False,
    return_token_accuracy=False,
    return_predicted_tokens=False,
    chunk_mem_const=1,
):
    """Liger's kernel contract in plain torch: the head's output upcast to fp32, then the softcap, then the loss."""
    logits = F.linear(input, weight, bias).float()
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    loss = F.cross_entropy(logits, target, ignore_index=ignore_index, reduction=reduction)
    supervised = target != ignore_index
    accuracy = ((logits.argmax(dim=-1) == target) & supervised).sum() / supervised.sum()
    return CrossEntropyOutput(loss=loss, token_accuracy=accuracy if return_token_accuracy else None)


def _stand_in_for_the_kernel(monkeypatch) -> None:
    """``LigerForCausalLMLoss`` reads the kernel off the module at call time and filters its kwargs by its signature."""
    monkeypatch.setattr(liger_functional, "liger_fused_linear_cross_entropy", _torch_fused_linear_cross_entropy)


def _spec(model_type: str):
    return next(spec for spec in LIGER_FAMILY_SPECS if model_type in spec.model_types)


def _tiny_fused_model(family: str, monkeypatch, **overrides):
    config_cls, model_cls, tiny = FAMILIES[family]
    torch.manual_seed(0)
    model = model_cls(config_cls(**{**tiny, **overrides})).train()
    apply_fused_modules_to_model(model, _spec(family), {"fused_linear_cross_entropy": True})
    _stand_in_for_the_kernel(monkeypatch)
    return model


def _batch(model, vocab: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    input_ids = torch.randint(0, vocab or model.config.vocab_size, (2, 12), generator=generator)
    labels = input_ids.clone()
    labels[:, :3] = -100
    return input_ids, labels


def _declare(monkeypatch, transform: HeadTransform) -> None:
    declaring = types.SimpleNamespace(transform=lambda config: transform)
    monkeypatch.setattr(cross_entropy, "resolve_head_transform_spec", lambda model_class: declaring)


def _accuracy(logits: torch.Tensor, shift_labels: torch.Tensor) -> torch.Tensor:
    supervised = shift_labels != -100
    return ((logits.argmax(dim=-1) == shift_labels) & supervised).sum() / supervised.sum()


def test_the_stand_in_takes_the_kernels_parameters():
    """``LigerForCausalLMLoss`` hands the kernel only the kwargs its signature names."""
    assert list(inspect.signature(_torch_fused_linear_cross_entropy).parameters) == list(
        inspect.signature(liger_functional.liger_fused_linear_cross_entropy).parameters
    )


@pytest.mark.parametrize("family", ["cohere2", "cohere2_moe"])
def test_fused_loss_trains_the_configured_logit_scale(family, monkeypatch):
    model = _tiny_fused_model(family, monkeypatch, logit_scale=LOGIT_SCALE)
    config_cls = FAMILIES[family][0]
    assert model.config.logit_scale == model.logit_scale == LOGIT_SCALE != config_cls().logit_scale
    input_ids, labels = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels)
        fused = model(input_ids=input_ids, labels=labels)
        unfused = model(input_ids=input_ids, labels=labels, skip_logits=False)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(unfused.logits, native.logits)
    torch.testing.assert_close(unfused.loss, native.loss)


@pytest.mark.parametrize("num_items_in_batch", [None, 7], ids=["mean", "num_items"])
@pytest.mark.parametrize("target", ["labels", "shift_labels"])
@pytest.mark.parametrize("declared", DECLARED_TRANSFORMS)
def test_fused_loss_is_the_declared_heads_loss(declared, target, num_items_in_batch, monkeypatch):
    """The softcap and the vocabulary cut each move the loss, and the fused loss and its token accuracy follow both."""
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    transform = DECLARED_TRANSFORMS[declared](model.config.vocab_size)
    _declare(monkeypatch, transform)
    input_ids, labels = _batch(model, transform.vocab_size)
    shift_labels = F.pad(labels[:, 1:], (0, 1), value=-100)
    targets = {"labels": labels} if target == "labels" else {"shift_labels": shift_labels}
    loss_kwargs = {} if num_items_in_batch is None else {"num_items_in_batch": torch.tensor(num_items_in_batch)}
    with torch.no_grad():
        fused = model(input_ids=input_ids, return_token_accuracy=True, **targets, **loss_kwargs)
        hidden = model.model(input_ids=input_ids).last_hidden_state
        logits = transform.project(model.lm_head, hidden)
        untransformed = ForCausalLMLoss(model.lm_head(hidden), labels, model.config.vocab_size, **loss_kwargs)
    expected = ForCausalLMLoss(logits, None, logits.shape[-1], shift_labels=shift_labels, **loss_kwargs)
    assert not torch.allclose(expected, untransformed), "premise: the declared transform moves the loss"
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, expected)
    torch.testing.assert_close(fused.token_accuracy, _accuracy(logits, shift_labels))


def test_fused_loss_refuses_an_lm_head_bias(monkeypatch):
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    model.lm_head.bias = torch.nn.Parameter(torch.zeros(model.lm_head.out_features))
    input_ids, labels = _batch(model)
    with pytest.raises(ValueError, match="lm_head bias"):
        model(input_ids=input_ids, labels=labels)


def test_fused_loss_refuses_an_adapter_on_the_lm_head(monkeypatch):
    model = _tiny_fused_model("glm4_moe_lite", monkeypatch)
    peft_model = get_peft_model(model, LoraConfig(r=2, target_modules=["lm_head"]))
    input_ids, labels = _batch(model)
    with pytest.raises(ValueError, match="PEFT .* wraps the lm_head"):
        peft_model(input_ids=input_ids, labels=labels)


def _inkling2_head(head_class: str, monkeypatch, *, softcap: float = SOFTCAP):
    """``(model, row)``: the composite on a row holding an image, so its pixels reach the backbone."""
    family, composite = INKLING2_HEADS[head_class]
    torch.manual_seed(0)
    if composite:
        model, row, _ = composite_model_and_rows(family)
    else:
        model = tiny_family_model(TINY_MOE_FAMILIES[family]).train()
        input_ids, labels = _batch(model)
        row = {"input_ids": input_ids, "labels": labels}
    assert type(model).__name__ == head_class
    model.config.get_text_config().final_logit_softcapping = model.logit_softcap.softcap = softcap
    apply_fused_modules_to_model(model, _spec(family), {"fused_linear_cross_entropy": True})
    _stand_in_for_the_kernel(monkeypatch)
    return model, row


@pytest.mark.parametrize("head_class", INKLING2_HEADS)
def test_inkling2s_fused_loss_is_its_heads_loss(head_class, monkeypatch):
    model, row = _inkling2_head(head_class, monkeypatch)
    with torch.no_grad():
        native = type(model).forward(model, **row)
        fused = model(**row, return_token_accuracy=True)
        model.logit_softcap.softcap = 1e6
        uncapped = type(model).forward(model, **row)
    assert not torch.allclose(native.loss, uncapped.loss), "premise: the softcap moves the loss"
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)
    torch.testing.assert_close(fused.token_accuracy, _accuracy(native.logits[:, :-1], row["labels"][:, 1:]))


@pytest.mark.parametrize("head_class", INKLING2_HEADS)
def test_inkling2s_unfused_logits_are_its_heads_logits(head_class, monkeypatch):
    """Its head upcasts before the softcap; a bf16 softcap would round every logit differently."""
    model, row = _inkling2_head(head_class, monkeypatch)
    model = model.to(torch.bfloat16).eval()
    inputs = {key: value for key, value in row.items() if key != "labels"}
    with torch.no_grad():
        native = type(model).forward(model, **inputs)
        unfused = model(**inputs)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)


@pytest.mark.parametrize("packed", [False, True], ids=["plain", "packed"])
def test_nemotrons_fused_loss_is_its_heads_loss(monkeypatch, packed):
    """Its forward hands every kwarg to the loss too, and the packed row's marker must stop at the backbone."""
    apply_nemotron_h_patches()
    model = _tiny_fused_model("nemotron_h", monkeypatch)
    input_ids, labels = _batch(model)
    kwargs = {"use_cache": False}
    if packed:
        kwargs["seq_idx"] = torch.tensor([[0] * 5 + [1] * 7] * 2, dtype=torch.int32)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids, labels=labels, **kwargs)
        fused = model(input_ids=input_ids, labels=labels, **kwargs)
    assert fused.logits is None, "the forward did not take the fused path"
    torch.testing.assert_close(fused.loss, native.loss)


def test_nemotrons_unfused_logits_stay_in_the_dtype_its_head_returns(monkeypatch):
    """Its head casts them to fp32, where a log-softmax runs on TRL's fp32 branch; the bf16 branch rounds log-probs."""
    model = _tiny_fused_model("nemotron_h", monkeypatch).to(torch.bfloat16).eval()
    input_ids, _ = _batch(model)
    with torch.no_grad():
        native = type(model).forward(model, input_ids=input_ids)
        unfused = model(input_ids=input_ids)
        model.forward = types.MethodType(cross_entropy.build_lce_forward(), model)
        uncast = model(input_ids=input_ids)
    assert native.logits.dtype == unfused.logits.dtype == torch.float32
    assert torch.equal(unfused.logits, native.logits)
    assert uncast.logits.dtype == torch.bfloat16, "the cast is not what keeps them in fp32"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
