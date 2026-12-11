"""Gate-wise LoRA on the regional LLSTM: identity at init, only A / B train, parameter count, adapter round trip."""
import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from experiments.finetuning.lora import (  # noqa: E402
    GATES,
    GateLoRALSTM,
    adapter_state_dict,
    apply_lora,
    count_trainable,
    head_parameters,
    head_state_dict,
    load_adapter,
    lora_parameters,
    unfreeze_head,
)
from model.model import DiscretizedLSTM  # noqa: E402


def _model(n_dynamic=4, hidden=8, num_layers=1, dropout=0.0):
    torch.manual_seed(0)
    areas = np.array([100.0, 2500.0, 40.0])
    return DiscretizedLSTM(n_dynamic=n_dynamic, n_static=0, hidden_size=hidden, head_sizes=[], dropout=dropout,
                           gauge_aggregation="area_weighted", unit_area_km2=areas,
                           catchment_area_km2=float(areas.sum()), initial_forget_bias=5.0, num_layers=num_layers)


@pytest.mark.parametrize("num_layers", [1, 2])
def test_zero_b_reproduces_the_basemodel(num_layers):
    model = _model(num_layers=num_layers).eval()
    x = torch.randn(6, 12, 4)
    expected = model.unit_yield(x)
    wrapped = apply_lora(copy.deepcopy(model), rank=2, alpha=4.0, dropout=0.05).eval()
    assert isinstance(wrapped.encoder, GateLoRALSTM)
    assert torch.allclose(wrapped.unit_yield(x), expected, atol=1e-6, rtol=1e-6)


def test_init_random_a_zero_b_and_trainable_count():
    hidden, n_in, rank = 8, 4, 2
    wrapped = apply_lora(_model(n_dynamic=n_in, hidden=hidden), rank=rank, alpha=4.0)
    enc = wrapped.encoder
    assert set(enc.lora_A) == {f"{kind}_l0_{g}" for kind in ("ih", "hh") for g in GATES}
    assert all(a.abs().sum() > 0 for a in enc.lora_A.values())
    assert all((b == 0).all() for b in enc.lora_B.values())
    expected = 4 * rank * (n_in + hidden) + 4 * rank * (hidden + hidden)        # ih + hh, four gates each
    assert count_trainable(wrapped) == expected == sum(p.numel() for p in lora_parameters(wrapped))
    assert enc.scaling == 2.0


def test_only_lora_pairs_change_in_training():
    wrapped = apply_lora(_model(), rank=2, alpha=4.0, dropout=0.0)
    frozen = {k: v.clone() for k, v in wrapped.state_dict().items() if ".lora_" not in k}
    optimizer = torch.optim.AdamW(lora_parameters(wrapped), lr=1e-2, weight_decay=0.0)
    wrapped.train()
    loss = (wrapped.unit_yield(torch.randn(5, 10, 4)) - 3.0).pow(2).mean()
    loss.backward()
    optimizer.step()
    after = wrapped.state_dict()
    assert all(torch.equal(v, after[k]) for k, v in frozen.items())               # basemodel and head untouched
    assert any((b != 0).any() for b in wrapped.encoder.lora_B.values())          # B moved off zero


def test_gate_rows_of_the_update():
    """Gate f's update lands only in the f rows of weight_hh (PyTorch order i, f, g, o)."""
    wrapped = apply_lora(_model(hidden=8), rank=2, alpha=2.0)
    with torch.no_grad():
        wrapped.encoder.lora_B["hh_l0_f"].fill_(1.0)
    delta = wrapped.encoder.eval().delta("hh", 0)
    assert delta.shape == (32, 8)
    assert (delta[8:16] != 0).any()
    assert (delta[:8] == 0).all() and (delta[16:] == 0).all()


def test_lora_head_zero_start():
    """Unfreezing the head changes nothing before training: still exactly the basemodel."""
    model = _model().eval()
    x = torch.randn(6, 12, 4)
    wrapped = unfreeze_head(apply_lora(copy.deepcopy(model), rank=2, alpha=4.0)).eval()
    assert torch.allclose(wrapped.unit_yield(x), model.unit_yield(x), atol=1e-6, rtol=1e-6)


def test_lora_head_trains_only_lora_and_head():
    hidden, n_in, rank = 8, 4, 2
    wrapped = unfreeze_head(apply_lora(_model(n_dynamic=n_in, hidden=hidden), rank=rank, alpha=4.0, dropout=0.0))
    n_lora = 4 * rank * (n_in + hidden) + 4 * rank * (hidden + hidden)
    assert count_trainable(wrapped) == n_lora + hidden + 1                     # + head Linear(H -> 1)
    frozen = {k: v.clone() for k, v in wrapped.state_dict().items()
              if ".lora_" not in k and not k.startswith("contribution_head.")}
    head_before = {k: v.clone() for k, v in head_state_dict(wrapped).items()}
    optimizer = torch.optim.AdamW([{"params": lora_parameters(wrapped), "weight_decay": 0.01},
                                   {"params": head_parameters(wrapped), "weight_decay": 0.0}], lr=1e-2)
    wrapped.train()
    loss = (wrapped.unit_yield(torch.randn(5, 10, 4)) - 3.0).pow(2).mean()
    loss.backward()
    optimizer.step()
    after = wrapped.state_dict()
    assert all(torch.equal(v, after[k]) for k, v in frozen.items())              # LSTM weights and biases untouched
    assert any(not torch.equal(v, head_state_dict(wrapped)[k]) for k, v in head_before.items())   # head moved
    assert any((b != 0).any() for b in wrapped.encoder.lora_B.values())          # B moved off zero


def test_adapter_round_trip():
    model = _model()
    wrapped = apply_lora(copy.deepcopy(model), rank=2, alpha=4.0)
    with torch.no_grad():
        for b in wrapped.encoder.lora_B.values():
            b.normal_()
    state = adapter_state_dict(wrapped)
    assert state and all(".lora_" in k for k in state)
    other = load_adapter(apply_lora(copy.deepcopy(model), rank=2, alpha=4.0), state)
    x = torch.randn(4, 9, 4)
    assert torch.allclose(other.eval().unit_yield(x), wrapped.eval().unit_yield(x))
    assert not torch.allclose(model.eval().unit_yield(x), wrapped.unit_yield(x))


@pytest.mark.parametrize("mode, head_trains", [("lora", False), ("lora_head", True)])
def test_build_model_and_optimizer_per_mode(mode, head_trains):
    from experiments.finetuning.finetune import LoraSettings, build_model, make_optimizer
    settings = LoraSettings(mode=mode, rank=2, alpha=4.0)
    base = _model()
    model = build_model(base, settings)
    assert all(p.requires_grad for p in base.parameters())                       # works on a copy: base not frozen
    assert all(p.requires_grad == head_trains for p in head_parameters(model))
    groups = make_optimizer(model, settings).param_groups
    assert len(groups) == (2 if head_trains else 1)
    assert groups[0]["weight_decay"] == settings.weight_decay
    if head_trains:
        assert groups[1]["weight_decay"] == 0.0
    in_optimizer = {id(p) for g in groups for p in g["params"]}
    assert in_optimizer == {id(p) for p in model.parameters() if p.requires_grad}
