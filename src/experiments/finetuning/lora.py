"""Gate-wise LoRA for the frozen `nn.LSTM` encoder of `DiscretizedLSTM`.

PyTorch stacks the four gates of an LSTM layer in one matrix, rows ordered (i, f, g, o):

    weight_ih_l{k}  [4H, in]      weight_hh_l{k}  [4H, H]

Every gate of every such matrix gets its own low-rank update, A_gate [r, in] and B_gate [H, r]:

    W_eff = W + (alpha / r) * [B_i A_i ; B_f A_f ; B_g A_g ; B_o A_o]

W, the biases and everything outside the LSTM (the head) stay frozen; only the A / B pairs train (the LoRA + head
variant also unfreezes the output head with `unfreeze_head`). A starts
Kaiming-uniform (random) and B at zero, so the wrapped model starts exactly as the regional model.

The update is merged into the weights before the call to the fused LSTM kernel (`torch._VF.lstm`, the call
`nn.LSTM.forward` makes), so training runs at cuDNN speed and gradients reach only A and B. Because the update is
merged, LoRA dropout cannot drop the adapter input per sample as in text LoRA; it drops columns of A instead (a
mask over the adapter's input features, redrawn at every training forward pass).
"""
import math
import re

import torch
import torch.nn as nn

GATES = ("i", "f", "g", "o")                  # PyTorch's row order inside weight_ih / weight_hh
WEIGHT_NAME = re.compile(r"weight_(ih|hh)_l(\d+)")


class GateLoRALSTM(nn.Module):
    """A frozen batch-first `nn.LSTM` plus one LoRA pair per gate of every weight_ih / weight_hh matrix."""

    def __init__(self, lstm: nn.LSTM, rank=8, alpha=16.0, dropout=0.05):
        super().__init__()
        assert isinstance(lstm, nn.LSTM), "GateLoRALSTM wraps an nn.LSTM"
        assert lstm.batch_first and not lstm.bidirectional and lstm.proj_size == 0, \
            "only batch-first, one-directional LSTMs without projection are supported"
        assert rank >= 1 and 0 <= dropout < 1, f"bad LoRA settings: rank {rank}, dropout {dropout}"
        self.lstm = lstm
        for p in self.lstm.parameters():
            p.requires_grad_(False)
        self.rank, self.alpha, self.lora_dropout = int(rank), float(alpha), float(dropout)
        self.scaling = self.alpha / self.rank
        hidden = lstm.hidden_size
        self.lora_A, self.lora_B = nn.ParameterDict(), nn.ParameterDict()
        for k in range(lstm.num_layers):
            for kind in ("ih", "hh"):
                n_in = (lstm.input_size if k == 0 else hidden) if kind == "ih" else hidden
                for gate in GATES:
                    a = nn.Parameter(torch.empty(self.rank, n_in))
                    nn.init.kaiming_uniform_(a, a=math.sqrt(5))          # random A (as in LoRA / nn.Linear)
                    self.lora_A[_key(kind, k, gate)] = a
                    self.lora_B[_key(kind, k, gate)] = nn.Parameter(torch.zeros(hidden, self.rank))   # zero B

    def delta(self, kind, layer) -> torch.Tensor:
        """The update of weight_<kind>_l<layer>: [4H, in], gates stacked in PyTorch's order."""
        a_first = self.lora_A[_key(kind, layer, GATES[0])]
        mask = None
        if self.training and self.lora_dropout > 0:
            keep = 1.0 - self.lora_dropout
            mask = torch.bernoulli(torch.full((1, a_first.shape[1]), keep, device=a_first.device)) / keep
        rows = []
        for gate in GATES:
            a = self.lora_A[_key(kind, layer, gate)]
            rows.append(self.lora_B[_key(kind, layer, gate)] @ (a if mask is None else a * mask))
        return torch.cat(rows, dim=0) * self.scaling

    def effective_weights(self) -> list:
        """The LSTM's flat weight list with every weight_ih / weight_hh replaced by W + delta."""
        weights = []
        for name, w in zip(self.lstm._flat_weights_names, self.lstm._flat_weights):
            match = WEIGHT_NAME.fullmatch(name)
            weights.append(w + self.delta(match[1], int(match[2])) if match else w)
        return weights

    def forward(self, x, hx=None):
        """Same call and return as nn.LSTM (batch-first): x [B, L, F] -> (output [B, L, H], (h, c))."""
        lstm = self.lstm
        if hx is None:
            zeros = torch.zeros(lstm.num_layers, x.shape[0], lstm.hidden_size, dtype=x.dtype, device=x.device)
            hx = (zeros, zeros)
        output, h, c = torch._VF.lstm(x, hx, self.effective_weights(), lstm.bias, lstm.num_layers,
                                      float(lstm.dropout), self.training, False, True)
        return output, (h, c)


def _key(kind, layer, gate) -> str:
    return f"{kind}_l{layer}_{gate}"


def apply_lora(model, rank=8, alpha=16.0, dropout=0.05):
    """Freeze every parameter of `model` (a DiscretizedLSTM) and wrap its encoder with gate-wise LoRA, in place.
    -> model; afterwards only the LoRA A / B pairs require gradients."""
    assert not isinstance(model.encoder, GateLoRALSTM), "the model already carries LoRA adapters"
    for p in model.parameters():
        p.requires_grad_(False)
    model.encoder = GateLoRALSTM(model.encoder, rank=rank, alpha=alpha, dropout=dropout)
    return model


def lora_parameters(model) -> list:
    """The trainable A / B tensors of a LoRA-wrapped model."""
    return [p for name, p in model.named_parameters() if ".lora_" in name]


def unfreeze_head(model):
    """Make the output head (`contribution_head`) of a LoRA-wrapped model trainable, in place. -> model.
    The LoRA + head variant: the LSTM keeps its frozen weights plus A / B, the head trains in full."""
    model.contribution_head.requires_grad_(True)
    return model


def head_parameters(model) -> list:
    """The parameters of the output head (`contribution_head`)."""
    return list(model.contribution_head.parameters())


def head_state_dict(model) -> dict:
    """The output head's weights (on the CPU), saved next to the adapter in the LoRA + head variant."""
    return {k: v.detach().cpu().clone() for k, v in model.contribution_head.state_dict().items()}


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def adapter_state_dict(model) -> dict:
    """Only the A / B tensors (on the CPU): all an adapter file needs next to the basemodel."""
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ".lora_" in k}


def load_adapter(model, state):
    """Load A / B tensors saved by `adapter_state_dict` into a LoRA-wrapped model of the same shape."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if ".lora_" in k]
    assert not missing and not unexpected, f"adapter does not fit: missing {missing}, unexpected {unexpected}"
    return model
