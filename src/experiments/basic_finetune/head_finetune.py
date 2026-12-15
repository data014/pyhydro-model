"""Head-only fine-tuning per gauge: the LSTM is frozen, only the output layer trains.

The output layer (the "head") turns the LSTM's 256 final hidden states h into runoff, q = exp(w . h + b). Only its
256 weights w and its bias b train, so each gauge keeps the regional memory and learns its own way of reading it.
Training starts from the regional head, not from a random one: 0 epochs is the regional model.

This is the "Head" option of Ryd & Nearing (2025): "fine-tune only the head, which is just a linear layer". The
NeuralHydrology fine-tuning tutorial also names it as common practice ("Often only parts, e.g. the output layer, are
trained during finetuning and the rest is kept fixed"). In machine learning, training a linear head on frozen
features is called linear probing; Kumar et al. (2022) found it worse than full fine-tuning on data like the training
data and better on shifted data (image classification, with a head that starts from random weights).

Data, loss, epoch choice and seeds are those of full_finetune.py. The learning rate is larger (1e-3): only 257
weights move.

References
    Ryd, E., and Nearing, G. (2025). Fine Flood Forecasts: Incorporating local data into global models through
        fine-tuning. arXiv:2504.12559
    Kumar, A., Raghunathan, A., Jones, R., Ma, T., and Liang, P. (2022). Fine-Tuning can Distort Pretrained Features
        and Underperform Out-of-Distribution. ICLR 2022. arXiv:2202.10054
    NeuralHydrology documentation, tutorial "Finetuning models":
        https://neuralhydrology.readthedocs.io/en/latest/tutorials/finetuning.html

    python -m experiments.basic_finetune.head_finetune
    python -m experiments.basic_finetune.head_finetune --gauges 001-CDBNG --seeds 2 --epochs 1 --out-dir <folder>

Method steps, outputs and options: common.py. Explanation and maths: docs/basic_finetuning.md.
"""
from .common import run_method
from .config import HEAD


def set_trainable(model):
    """Freeze everything, then free the output layer."""
    model.requires_grad_(False)
    model.contribution_head.requires_grad_(True)
    return model


def main(argv=None):
    return run_method(HEAD, set_trainable, __doc__, argv)


if __name__ == "__main__":
    main()
