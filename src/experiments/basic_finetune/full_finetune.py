"""Full fine-tuning per gauge, following Experiment 3 of Kratzert et al. (2018, Sect. 2.5.3).

The regional LLSTM is the starting point. For each gauge, training simply continues on that gauge's own training
data for a few epochs, with every weight free to move. The number of epochs (0 to 20) is chosen per gauge: in the
paper on a split of the calibration years into 14 + 1, here by holding out the last training year (1994-95). The
gauge's final model is then fine-tuned from the regional weights on all its training years.

As in the paper, the regional model itself was trained on all training years, so it has already seen the year the
epochs are chosen on. Different from the paper: the network (1 x 256 cells, not 2 x 20), five seeds instead of one,
and the NSE* loss (Kratzert et al. 2019, Eq. 13), which for one gauge is the paper's MSE times a constant. The paper
does not state its optimiser or learning rate; here AdamW at 1e-4, the rate the regional training ended on.

References
    Kratzert, F., Klotz, D., Brenner, C., Schulz, K., and Herrnegger, M. (2018). Rainfall-runoff modelling using Long
        Short-Term Memory (LSTM) networks. Hydrol. Earth Syst. Sci., 22, 6005-6022. doi:10.5194/hess-22-6005-2018
    Kratzert, F., Klotz, D., Shalev, G., Klambauer, G., Hochreiter, S., and Nearing, G. (2019). Towards learning
        universal, regional, and local hydrological behaviors via machine learning applied to large-sample datasets.
        Hydrol. Earth Syst. Sci., 23, 5089-5110. doi:10.5194/hess-23-5089-2019
    Ryd, E., and Nearing, G. (2025). Fine Flood Forecasts: Incorporating local data into global models through
        fine-tuning. arXiv:2504.12559 (option "Full")

    python -m experiments.basic_finetune.full_finetune
    python -m experiments.basic_finetune.full_finetune --gauges 001-CDBNG --seeds 2 --epochs 1 --out-dir <folder>

Method steps, outputs and options: common.py. Explanation and maths: docs/basic_finetuning.md.
"""
from .common import run_method
from .config import FULL


def set_trainable(model):
    """Every weight trains."""
    return model.requires_grad_(True)


def main(argv=None):
    return run_method(FULL, set_trainable, __doc__, argv)


if __name__ == "__main__":
    main()
