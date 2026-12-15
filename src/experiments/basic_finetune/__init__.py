"""Per-gauge fine-tuning of the regional LLSTM, two basic methods (docs/basic_finetuning.md).

    full_finetune   every weight trains (Kratzert et al. 2018, Experiment 3)
    head_finetune   the LSTM is frozen, only the output layer trains
    common          what the two share: training loop, epoch choice, scoring, saving
    config          their settings
"""
