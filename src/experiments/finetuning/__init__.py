"""Gauge-wise LoRA fine-tuning of the regional LLSTM (docs/finetunings.md).

    basemodel   test the chosen regional seed once, copy it to regional_model_krishna.pt
    finetune   one gate-wise LoRA adapter per gauge on the frozen basemodel
    compare    Local-LLSTM, Local-DLSTM, Regional-LLSTM and Regional-Local-Finetuned in one table
"""
