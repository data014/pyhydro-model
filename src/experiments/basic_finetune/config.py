"""Settings of the two fine-tuning methods. They differ only in the weights that train and in the learning rate."""
from dataclasses import dataclass


@dataclass
class FinetuneConfig:
    method: str                                     # "full" | "head"
    lr: float                                       # constant
    max_epochs: int = 20                            # epochs 0 .. 20 are tried (Kratzert et al. 2018: 0 to 20)
    epochs: int | None = None                       # a fixed number for every gauge: skips the epoch choice
    # the last training year, held out only while the number of epochs is chosen
    val_year: tuple = ("1994-06-01", "1995-05-31")
    seeds: tuple = (1, 2, 3, 4, 5)                  # one fine-tuned model per regional seed
    batch_size: int = 256                           # as in the regional training
    weight_decay: float = 0.0                       # as in the regional training
    gradient_clip_norm: float = 1.0                 # as in the regional training

    @property
    def label(self) -> str:
        """File prefix of the results."""
        return f"LLSTM-{self.method}-finetune"

    @property
    def folder(self) -> str:
        """Output folder under outputs/<basin>/models/."""
        return f"basic_finetune_{self.method}"


# full: 1e-4 is the rate the regional training ended on, so training simply continues.
# head: only 257 weights move, so they need larger steps. Neither rate is tuned; both lie inside the range
# searched by Ryd & Nearing (2025), 1e-5 to 1e-3.
FULL = FinetuneConfig(method="full", lr=1e-4)
HEAD = FinetuneConfig(method="head", lr=1e-3)
