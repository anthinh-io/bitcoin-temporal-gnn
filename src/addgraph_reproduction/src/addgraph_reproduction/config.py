"""Grid of the reproduction: one `Config` per run, and the seeding shared by every run."""

import random
from dataclasses import asdict, dataclass

import numpy as np
import torch

DATASETS = ("btc_alpha", "btc_otc")
ANOMALY_PERCENTS = (0.01, 0.05, 0.10)
BRANCHES = ("attention", "mean")
DIAGNOSIS_DROPOUT = 0.2


@dataclass(frozen=True)
class Config:
    """One run of the grid; the defaults are the hyperparameter table of the notebook, section 2.

    dataset: "btc_alpha" | "btc_otc"; p: 0.01 | 0.05 | 0.10; branch: "attention" (CAB) | "mean"
    (mean pooling). num_layers is L, hidden_dim d, l2_lambda λ, window ω; test_interval is the
    number of epochs between two test phases.
    """

    dataset: str
    p: float
    seed: int
    branch: str
    num_layers: int = 3
    hidden_dim: int = 100
    lr: float = 1e-3
    optimizer: str = "adam"
    gamma: float = 0.6
    beta: float = 1.0
    mu: float = 0.3
    l2_lambda: float = 5e-7
    dropout: float = 0.0
    window: int = 3
    neg_per_edge: int = 1
    epochs: int = 100
    test_interval: int = 10

    def __post_init__(self):
        if self.dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {DATASETS}, got {self.dataset!r}")
        if self.p not in ANOMALY_PERCENTS:
            raise ValueError(f"p must be one of {ANOMALY_PERCENTS}, got {self.p!r}")
        if self.branch not in BRANCHES:
            raise ValueError(f"branch must be one of {BRANCHES}, got {self.branch!r}")
        if self.test_interval < 1:
            raise ValueError(f"test_interval must be at least 1, got {self.test_interval!r}")
        if self.epochs < 1 or self.epochs % self.test_interval != 0:
            raise ValueError(
                f"epochs must be a positive multiple of test_interval {self.test_interval}, "
                f"got {self.epochs!r}"
            )

    def to_dict(self):
        return asdict(self)


def set_seed(seed):
    """Seed random, numpy (global RNG), torch CPU and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
