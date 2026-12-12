import dataclasses
import random

import numpy as np
import pytest
import torch
from addgraph_reproduction.config import Config, set_seed

HYPERPARAMETER_TABLE = {
    "dataset": "btc_alpha",
    "p": 0.01,
    "seed": 1,
    "branch": "attention",
    "num_layers": 3,
    "hidden_dim": 100,
    "lr": 1e-3,
    "optimizer": "adam",
    "gamma": 0.6,
    "beta": 1.0,
    "mu": 0.3,
    "l2_lambda": 5e-7,
    "dropout": 0.0,
    "window": 3,
    "neg_per_edge": 1,
    "epochs": 100,
    "test_interval": 10,
}


def make_config(**overrides):
    return Config(
        **{"dataset": "btc_alpha", "p": 0.01, "seed": 1, "branch": "attention", **overrides}
    )


def test_defaults_match_the_hyperparameter_table():
    assert make_config().to_dict() == HYPERPARAMETER_TABLE


def test_config_is_immutable():
    cfg = make_config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.seed = 2


@pytest.mark.parametrize(
    "bad",
    [
        {"dataset": "uci"},
        {"p": 0.02},
        {"branch": "max"},
        {"test_interval": 0},
        {"epochs": 15},
    ],
)
def test_config_rejects_values_outside_the_grid(bad):
    with pytest.raises(ValueError):
        make_config(**bad)


def draws_after(seed):
    set_seed(seed)
    return random.random(), np.random.rand(), torch.rand(1).item()


def test_same_seed_gives_the_same_draws():
    assert draws_after(1) == draws_after(1)


def test_different_seeds_give_different_draws():
    assert draws_after(1) != draws_after(2)
