"""Retain Experiment 50's corrected learner and change only its run schedule."""
from __future__ import annotations

from experiments.leduc_poker.escher_chance_value_ablation.config import (
    build_config as corrected_config,
)

EXPERIMENT_ID = 51
EXPERIMENT_NAME = "leduc_poker_escher_chance_corrected_36h"
SEEDS = (1234, 2025, 31415, 27182, 16180)
TRAINING_SECONDS = 36 * 60 * 60
CHECKPOINT_INTERVAL_SECONDS = 6 * 60 * 60
NODE_LANDMARKS = (5_000_000, 15_000_000)
MACHINE_TYPE = "n2-standard-4"


def build_config(*, smoke: bool = False) -> dict:
    config = corrected_config("chance_expectation", smoke=smoke)
    config.update(
        experiment_id=EXPERIMENT_ID,
        experiment_name=EXPERIMENT_NAME,
        training_wall_clock_seconds=1e-9 if smoke else TRAINING_SECONDS,
        checkpoint_interval_seconds=1e-9 if smoke else CHECKPOINT_INTERVAL_SECONDS,
        target_nodes_touched=None,
        checkpoint_nodes=(1,) if smoke else NODE_LANDMARKS,
    )
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    retained = corrected_config("chance_expectation", smoke=config["smoke"])
    scheduling = {
        "experiment_id", "experiment_name", "training_wall_clock_seconds",
        "checkpoint_interval_seconds", "target_nodes_touched", "checkpoint_nodes",
    }
    if {k: v for k, v in config.items() if k not in scheduling} != {
        k: v for k, v in retained.items() if k not in scheduling
    }:
        raise ValueError("Experiment 50's corrected learner and policy fit must be retained")
    expected = (
        (1e-9, 1e-9, (1,)) if config["smoke"]
        else (TRAINING_SECONDS, CHECKPOINT_INTERVAL_SECONDS, NODE_LANDMARKS)
    )
    actual = (config["training_wall_clock_seconds"],
              config["checkpoint_interval_seconds"], tuple(config["checkpoint_nodes"]))
    if actual != expected or config["target_nodes_touched"] is not None:
        raise ValueError("Use the fixed time budget; node landmarks must not stop training")
    if config["experiment_id"] != EXPERIMENT_ID or config["experiment_name"] != EXPERIMENT_NAME:
        raise ValueError("Experiment identity changed")
