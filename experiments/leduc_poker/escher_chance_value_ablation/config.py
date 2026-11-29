"""Single-seed, five-million-node comparison against the retained ESCHER."""
from __future__ import annotations

from copy import deepcopy

from experiments.leduc_poker.escher_paper_36h_trajectory.config import (
    DEFAULT_CONFIG as RETAINED_CONFIG,
)

EXPERIMENT_ID = 50
EXPERIMENT_NAME = "leduc_poker_escher_chance_value_ablation"
DEFAULT_SEED = 1234
ARMS = ("baseline", "chance_expectation")
TARGET_NODES = 5_000_000
CHECKPOINT_NODES = (
    250_000, 500_000, 1_000_000, 1_500_000, 2_000_000,
    3_000_000, 4_000_000, TARGET_NODES,
)
ARM_MODES = {"baseline": "network", "chance_expectation": "expectation"}


def build_config(arm: str, *, smoke: bool = False) -> dict:
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm!r}")
    config = deepcopy(RETAINED_CONFIG)
    config.update(
        experiment_name=EXPERIMENT_NAME,
        experiment_id=EXPERIMENT_ID,
        arm=arm,
        chance_value_mode=ARM_MODES[arm],
        target_nodes_touched=TARGET_NODES,
        checkpoint_nodes=CHECKPOINT_NODES,
        training_wall_clock_seconds=None,
        execution_backend="sequential",
        compute_exploitability=False,
        fit_final_policy_after_training=False,
        smoke=bool(smoke),
    )
    # These describe Experiment 49/44's scheduling, not the learner. Remove
    # them rather than publishing misleading expected iteration/time counts.
    for key in (
        "checkpoint_interval_seconds", "checkpoint_schedule",
        "target_solve_pass_count", "require_complete_checkpoint_schedule",
        "intermediate_policy_training_events_expected", "policy_gradient_steps_expected",
        "total_policy_training_events_expected", "trajectory_auc_end_nodes",
        "expected_final_nodes_touched",
    ):
        config.pop(key, None)
    if smoke:
        config.update(
            num_iterations=10,
            num_traversals=2,
            num_val_fn_traversals=2,
            value_test_traversals=1,
            target_nodes_touched=100,
            checkpoint_nodes=(1, 100),
            memory_capacity=128,
            regret_memory_capacity=128,
            value_memory_capacity=128,
            value_validation_memory_capacity=128,
            average_policy_memory_capacity=256,
            policy_network_layers=(8, 8),
            regret_network_layers=(8, 8),
            value_network_layers=(8, 8),
            regret_network_head_units=4,
            policy_network_train_steps=2,
            regret_network_train_steps=1,
            value_network_train_steps=1,
            batch_size_regret=2,
            batch_size_value=2,
            batch_size_average_policy=4,
            reservoir_decode_chunk_size=64,
        )
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    arm = config["arm"]
    if arm not in ARMS or config["chance_value_mode"] != ARM_MODES[arm]:
        raise ValueError("The arm and chance-value mode disagree")
    checkpoints = tuple(config["checkpoint_nodes"])
    if (not checkpoints or checkpoints != tuple(sorted(set(checkpoints)))
            or checkpoints[0] <= 0
            or checkpoints[-1] != config["target_nodes_touched"]):
        raise ValueError("Checkpoints must increase to the positive node budget")
    if config["compute_exploitability"] or config["fit_final_policy_after_training"]:
        raise ValueError("Policy fitting must remain outside the learner")
    if config["execution_backend"] != "sequential":
        raise ValueError("This experiment uses the retained sequential learner")
    if not config["smoke"]:
        # Every retained learner/fitting setting must be unchanged. Only
        # experiment metadata, stopping rules and the treatment can differ.
        allowed = {
            "experiment_name", "target_nodes_touched", "training_wall_clock_seconds",
            "compute_exploitability", "fit_final_policy_after_training",
        }
        for key in config.keys() & RETAINED_CONFIG.keys():
            if key not in allowed and config[key] != RETAINED_CONFIG[key]:
                raise ValueError(f"Retained ESCHER setting changed: {key}")
        if checkpoints != CHECKPOINT_NODES:
            raise ValueError("Production checkpoint schedule changed")
