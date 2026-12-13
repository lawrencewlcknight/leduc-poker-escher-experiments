"""Change only Experiment 51's architecture and replay capacities."""
from __future__ import annotations

from experiments.leduc_poker.escher_chance_corrected_36h.config import (
    CHECKPOINT_INTERVAL_SECONDS, MACHINE_TYPE, NODE_LANDMARKS, SEEDS, TRAINING_SECONDS,
    build_config as experiment51_config,
)

EXPERIMENT_ID = 52
EXPERIMENT_NAME = "leduc_poker_escher_author_defaults_36h"

# The released solver's architecture/replay defaults, not its full training setup.
AUTHOR_DEFAULTS = {
    "policy_network_layers": (256, 128),
    "regret_network_layers": (256, 128),
    "value_network_layers": (256, 128),
    "policy_network_activation": "leakyrelu",
    "regret_network_activation": "leakyrelu",
    "value_network_activation": "leakyrelu",
    "policy_network_layer_norm": True,
    "regret_network_layer_norm": True,
    "value_network_layer_norm": True,
    "policy_network_residual_mode": "same_width",
    "regret_network_residual_mode": "same_width",
    "value_network_residual_mode": "same_width",
    "policy_network_head_depth": 0,
    "policy_network_head_units": None,
    "regret_network_head_depth": 0,
    "regret_network_head_units": None,
    "regret_network_output_mode": "direct",
    "memory_capacity": 100_000,
    "regret_memory_capacity": 100_000,
    "value_memory_capacity": 100_000,
    "value_validation_memory_capacity": 100_000,
    "average_policy_memory_capacity": 100_000,
}
IDENTITY = {
    "experiment_id": EXPERIMENT_ID,
    "experiment_name": EXPERIMENT_NAME,
    "variant_id": "author_defaults_architecture_and_replay",
    "variant_label": "Author-default architecture and replay",
    "variant_description": (
        "256x128 LayerNorm policy, regret and value networks with shared linear "
        "outputs, conditional same-width skips and 100k-row reservoirs; "
        "all other learner, fitting and schedule settings retained from Experiment 51."
    ),
}


def build_config(*, smoke: bool = False) -> dict:
    config = experiment51_config(smoke=smoke)
    # Local tiny-budget validation also exercises the real production networks
    # and capacity settings, rather than substituting a different architecture.
    config.update(AUTHOR_DEFAULTS)
    config.update(IDENTITY)
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    expected = experiment51_config(smoke=config["smoke"])
    expected.update(AUTHOR_DEFAULTS)
    expected.update(IDENTITY)
    if config != expected:
        changed = sorted(k for k in config.keys() | expected.keys()
                         if k not in config or k not in expected or config[k] != expected[k])
        raise ValueError("Experiment 52 permits only the fixed author-default architecture/replay "
                         f"changes to Experiment 51; unexpected settings: {changed}")
