"""Experiment 52's exact treatment and its use in training and deferred fitting."""
import json

import pytest

from experiments.leduc_poker.escher_author_defaults_36h.config import (
    EXPERIMENT_ID, SEEDS, build_config, validate_config,
)
from experiments.leduc_poker.escher_chance_corrected_36h.config import build_config as exp51_config


def test_only_requested_architecture_replay_and_identity_change():
    previous, config = exp51_config(), build_config()
    expected_changes = {
        "experiment_id", "experiment_name", "variant_id", "variant_label", "variant_description",
        "policy_network_layers", "regret_network_layers", "value_network_layers",
        "policy_network_layer_norm", "regret_network_layer_norm", "value_network_layer_norm",
        "policy_network_residual_mode", "regret_network_residual_mode", "value_network_residual_mode",
        "regret_network_head_depth", "regret_network_head_units",
        "memory_capacity", "regret_memory_capacity", "value_memory_capacity",
        "value_validation_memory_capacity", "average_policy_memory_capacity",
    }
    assert config.keys() == previous.keys()
    assert {k for k in config if config[k] != previous[k]} == expected_changes
    for network in ("policy", "regret", "value"):
        assert config[f"{network}_network_layers"] == (256, 128)
        assert config[f"{network}_network_layer_norm"] is True
        assert config[f"{network}_network_residual_mode"] == "same_width"
        assert config[f"{network}_network_activation"] == "leakyrelu"
    assert config["regret_network_head_depth"] == 0
    assert config["regret_network_head_units"] is None
    assert config["regret_network_output_mode"] == "direct"
    for key in ("memory_capacity", "regret_memory_capacity", "value_memory_capacity",
                "value_validation_memory_capacity", "average_policy_memory_capacity"):
        assert config[key] == 100_000
    assert config["chance_value_mode"] == "expectation"
    assert config["training_wall_clock_seconds"] == 129600
    assert config["policy_network_train_steps"] * config["batch_size_average_policy"] == 100_000_000
    assert SEEDS == (1234, 2025, 31415, 27182, 16180)


@pytest.mark.parametrize("key,value", [
    ("regret_network_head_depth", 1), ("regret_network_layer_norm", False),
    ("average_policy_memory_capacity", 1_000_000), ("memory_capacity", 50_000),
    ("training_wall_clock_seconds", 7200), ("chance_value_mode", "network"),
    ("regret_target_processing", "none"), ("policy_network_train_steps", 1),
])
def test_rejects_changes_outside_the_fixed_treatment(key, value):
    with pytest.raises(ValueError, match="unexpected settings"):
        validate_config(dict(build_config(), **{key: value}))


def test_real_solver_and_distillation_use_author_networks_and_capacities():
    tf = pytest.importorskip("tensorflow")
    pyspiel = pytest.importorskip("pyspiel")
    from escher_poker.experiment_utils import make_escher_solver, cleanup_tensorflow_memory
    from experiments.leduc_poker.escher_frozen_policy_distillation_audit.distillation import _network
    config = build_config()
    solver = make_escher_solver(pyspiel.load_game("leduc_poker"), config, run_seed=SEEDS[0])
    assert solver._chance_value_mode == "expectation"
    for attr in ("_regret_memory_capacity", "_value_memory_capacity",
                 "_value_validation_memory_capacity", "_average_policy_memory_capacity"):
        assert getattr(solver, attr) == 100_000
    fitted_policy = _network(config, solver._embedding_size, solver._num_actions)
    for model in (solver._policy_network, *solver._regret_networks, solver._val_network, fitted_policy):
        assert len(model.hidden) == 1
        assert type(model.hidden[0]) is tf.keras.layers.Dense  # No active skip with (256, 128).
        assert model.hidden[0].units == 256
        assert isinstance(model.normalization, tf.keras.layers.LayerNormalization)
        assert model.lastlayer.units == 128
        assert type(model.out_layer) is tf.keras.layers.Dense
        assert model.out_layer.activation == tf.keras.activations.linear
        assert isinstance(model.activation, tf.keras.layers.LeakyReLU)
        # Check the actual forward path: LayerNorm precedes the last hidden layer.
        x = tf.ones((2, model._input_size))
        mask = tf.ones((2, solver._num_actions))
        actual = model((x, mask))
        expected = model.activation(model.hidden[0](x))
        expected = model.activation(model.lastlayer(model.normalization(expected)))
        expected = model.out_layer(expected)
        if hasattr(model, "softmax"):
            expected = model.softmax(expected)
        tf.debugging.assert_near(actual, expected)
    del solver, fitted_policy
    cleanup_tensorflow_memory()


@pytest.mark.smoke
def test_five_seeds_train_evaluate_aggregate_and_reject_exp51_artifacts(tmp_path):
    pytest.importorskip("tensorflow")
    pytest.importorskip("pyspiel")
    from experiments.leduc_poker.escher_author_defaults_36h import run
    from experiments.leduc_poker.escher_chance_corrected_36h import run as exp51
    for seed in SEEDS:
        training = run.run_training(tmp_path, seed, smoke=True)
        assert training["experiment_id"] == EXPERIMENT_ID == 52
        assert training["training_summary"]["completed_solve_passes"] == 1
        assert training["training_summary"]["hit_wall_clock_limit"]
        assert training["value_evaluation_diagnostics"]["chance_value_expansions"] > 0
        path = tmp_path / f"seed_{seed}" / "training" / "config.json"
        saved = json.loads(path.read_text())
        assert saved["policy_network_layers"] == [256, 128]
        assert saved["average_policy_memory_capacity"] == 100_000
        rows = run.run_evaluation(tmp_path, seed, smoke=True)
        assert rows[-1]["neural_exploitability"] >= 0
        assert rows[-1]["target_network_examples"] == 8
        success = tmp_path / f"seed_{seed}/evaluation/EVALUATION_SUCCESS.json"
        assert json.loads(success.read_text())["experiment_id"] == 52
        if seed == SEEDS[0]:
            with pytest.raises(FileNotFoundError):
                run.aggregate(tmp_path, smoke=True)
    result = run.aggregate(tmp_path, smoke=True)
    assert result["experiment_id"] == 52
    assert result["num_seeds"] == 5
    assert result["endpoint_statistics"]["neural_exploitability"]["n"] == 5
    assert (tmp_path / "analysis/seed_endpoints.csv").is_file()
    for operation in (exp51.run_training, exp51.run_evaluation):
        with pytest.raises(RuntimeError, match="different seed, config, source or runtime"):
            operation(tmp_path, SEEDS[0], smoke=True)
    with pytest.raises(RuntimeError, match="different seed, config, source or runtime"):
        exp51.aggregate(tmp_path, smoke=True)
