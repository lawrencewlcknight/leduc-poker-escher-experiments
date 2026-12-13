"""Experiment 51's scientific budget, artifacts and five-seed completion contract."""
import json
import math

import pytest

from experiments.leduc_poker.escher_chance_corrected_36h.config import (
    SEEDS, TRAINING_SECONDS, build_config, validate_config,
)
from experiments.leduc_poker.escher_chance_value_ablation.config import (
    build_config as exp50_config,
)


def runner():
    pytest.importorskip("tensorflow")
    pytest.importorskip("pyspiel")
    from experiments.leduc_poker.escher_chance_corrected_36h import run
    return run


def test_retains_corrected_learner_and_full_time_budget():
    config = build_config()
    previous = exp50_config("chance_expectation")
    changed = {k for k in previous if previous[k] != config[k]}
    assert changed == {"experiment_id", "experiment_name", "training_wall_clock_seconds",
                       "target_nodes_touched", "checkpoint_nodes"}
    assert config["chance_value_mode"] == "expectation"
    assert config["training_wall_clock_seconds"] == TRAINING_SECONDS == 129600
    assert config["target_nodes_touched"] is None
    assert config["checkpoint_interval_seconds"] == 21600
    assert SEEDS == (1234, 2025, 31415, 27182, 16180)
    for key, value in (("target_nodes_touched", 5_000_000),
                       ("training_wall_clock_seconds", 7200),
                       ("chance_value_mode", "network"),
                       ("policy_network_train_steps", 1)):
        with pytest.raises(ValueError):
            validate_config(dict(config, **{key: value}))


def test_checkpoint_crossings_are_landmarks_and_do_not_interpolate():
    run = runner()
    config = build_config()
    progress = {"wall_clock_seconds": 45000, "nodes_touched": 16_000_000}
    times, nodes = run.checkpoint_requests(config, progress, [])
    assert times == [21600, 43200]
    assert nodes == [5_000_000, 15_000_000]
    manifest = [{"requested_active_seconds": times, "requested_nodes": nodes}]
    assert run.checkpoint_requests(config, progress, manifest) == ([], [])
    assert run.statistics([1., 2., 3., 4., 5.])["sample_sd"] == pytest.approx(math.sqrt(2.5))


def test_peak_memory_units_use_platform_not_size(monkeypatch):
    run = runner()
    from types import SimpleNamespace
    monkeypatch.setattr(run.resource, "getrusage", lambda _: SimpleNamespace(ru_maxrss=12 * 1024**2))
    monkeypatch.setattr(run.sys, "platform", "linux")
    assert run.peak_rss_mib() == 12 * 1024
    monkeypatch.setattr(run.sys, "platform", "darwin")
    assert run.peak_rss_mib() == 12


@pytest.mark.smoke
def test_five_real_seeds_timed_training_deferred_evaluation_and_aggregation(tmp_path):
    run = runner()
    for seed in SEEDS:
        training = run.run_training(tmp_path, seed, smoke=True)
        summary = training["training_summary"]
        assert summary["hit_wall_clock_limit"]
        assert not summary["hit_node_limit"]
        assert summary["node_budget"] is None
        assert not summary["fit_final_policy"]
        assert summary["completed_solve_passes"] == 1
        assert summary["active_training_seconds"] >= 1e-9
        assert training["value_evaluation_diagnostics"]["chance_value_expansions"] > 0
        assert run.run_training(tmp_path, seed, smoke=True) == training
        manifest = run.read_json(tmp_path / f"seed_{seed}/training/checkpoint_manifest.json")
        assert len(manifest) == 1  # Time, node and final endpoints share one full iteration.
        assert manifest[0]["is_final"]
        assert manifest[0]["requested_nodes"] == [1]
        assert len(manifest[0]["diagnostic_weights"]) == 3
        rows = run.run_evaluation(tmp_path, seed, smoke=True)
        assert rows[-1]["neural_exploitability"] >= 0
        assert rows[-1]["empirical_reservoir_exploitability"] >= 0
        assert rows[-1]["target_network_examples"] == 8
        assert run.run_evaluation(tmp_path, seed, smoke=True) == rows
        if seed == SEEDS[0]:
            with pytest.raises(FileNotFoundError):
                run.aggregate(tmp_path, smoke=True)
    result = run.aggregate(tmp_path, smoke=True)
    assert result["num_seeds"] == 5
    assert result["seeds"] == list(SEEDS)
    assert result["endpoint_statistics"]["neural_exploitability"]["n"] == 5
    assert (tmp_path / "analysis/seed_endpoints.csv").is_file()
    assert (tmp_path / "analysis/exploitability_by_active_training_seconds.png").is_file()
    path = tmp_path / f"seed_{SEEDS[-1]}/training/TRAINING_SUCCESS.json"
    original = path.read_text()
    record = json.loads(original)
    record["training_summary"]["hit_wall_clock_limit"] = False
    path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="full training"):
        run.aggregate(tmp_path, smoke=True)
    path.write_text(original)
    path = tmp_path / f"seed_{SEEDS[-1]}/evaluation/EVALUATION_SUCCESS.json"
    record = json.loads(path.read_text())
    record["provenance"]["packages"]["tensorflow"] = "incompatible"
    path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="different seed, config, source or runtime"):
        run.aggregate(tmp_path, smoke=True)


def test_partial_training_cannot_be_silently_restarted(tmp_path):
    run = runner()
    directory = tmp_path / f"seed_{SEEDS[0]}/training"
    directory.mkdir(parents=True)
    (directory / "config.json").write_text("{}")
    with pytest.raises(RuntimeError, match="Incomplete training"):
        run.run_training(tmp_path, SEEDS[0], smoke=True)
