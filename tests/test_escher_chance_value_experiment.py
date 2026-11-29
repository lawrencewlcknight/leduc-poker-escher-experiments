"""Scientific contract, scheduling and end-to-end checks for Experiment 50."""
import json

import pytest

from experiments.leduc_poker.escher_chance_value_ablation.config import (
    ARMS, CHECKPOINT_NODES, DEFAULT_SEED, TARGET_NODES, build_config,
)


def test_only_chance_handling_differs_between_production_arms():
    baseline, treatment = (build_config(arm) for arm in ARMS)
    differences = {key for key in baseline if baseline[key] != treatment[key]}
    assert differences == {"arm", "chance_value_mode"}
    assert DEFAULT_SEED == 1234
    assert TARGET_NODES == 5_000_000
    assert CHECKPOINT_NODES == (
        250_000, 500_000, 1_000_000, 1_500_000, 2_000_000,
        3_000_000, 4_000_000, 5_000_000,
    )
    assert baseline["regret_target_processing"] == "standardize"
    assert baseline["regret_target_baseline"] == "author_state_value"
    assert baseline["average_policy_memory_capacity"] == 1_000_000
    assert baseline["selected_policy_grouped"]
    assert baseline["selected_policy_loss"] == "soft_target_cross_entropy"
    assert baseline["policy_network_train_steps"] == 10_000


def test_smoke_reduces_work_without_changing_treatment():
    for arm in ARMS:
        config = build_config(arm, smoke=True)
        assert config["target_nodes_touched"] == 100
        assert config["value_network_train_steps"] == 1
        assert config["chance_value_mode"] == build_config(arm)["chance_value_mode"]


def _runner():
    pytest.importorskip("tensorflow")
    pytest.importorskip("pyspiel")
    from experiments.leduc_poker.escher_chance_value_ablation import run
    return run


def test_checkpoint_crossings_report_actual_iteration_boundaries():
    run = _runner()
    assert run.checkpoint_requests((10, 20, 30), 25, set()) == [10, 20]
    assert run.checkpoint_requests((10, 20, 30), 29, {10, 20}) == []
    assert run.checkpoint_requests((10, 20, 30), 35, {10, 20}) == [30]


def test_pairing_does_not_claim_exactly_matched_nodes():
    run = _runner()
    def record(nodes, loss):
        return {"requested_nodes": [100], "nodes_touched": nodes,
                "active_training_seconds": 1., "neural_exploitability": loss,
                "empirical_reservoir_exploitability": loss,
                "value_network_evaluations": 2, "chance_value_expansions": 0}
    row = run.paired_rows({"baseline": [record(110, 1.)],
                           "chance_expectation": [record(120, .5)]}, (100,))[0]
    assert row["baseline_nodes_touched"] == 110
    assert row["chance_expectation_nodes_touched"] == 120
    assert row["correction_minus_baseline_neural_exploitability"] == -.5


@pytest.mark.smoke
def test_two_arm_training_deferred_fit_and_resume(tmp_path):
    run = _runner()
    for arm in ARMS:
        training = run.run_training(tmp_path, arm, DEFAULT_SEED, smoke=True)
        assert training["training_summary"]["hit_node_limit"]
        assert training["training_summary"]["nodes_touched"] >= 100
        assert run.run_training(tmp_path, arm, DEFAULT_SEED, smoke=True) == training
        rows = run.run_evaluation(tmp_path, arm, DEFAULT_SEED, smoke=True)
        assert rows[-1]["neural_exploitability"] >= 0
        assert rows[-1]["empirical_reservoir_exploitability"] >= 0
        assert rows[-1]["target_network_examples"] == 8
        assert run.run_evaluation(tmp_path, arm, DEFAULT_SEED, smoke=True) == rows
    summary = run.aggregate(tmp_path, DEFAULT_SEED, smoke=True)
    assert summary["num_seeds"] == 1
    assert summary["endpoint"]["chance_expectation_chance_value_expansions"] > 0
    assert summary["endpoint"]["baseline_chance_value_expansions"] == 0
    assert (tmp_path / "analysis" / "exploitability_by_nodes.png").is_file()
    assert (tmp_path / "analysis" / "paired_checkpoint_comparison.csv").is_file()
    # An incompatible seed must not silently reuse a previous complete run.
    with pytest.raises(RuntimeError, match="different seed"):
        run.run_training(tmp_path, "baseline", DEFAULT_SEED + 1, smoke=True)
    success = tmp_path / "chance_expectation" / "evaluation" / "EVALUATION_SUCCESS.json"
    record = json.loads(success.read_text())
    record["provenance"]["packages"]["tensorflow"] = "incompatible-runtime"
    success.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="different runtimes"):
        run.aggregate(tmp_path, DEFAULT_SEED, smoke=True)
    record["provenance"]["source_sha256"] = "different-source"
    success.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="different source"):
        run.aggregate(tmp_path, DEFAULT_SEED, smoke=True)

    manifest = tmp_path / "baseline" / "training" / "checkpoint_manifest.json"
    manifest.write_text("[]")
    with pytest.raises(RuntimeError, match="manifest is missing or changed"):
        run.run_training(tmp_path, "baseline", DEFAULT_SEED, smoke=True)
