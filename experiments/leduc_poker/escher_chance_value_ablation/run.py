"""Paired training, deferred policy fitting and analysis for Experiment 50."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/escher_poker_matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/escher_poker_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyspiel

from escher_poker.experiment_utils import cleanup_tensorflow_memory, make_escher_solver
from escher_poker.seeding import set_seed_tf
from experiments.leduc_poker.escher_frozen_policy_distillation_audit.distillation import (
    decode_serialized_reservoir, exact_empirical_policy_metrics,
    exact_neural_policy_metrics, fit_policy, group_reservoir,
    initial_policy_weights, load_frozen_reservoir, save_frozen_reservoir, sha256,
)
from .config import ARMS, DEFAULT_SEED, EXPERIMENT_ID, EXPERIMENT_NAME, build_config

LOG = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[3]


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def digest_config(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def source_provenance() -> dict:
    """Hash executable source, including new/uncommitted experiment files."""
    files = []
    for directory in ("escher_poker", "experiments", "gcp"):
        files.extend((REPO / directory).rglob("*.py"))
    files.extend(p for p in REPO.glob("requirements*.txt"))
    files.append(REPO / "pyproject.toml")
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(str(path.relative_to(REPO)).encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    result = {"source_sha256": digest.hexdigest()}
    if (REPO / "SOURCE_SNAPSHOT.json").is_file():
        result["snapshot"] = read_json(REPO / "SOURCE_SNAPSHOT.json")
    else:
        for key, command in (
            ("git_head", ["git", "rev-parse", "HEAD"]),
            ("git_status", ["git", "status", "--short"]),
        ):
            completed = subprocess.run(command, cwd=REPO, text=True, capture_output=True)
            result[key] = completed.stdout.strip() if completed.returncode == 0 else None
    result["packages"] = {name: importlib.metadata.version(name)
                          for name in ("tensorflow", "keras", "open_spiel", "numpy", "protobuf")}
    result["python_version"] = sys.version.split()[0]
    return result


def checkpoint_requests(checkpoints: tuple, nodes: int, completed: set) -> list[int]:
    """Return all newly crossed boundaries without inventing partial iterations."""
    return [n for n in checkpoints if n <= nodes and n not in completed]


def _verify_identity(record: dict, config: dict, seed: int, provenance: dict) -> None:
    if (record["config_sha256"] != digest_config(config)
            or record["seed"] != seed
            or record["provenance"]["source_sha256"] != provenance["source_sha256"]
            or record["provenance"]["packages"] != provenance["packages"]
            or record["provenance"]["python_version"] != provenance["python_version"]):
        raise RuntimeError("Existing artifacts belong to a different seed, config, source or runtime")



def verify_training_artifacts(directory: Path, record: dict) -> list[dict]:
    manifest_path = directory / "checkpoint_manifest.json"
    if (not manifest_path.is_file()
            or sha256(manifest_path) != record["checkpoint_manifest_sha256"]):
        raise RuntimeError("Training checkpoint manifest is missing or changed")
    manifest = read_json(manifest_path)
    for checkpoint in manifest:
        artifacts = [{"path": checkpoint["reservoir_path"],
                      "sha256": checkpoint["reservoir_sha256"]},
                     *checkpoint["diagnostic_weights"].values()]
        for artifact in artifacts:
            path = directory / artifact["path"]
            if not path.is_file() or sha256(path) != artifact["sha256"]:
                raise RuntimeError(f"Training artifact is missing or changed: {path}")
    return manifest

def run_training(root: Path, arm: str, seed: int, *, smoke: bool = False) -> dict:
    config = build_config(arm, smoke=smoke)
    directory = root / arm / "training"
    success = directory / "TRAINING_SUCCESS.json"
    provenance = source_provenance()
    if success.exists():
        result = read_json(success)
        _verify_identity(result, config, seed, provenance)
        verify_training_artifacts(directory, result)
        return result
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError(f"Incomplete training exists at {directory}; use a new output root")
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "config.json", config)
    write_json(directory / "provenance.json", provenance)
    set_seed_tf(seed)
    solver = make_escher_solver(pyspiel.load_game(config["game_name"]), config, run_seed=seed)
    requested = tuple(config["checkpoint_nodes"])
    completed = set()
    manifest = []
    progress_rows = []

    def checkpoint(current, progress):
        nodes = int(progress["nodes_touched"])
        telemetry = current.get_value_evaluation_diagnostics()
        row = {"seed": seed, "arm": arm, **progress, **telemetry}
        progress_rows.append(row)
        write_csv(directory / "training_progress.csv", progress_rows)
        crossed = checkpoint_requests(requested, nodes, completed)
        if not crossed:
            return
        checkpoint_id = f"checkpoint_{len(manifest):03d}"
        frozen = decode_serialized_reservoir(
            list(current.get_average_policy_memories()),
            current._average_policy_feature_description,
            chunk_size=int(config["reservoir_decode_chunk_size"]),
        )
        relative = f"reservoirs/{checkpoint_id}.npz"
        stored = save_frozen_reservoir(directory / relative, frozen)
        weights = {}
        if requested[-1] in crossed:
            for label, model in (
                ("value", current._val_network),
                ("regret_player_0", current._regret_networks[0]),
                ("regret_player_1", current._regret_networks[1]),
            ):
                path = directory / f"{label}.weights.h5"
                model.save_weights(str(path))
                weights[label] = {"path": path.name, "sha256": sha256(path)}
        manifest.append({
            "checkpoint_id": checkpoint_id,
            "requested_nodes": crossed,
            "nodes_touched": nodes,
            "solver_iteration": int(progress["solver_iteration"]),
            "active_training_seconds": float(progress["wall_clock_seconds"]),
            "reservoir_path": relative,
            "reservoir_sha256": stored["sha256"],
            "reservoir_rows": stored["num_rows"],
            "diagnostic_weights": weights,
            **telemetry,
        })
        completed.update(crossed)
        write_json(directory / "checkpoint_manifest.json", manifest)
        LOG.info("%s seed %s: %s nodes, crossed %s", arm, seed, nodes, crossed)

    started = time.perf_counter()
    solver.solve(
        max_nodes_touched=int(config["target_nodes_touched"]),
        post_iteration_callback=checkpoint,
        exclude_post_iteration_callback_time=True,
        fit_final_policy=False,
    )
    summary = solver.get_last_solve_summary()
    if not summary["hit_node_limit"] or completed != set(requested):
        raise RuntimeError("Training ended before the requested node checkpoints")
    result = {
        "status": "complete", "experiment_id": EXPERIMENT_ID,
        "arm": arm, "seed": seed, "smoke": smoke,
        "config_sha256": digest_config(config), "provenance": provenance,
        "training_summary": summary,
        "outer_seconds": time.perf_counter() - started,
        "num_checkpoints": len(manifest),
        "checkpoint_manifest_sha256": sha256(directory / "checkpoint_manifest.json"),
        "value_evaluation_diagnostics": solver.get_value_evaluation_diagnostics(),
    }
    write_json(success, result)
    del solver
    cleanup_tensorflow_memory()
    return result


def run_evaluation(root: Path, arm: str, seed: int, *, smoke: bool = False) -> list[dict]:
    config = build_config(arm, smoke=smoke)
    source = root / arm / "training"
    destination = root / arm / "evaluation"
    return evaluate_checkpoints(source, destination, config, seed)


def evaluate_checkpoints(
    source: Path, destination: Path, config: dict, seed: int,
) -> list[dict]:
    """Extract and evaluate frozen policies without running the source learner."""
    arm = config["arm"]
    training = read_json(source / "TRAINING_SUCCESS.json")
    _verify_identity(training, config, seed, source_provenance())
    manifest = verify_training_artifacts(source, training)
    destination.mkdir(parents=True, exist_ok=True)
    first = load_frozen_reservoir(source / manifest[0]["reservoir_path"])
    fit_seed = int(config["fit_seed_offset"]) + seed
    base_weights = initial_policy_weights(config, first, fit_seed=fit_seed)
    del first
    game = pyspiel.load_game(config["game_name"])
    rows = []
    for checkpoint in manifest:
        reservoir_path = source / checkpoint["reservoir_path"]
        if sha256(reservoir_path) != checkpoint["reservoir_sha256"]:
            raise RuntimeError(f"Reservoir checksum mismatch: {reservoir_path}")
        metric_path = destination / f"{checkpoint['checkpoint_id']}.json"
        if metric_path.exists():
            saved = read_json(metric_path)
            if (saved["reservoir_sha256"] != checkpoint["reservoir_sha256"]
                    or saved["config_sha256"] != digest_config(config)
                    or saved["source_sha256"] != training["provenance"]["source_sha256"]
                    or saved["fit_seed"] != fit_seed
                    or not (destination / saved["weights_path"]).is_file()
                    or sha256(destination / saved["weights_path"]) != saved["weights_sha256"]):
                raise RuntimeError(f"Incompatible saved evaluation: {metric_path}")
            rows.append(saved)
            continue
        frozen = load_frozen_reservoir(reservoir_path)
        grouped = group_reservoir(frozen, iteration=checkpoint["solver_iteration"])
        empirical = exact_empirical_policy_metrics(game, grouped)
        model, diagnostics = fit_policy(
            frozen, grouped,
            dict(config, source_final_iteration=checkpoint["solver_iteration"]),
            loss_name=config["selected_policy_loss"],
            use_grouped_data=config["selected_policy_grouped"],
            example_multiplier=config["selected_policy_example_multiplier"],
            fit_seed=fit_seed, base_weights=base_weights,
        )
        neural = exact_neural_policy_metrics(game, model)
        weights_path = destination / f"{checkpoint['checkpoint_id']}.weights.h5"
        model.save_weights(str(weights_path))
        row = {
            "arm": arm, "seed": seed, **checkpoint,
            "config_sha256": digest_config(config),
            "source_sha256": training["provenance"]["source_sha256"],
            "fit_seed": fit_seed,
            "neural_exploitability": neural["exploitability"],
            "neural_nash_conv": neural["nash_conv"],
            "neural_policy_value": neural["policy_value"],
            "empirical_reservoir_exploitability": empirical["exploitability"],
            "empirical_missing_information_sets": empirical["missing_information_sets"],
            "distillation_gap": neural["exploitability"] - empirical["exploitability"],
            "unique_information_sets": grouped.size,
            "weights_path": weights_path.name, "weights_sha256": sha256(weights_path),
            **diagnostics,
        }
        write_json(metric_path, row)
        rows.append(row)
        write_csv(destination / "checkpoint_metrics.csv", rows)
        LOG.info("%s at %s nodes: neural %.6f, empirical %.6f", arm,
                 checkpoint["nodes_touched"], neural["exploitability"], empirical["exploitability"])
        del model, frozen, grouped
        cleanup_tensorflow_memory()
    write_json(destination / "EVALUATION_SUCCESS.json", {
        "status": "complete", "arm": arm, "seed": seed,
        "config_sha256": digest_config(config), "provenance": training["provenance"],
        "metrics": rows,
    })
    write_csv(destination / "checkpoint_metrics.csv", rows)
    return rows


def paired_rows(metrics: dict, checkpoints: tuple) -> list[dict]:
    result = []
    for requested in checkpoints:
        matched = {arm: next(row for row in metrics[arm] if requested in row["requested_nodes"])
                   for arm in ARMS}
        base, correction = matched[ARMS[0]], matched[ARMS[1]]
        row = {"requested_nodes": requested}
        for arm, data in matched.items():
            for key in ("nodes_touched", "active_training_seconds", "neural_exploitability",
                        "empirical_reservoir_exploitability", "value_network_evaluations",
                        "chance_value_expansions"):
                row[f"{arm}_{key}"] = data[key]
        for metric in ("neural_exploitability", "empirical_reservoir_exploitability"):
            row[f"correction_minus_baseline_{metric}"] = correction[metric] - base[metric]
            row[f"relative_reduction_{metric}"] = (
                (base[metric] - correction[metric]) / base[metric] if base[metric] > 0 else None)
        result.append(row)
    return result


def aggregate(root: Path, seed: int, *, smoke: bool = False) -> dict:
    metrics = {}
    source_hashes = set()
    runtimes = set()
    for arm in ARMS:
        record = read_json(root / arm / "evaluation" / "EVALUATION_SUCCESS.json")
        config = build_config(arm, smoke=smoke)
        if record["seed"] != seed or record["config_sha256"] != digest_config(config):
            raise RuntimeError("Cannot aggregate different experiment configurations or seeds")
        source_hashes.add(record["provenance"]["source_sha256"])
        runtimes.add(json.dumps({"packages": record["provenance"]["packages"],
                                "python": record["provenance"]["python_version"]}, sort_keys=True))
        metrics[arm] = record["metrics"]
    if len(source_hashes) != 1:
        raise RuntimeError("Cannot compare arms trained from different source snapshots")
    if len(runtimes) != 1:
        raise RuntimeError("Cannot compare arms trained with different runtimes")
    checkpoints = tuple(build_config("baseline", smoke=smoke)["checkpoint_nodes"])
    paired = paired_rows(metrics, checkpoints)
    analysis = root / "analysis"
    write_csv(analysis / "paired_checkpoint_comparison.csv", paired)
    write_csv(analysis / "checkpoint_metrics.csv", [r for arm in ARMS for r in metrics[arm]])
    result = {
        "status": "complete", "experiment_id": EXPERIMENT_ID, "experiment_name": EXPERIMENT_NAME,
        "seed": seed, "num_seeds": 1, "smoke": smoke,
        "source_sha256": next(iter(source_hashes)),
        "runtime": json.loads(next(iter(runtimes))),
        "target_nodes": checkpoints[-1], "endpoint": paired[-1],
        "interpretation": (
            "Exploratory paired single-seed comparison; negative correction-minus-baseline "
            "exploitability is improvement. Checkpoints are first completed iterations at/above "
            "each requested budget; use actual nodes and compute overhead. No significance claim."
        ),
    }
    write_json(analysis / "comparison_summary.json", result)
    for x_key, filename, x_label, divisor in (
        ("nodes_touched", "exploitability_by_nodes.png", "Sampled training nodes (millions)", 1e6),
        ("active_training_seconds", "exploitability_by_time.png", "Active training hours", 3600),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, metric, title in zip(axes,
                ("neural_exploitability", "empirical_reservoir_exploitability"),
                ("Fitted average policy", "Direct empirical average policy")):
            for arm, label in (("baseline", "Retained ESCHER"),
                               ("chance_expectation", "Chance-value expectation")):
                data = metrics[arm]
                ax.plot([r[x_key] / divisor for r in data], [r[metric] for r in data],
                        marker="o", label=label)
            ax.set(title=title, xlabel=x_label, ylabel="Exploitability")
            ax.grid(alpha=.25)
            ax.legend()
        fig.suptitle(f"ESCHER chance-state correction — seed {seed}" + (" — SMOKE TEST" if smoke else ""))
        fig.tight_layout()
        fig.savefig(analysis / filename, dpi=160)
        plt.close(fig)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "train", "evaluate", "aggregate"), default="all")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.stage in ("train", "evaluate") and args.arm is None:
        parser.error("--arm is required for train/evaluate")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = args.output_root.resolve()
    arms = (args.arm,) if args.arm else ARMS
    if args.stage in ("train", "all"):
        for arm in arms:
            run_training(root, arm, args.seed, smoke=args.smoke)
    if args.stage in ("evaluate", "all"):
        for arm in arms:
            run_evaluation(root, arm, args.seed, smoke=args.smoke)
    if args.stage == "aggregate" or (args.stage == "all" and args.arm is None):
        aggregate(root, args.seed, smoke=args.smoke)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
