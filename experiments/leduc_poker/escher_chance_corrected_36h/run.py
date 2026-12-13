"""Timed training, deferred evaluation and five-seed analysis for Experiment 51."""
from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
import resource
import sys
import time

# Reuse the exact Experiment 50 policy extraction and artifact checks.
from experiments.leduc_poker.escher_chance_value_ablation.run import (
    _verify_identity, cleanup_tensorflow_memory, decode_serialized_reservoir,
    digest_config, evaluate_checkpoints, make_escher_solver, plt, pyspiel,
    read_json, save_frozen_reservoir, set_seed_tf, sha256, source_provenance,
    verify_training_artifacts, write_csv, write_json,
)
from .config import EXPERIMENT_ID, EXPERIMENT_NAME, SEEDS, build_config

LOG = logging.getLogger(__name__)


def peak_rss_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(rss / (1024 ** 2 if sys.platform == "darwin" else 1024))


def seed_directory(root: Path, seed: int) -> Path:
    if seed not in SEEDS:
        raise ValueError(f"Seed must be one of {SEEDS}")
    return Path(root) / f"seed_{seed}"


def checkpoint_requests(config: dict, progress: dict, manifest: list[dict]) -> tuple:
    """List newly crossed requests; one complete iteration can cross several."""
    completed_times = {t for row in manifest for t in row["requested_active_seconds"]}
    completed_nodes = {n for row in manifest for n in row["requested_nodes"]}
    interval = config["checkpoint_interval_seconds"]
    count = round(config["training_wall_clock_seconds"] / interval)
    times = [i * interval for i in range(1, count + 1)
             if i * interval <= progress["wall_clock_seconds"]
             and i * interval not in completed_times]
    nodes = [n for n in config["checkpoint_nodes"]
             if n <= progress["nodes_touched"] and n not in completed_nodes]
    return times, nodes


def run_training(root: Path, seed: int, *, smoke: bool = False,
                 config_builder=build_config) -> dict:
    config = config_builder(smoke=smoke)
    directory = seed_directory(root, seed) / "training"
    success = directory / "TRAINING_SUCCESS.json"
    provenance = source_provenance()
    if success.exists():
        record = read_json(success)
        _verify_identity(record, config, seed, provenance)
        verify_training_artifacts(directory, record)
        return record
    if directory.exists() and any(directory.iterdir()):
        raise RuntimeError(f"Incomplete training at {directory}; use a fresh output root")
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "config.json", config)
    write_json(directory / "provenance.json", provenance)
    set_seed_tf(seed)
    solver = make_escher_solver(pyspiel.load_game(config["game_name"]), config, run_seed=seed)
    manifest, progress_rows = [], []
    latest = {}

    def freeze(current, progress, *, final=False):
        times, nodes = checkpoint_requests(config, progress, manifest)
        if not final and not times and not nodes:
            return
        if manifest and manifest[-1]["solver_iteration"] == progress["solver_iteration"]:
            row = manifest[-1]
            row["requested_active_seconds"].extend(times)
            row["requested_nodes"].extend(nodes)
            row["is_final"] = row["is_final"] or final
        else:
            checkpoint_id = f"checkpoint_{len(manifest):03d}"
            frozen = decode_serialized_reservoir(
                list(current.get_average_policy_memories()),
                current._average_policy_feature_description,
                chunk_size=int(config["reservoir_decode_chunk_size"]),
            )
            relative = f"reservoirs/{checkpoint_id}.npz"
            stored = save_frozen_reservoir(directory / relative, frozen)
            row = {
                "checkpoint_id": checkpoint_id,
                "requested_active_seconds": times, "requested_nodes": nodes,
                "nodes_touched": int(progress["nodes_touched"]),
                "solver_iteration": int(progress["solver_iteration"]),
                "active_training_seconds": float(progress["wall_clock_seconds"]),
                "reservoir_path": relative, "reservoir_sha256": stored["sha256"],
                "reservoir_rows": stored["num_rows"],
                "diagnostic_weights": {}, "is_final": final,
                **current.get_value_evaluation_diagnostics(),
            }
            manifest.append(row)
            del frozen
        if final:
            for label, model in (
                ("value", current._val_network),
                ("regret_player_0", current._regret_networks[0]),
                ("regret_player_1", current._regret_networks[1]),
            ):
                path = directory / f"{label}.weights.h5"
                model.save_weights(str(path))
                row["diagnostic_weights"][label] = {"path": path.name, "sha256": sha256(path)}
        row["peak_rss_mib"] = peak_rss_mib()
        write_json(directory / "checkpoint_manifest.json", manifest)
        LOG.info("Seed %s: %s at %.3f active hours, %s nodes, final=%s",
                 seed, row["checkpoint_id"], row["active_training_seconds"] / 3600,
                 row["nodes_touched"], final)

    def checkpoint(current, progress):
        latest.clear()
        latest.update(progress)
        freeze(current, progress)
        progress_rows.append({
            "seed": seed, **progress, **current.get_value_evaluation_diagnostics(),
            "peak_rss_mib": peak_rss_mib(),
            "average_policy_buffer_rows": current.get_average_policy_memory_count(),
        })
        write_csv(directory / "training_progress.csv", progress_rows)

    started = time.perf_counter()
    _, policy_loss, convs, nodes, values, _ = solver.solve(
        max_wall_clock_seconds=config["training_wall_clock_seconds"],
        post_iteration_callback=checkpoint,
        exclude_post_iteration_callback_time=True,
        fit_final_policy=False,
    )
    summary = solver.get_last_solve_summary()
    if (not latest or not summary["hit_wall_clock_limit"]
            or summary["node_budget"] is not None
            or summary["active_training_seconds"] < config["training_wall_clock_seconds"]):
        raise RuntimeError("Training did not finish its full active-time budget")
    if convs or nodes or values or not math.isnan(float(policy_loss)):
        raise RuntimeError("Policy fitting/evaluation occurred inside the training budget")
    freeze(solver, latest, final=True)
    record = {
        "status": "complete", "experiment_id": config["experiment_id"],
        "experiment_name": config["experiment_name"], "seed": seed, "smoke": smoke,
        "config_sha256": digest_config(config), "provenance": provenance,
        "training_summary": summary, "outer_seconds": time.perf_counter() - started,
        "peak_rss_mib": peak_rss_mib(), "num_checkpoints": len(manifest),
        "checkpoint_manifest_sha256": sha256(directory / "checkpoint_manifest.json"),
        "value_evaluation_diagnostics": solver.get_value_evaluation_diagnostics(),
    }
    write_json(success, record)
    del solver
    cleanup_tensorflow_memory()
    return record


def run_evaluation(root: Path, seed: int, *, smoke: bool = False,
                   config_builder=build_config) -> list[dict]:
    config = config_builder(smoke=smoke)
    directory = seed_directory(root, seed)
    started = time.perf_counter()
    rows = evaluate_checkpoints(directory / "training", directory / "evaluation",
                                config, seed)
    success = directory / "evaluation" / "EVALUATION_SUCCESS.json"
    record = read_json(success)
    record.update(experiment_id=config["experiment_id"], smoke=smoke, peak_rss_mib=peak_rss_mib(),
                  evaluation_invocation_seconds=time.perf_counter() - started,
                  checkpoint_metrics_sha256=sha256(success.parent / "checkpoint_metrics.csv"))
    write_json(success, record)
    return rows


def statistics(values: list[float]) -> dict:
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("Statistics require finite observations")
    mean = sum(values) / len(values)
    sd = math.sqrt(sum((x - mean) ** 2 for x in values) / (len(values) - 1)) if len(values) > 1 else 0.
    return {"n": len(values), "mean": mean, "sample_sd": sd,
            "standard_error": sd / math.sqrt(len(values)), "min": min(values), "max": max(values)}


def aggregate(root: Path, *, smoke: bool = False, config_builder=build_config) -> dict:
    config = config_builder(smoke=smoke)
    metrics, endpoints, sources, runtimes = [], [], set(), set()
    for seed in SEEDS:
        directory = seed_directory(root, seed)
        training = read_json(directory / "training" / "TRAINING_SUCCESS.json")
        evaluation = read_json(directory / "evaluation" / "EVALUATION_SUCCESS.json")
        _verify_identity(training, config, seed, training["provenance"])
        _verify_identity(evaluation, config, seed, training["provenance"])
        summary = training["training_summary"]
        if (training["status"] != "complete" or evaluation["status"] != "complete"
                or not summary["hit_wall_clock_limit"] or summary["node_budget"] is not None
                or summary["active_training_seconds"] < config["training_wall_clock_seconds"]):
            raise RuntimeError(f"Seed {seed} has not completed the full training/evaluation protocol")
        manifest = verify_training_artifacts(directory / "training", training)
        rows = evaluation["metrics"]
        if len(rows) != len(manifest) or not rows or sum(r["is_final"] for r in rows) != 1:
            raise RuntimeError(f"Seed {seed} has an incomplete evaluation")
        if sha256(directory / "evaluation" / "checkpoint_metrics.csv") != evaluation["checkpoint_metrics_sha256"]:
            raise RuntimeError(f"Seed {seed} metrics changed")
        for row, checkpoint in zip(rows, manifest):
            if (any(row.get(k) != v for k, v in checkpoint.items())
                    or row["seed"] != seed or row["config_sha256"] != digest_config(config)
                    or row["source_sha256"] != training["provenance"]["source_sha256"]
                    or sha256(directory / "evaluation" / row["weights_path"]) != row["weights_sha256"]
                    or read_json(directory / "evaluation" / f"{row['checkpoint_id']}.json") != row):
                raise RuntimeError(f"Seed {seed} evaluated artifacts changed")
        provenance = training["provenance"]
        sources.add(provenance["source_sha256"])
        runtimes.add((provenance["python_version"], tuple(sorted(provenance["packages"].items()))))
        metrics.extend(rows)
        endpoint = next(row for row in rows if row["is_final"])
        endpoints.append({**endpoint, "training_peak_rss_mib": training["peak_rss_mib"],
                          "evaluation_peak_rss_mib": evaluation["peak_rss_mib"],
                          "budget_overshoot_seconds": summary["budget_overshoot_seconds"]})
    if len(sources) != 1 or len(runtimes) != 1:
        raise RuntimeError("Cannot aggregate seeds from different source snapshots or runtimes")
    result = {
        "experiment_id": config["experiment_id"], "experiment_name": config["experiment_name"],
        "smoke": smoke, "num_seeds": len(SEEDS), "seeds": list(SEEDS),
        "training_seconds_per_seed": config["training_wall_clock_seconds"],
        "config_sha256": digest_config(config), "source_sha256": next(iter(sources)),
        "endpoint_statistics": {
            key: statistics([row[key] for row in endpoints]) for key in (
                "neural_exploitability", "empirical_reservoir_exploitability", "distillation_gap",
                "nodes_touched", "active_training_seconds", "budget_overshoot_seconds",
                "training_peak_rss_mib", "evaluation_peak_rss_mib",
            )
        },
        "endpoints": endpoints,
    }
    analysis = Path(root) / "analysis"
    write_csv(analysis / "checkpoint_metrics.csv", metrics)
    write_csv(analysis / "seed_endpoints.csv", endpoints)
    write_json(analysis / "summary.json", result)
    for axis, label, scale in (("active_training_seconds", "Active training hours", 3600),
                               ("nodes_touched", "Sampled training nodes (millions)", 1e6)):
        fig, ax = plt.subplots(figsize=(8, 5))
        for seed in SEEDS:
            rows = [r for r in metrics if r["seed"] == seed]
            ax.plot([r[axis] / scale for r in rows],
                    [r["neural_exploitability"] for r in rows], marker="o", label=str(seed))
        ax.set(xlabel=label, ylabel="Exact neural-policy exploitability",
               title="Chance-corrected ESCHER — five seeds" + (" (smoke)" if smoke else ""))
        ax.legend(title="Seed")
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(analysis / f"exploitability_by_{axis}.png", dpi=180)
        plt.close(fig)
    return result


def main(*, config_builder=build_config, description=__doc__) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--stage", choices=("train", "evaluate", "aggregate", "all"), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stage != "aggregate" and args.seed is None:
        parser.error("--seed is required for train, evaluate and all")
    if args.stage == "aggregate" and args.seed is not None:
        parser.error("aggregate always requires all five seeds; omit --seed")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.stage in ("train", "all"):
        run_training(args.output_root, args.seed, smoke=args.smoke, config_builder=config_builder)
    if args.stage in ("evaluate", "all"):
        run_evaluation(args.output_root, args.seed, smoke=args.smoke, config_builder=config_builder)
    if args.stage == "aggregate":
        aggregate(args.output_root, smoke=args.smoke, config_builder=config_builder)


if __name__ == "__main__":
    main()
