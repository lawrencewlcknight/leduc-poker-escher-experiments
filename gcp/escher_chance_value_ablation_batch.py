#!/usr/bin/env python3
"""Prepare a frozen working-tree snapshot and paired Experiment 50 Batch jobs."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shlex
import subprocess
import tarfile
from datetime import datetime, timezone
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
MODULE = "experiments.leduc_poker.escher_chance_value_ablation.run"
ARMS = ("baseline", "chance_expectation")
SOURCE_DIRECTORIES = ("escher_poker", "experiments", "gcp")
ROOT_SOURCE_FILES = (
    "requirements.txt", "requirements-dev.txt", "pyproject.toml", "runtime.txt", "project.toml", ".python-version",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_files(root: Path) -> list[Path]:
    """Use a positive allowlist; never package results, .git, or credentials."""
    paths = [root / name for name in ROOT_SOURCE_FILES if (root / name).is_file()]
    for directory in SOURCE_DIRECTORIES:
        for path in (root / directory).rglob("*"):
            relative = path.relative_to(root)
            if path.suffix not in {".py", ".sh"}:
                continue
            if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
                continue
            if path.is_symlink():
                raise ValueError(f"Source symlinks must be reviewed explicitly: {relative}")
            if path.is_file():
                paths.append(path)
    return sorted(paths)


def freeze_source(
    root: Path, destination: Path, *, experiment_id: int = 50,
    required_module: str = MODULE,
) -> dict:
    required = root / (required_module.replace(".", "/") + ".py")
    if not required.is_file():
        raise ValueError(f"Experiment {experiment_id} run.py must exist before preparing its source snapshot")
    payloads = {str(path.relative_to(root)): path.read_bytes() for path in source_files(root)}
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--", *SOURCE_DIRECTORIES, *ROOT_SOURCE_FILES],
        cwd=root, text=True,
    ).splitlines()
    manifest = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository_commit": commit,
        "source_kind": "working_tree_snapshot_including_uncommitted_source",
        "working_tree_status": status,
        "files": {
            name: {"sha256": sha256(data), "size_bytes": len(data)}
            for name, data in payloads.items()
        },
    }
    payloads["SOURCE_SNAPSHOT.json"] = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode()
    with tarfile.open(destination, "w:gz") as archive:
        for name, data in payloads.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            entry.mode = 0o755 if name.endswith(".sh") else 0o644
            entry.mtime = 0
            archive.addfile(entry, io.BytesIO(data))
    return {
        "archive_name": destination.name,
        "archive_sha256": sha256(destination.read_bytes()),
        "snapshot_manifest": manifest,
    }


def _q(value: object) -> str:
    return shlex.quote(str(value))


def worker_script(metadata: dict, *, smoke: bool) -> str:
    stage = "smoke" if smoke else "production"
    smoke_argument = " --smoke" if smoke else ""
    return f'''#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=1
export MPLCONFIGDIR=/tmp/exp50-matplotlib XDG_CACHE_HOME=/tmp/exp50-cache
export UV_CACHE_DIR=/tmp/exp50-uv-cache UV_PYTHON_INSTALL_DIR=/tmp/exp50-uv-python
ARMS=(baseline chance_expectation)
TASK_INDEX="${{BATCH_TASK_INDEX:?Missing Batch task index}}"
[[ "$TASK_INDEX" =~ ^[01]$ ]] || {{ echo "Invalid task index" >&2; exit 2; }}
ARM="${{ARMS[$TASK_INDEX]}}"
WORK_ROOT="/workspace/exp50-$ARM"
REPOSITORY="$WORK_ROOT/repository"
OUTPUT_ROOT="$WORK_ROOT/output"
REMOTE_ROOT={_q(metadata['remote_root'] + '/' + stage)}
SOURCE_URI={_q(metadata['source_uri'])}
SOURCE_SHA256={_q(metadata['archive_sha256'])}
if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y curl ca-certificates python3 python3-venv python3-dev build-essential
mkdir -p "$REPOSITORY" "$OUTPUT_ROOT/$ARM" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
gcloud storage cp "$SOURCE_URI" "$WORK_ROOT/source.tar.gz"
echo "$SOURCE_SHA256  $WORK_ROOT/source.tar.gz" | sha256sum --check --strict
tar -xzf "$WORK_ROOT/source.tar.gz" -C "$REPOSITORY"
cp "$REPOSITORY/SOURCE_SNAPSHOT.json" "$OUTPUT_ROOT/$ARM/SOURCE_SNAPSHOT.json"
printf '%s\n' "$SOURCE_SHA256" > "$OUTPUT_ROOT/$ARM/source_archive_sha256.txt"
upload_outputs() {{
  exit_status=$?
  trap - EXIT
  if ! gcloud storage rsync --recursive "$OUTPUT_ROOT/$ARM" "$REMOTE_ROOT/$ARM"; then
    [[ "$exit_status" -ne 0 ]] || exit_status=1
  fi
  exit "$exit_status"
}}
trap upload_outputs EXIT
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/tmp/exp50-uv-bin UV_NO_MODIFY_PATH=1 sh
export PATH="/tmp/exp50-uv-bin:$PATH"
uv python install 3.9
uv venv --python 3.9 --seed "$WORK_ROOT/venv"
source "$WORK_ROOT/venv/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-cache-dir --no-build-isolation -r "$REPOSITORY/requirements.txt"
python -m pip install --no-cache-dir --no-build-isolation -e "$REPOSITORY"
python -m pip check
python -m pip freeze > "$OUTPUT_ROOT/$ARM/runtime_packages.txt"
python --version > "$OUTPUT_ROOT/$ARM/python_version.txt"
cd "$REPOSITORY"
python -m {MODULE} --stage all --arm "$ARM" --seed {int(metadata['seed'])} --output-root "$OUTPUT_ROOT"{smoke_argument}
'''


def build_job(metadata: dict, *, smoke: bool) -> dict:
    return {
        "taskGroups": [{
            "taskSpec": {
                "runnables": [{"script": {"text": worker_script(metadata, smoke=smoke)}}],
                "computeResource": {"cpuMilli": 8000, "memoryMib": 30000},
                "maxRetryCount": 0,
                "maxRunDuration": f"{7200 if smoke else metadata['max_run_seconds']}s",
            },
            "taskCount": 2, "parallelism": 2, "taskCountPerNode": 1,
        }],
        "allocationPolicy": {
            "serviceAccount": {"email": metadata["service_account"]},
            "instances": [{"policy": {
                "machineType": "n2-standard-8", "provisioningModel": "STANDARD",
                "bootDisk": {"sizeGb": 100, "type": "pd-balanced"},
            }}],
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "labels": {
            "experiment": "escher-chance-value", "stage": "smoke" if smoke else "paired",
            "source-sha": metadata["archive_sha256"][:32],
        },
    }


def prepare(args: argparse.Namespace) -> dict:
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,28}[a-z0-9]", args.run_id):
        raise ValueError("run-id must be 2-30 lowercase letters, digits or hyphens")
    if not args.bucket_root.startswith("gs://"):
        raise ValueError("bucket-root must begin with gs://")
    if args.seed < 0 or args.max_run_seconds <= 0:
        raise ValueError("seed must be non-negative and max-run-seconds positive")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty output directory to preserve prepared source snapshots")
    frozen = freeze_source(REPOSITORY_ROOT, output / "source.tar.gz")
    remote_root = args.bucket_root.rstrip("/") + "/" + args.run_id
    metadata = {
        **frozen, "run_id": args.run_id, "project_id": args.project_id,
        "region": args.region, "service_account": args.service_account,
        "seed": args.seed, "max_run_seconds": args.max_run_seconds,
        "remote_root": remote_root, "source_uri": remote_root + "/source/source.tar.gz",
        "smoke_job": args.run_id + "-smoke", "production_job": args.run_id + "-paired",
        "arms": list(ARMS),
    }
    for filename, value in (
        ("launch.json", metadata),
        ("smoke_job.json", build_job(metadata, smoke=True)),
        ("production_job.json", build_job(metadata, smoke=False)),
    ):
        (output / filename).write_text(json.dumps(value, indent=2) + "\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--project-id", required=True)
    parser.add_argument("--region", required=True)
    parser.add_argument("--bucket-root", required=True)
    parser.add_argument("--service-account", required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-run-seconds", type=int, default=129600)
    args = parser.parse_args()
    try:
        metadata = prepare(args)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({k: v for k, v in metadata.items() if k != "snapshot_manifest"}, indent=2))


if __name__ == "__main__":
    main()
