#!/usr/bin/env python3
"""Prepare Experiment 51: five independent n2-standard-4 workers, 36 hours each."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.leduc_poker.escher_chance_corrected_36h.config import (
    EXPERIMENT_ID, MACHINE_TYPE, SEEDS, TRAINING_SECONDS,
)
from gcp.escher_chance_value_ablation_batch import freeze_source

MODULE = "experiments.leduc_poker.escher_chance_corrected_36h.run"
MAX_RUN_SECONDS = 72 * 3600
PROJECT_ID = "praxis-citron-391817"
REGION = "us-central1"
# This existing bucket remains in europe-west1; REGION controls compute only.
BUCKET_ROOT = f"gs://{PROJECT_ID}-leduc-poker-escher-results"
SERVICE_ACCOUNT = f"leduc-escher-runner@{PROJECT_ID}.iam.gserviceaccount.com"


def validate_cloud_target(project_id: str, region: str, bucket_root: str,
                          service_account: str, *, experiment_id: int = EXPERIMENT_ID) -> None:
    """Reject stale environment settings and prepared launches for other targets."""
    expected = {"project_id": PROJECT_ID, "region": REGION, "service_account": SERVICE_ACCOUNT}
    actual = {"project_id": project_id, "region": region, "service_account": service_account}
    for name, value in expected.items():
        if actual[name] != value:
            raise ValueError(f"Experiment {experiment_id} requires {name}={value}; prepare a new snapshot")
    if bucket_root.rstrip("/") != BUCKET_ROOT and not bucket_root.startswith(BUCKET_ROOT + "/"):
        raise ValueError(f"Experiment {experiment_id} requires the existing europe-west1 bucket {BUCKET_ROOT}; "
                         "prepare a new snapshot")


def worker_script(metadata: dict) -> str:
    q = shlex.quote
    experiment = f"exp{int(metadata['experiment_id'])}"
    module = metadata.get("worker_module", MODULE)
    return f'''#!/usr/bin/env bash
set -Eeuo pipefail
export DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export CUDA_VISIBLE_DEVICES="" TF_CPP_MIN_LOG_LEVEL=1
export TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/{experiment}-matplotlib XDG_CACHE_HOME=/tmp/{experiment}-cache
export UV_CACHE_DIR=/tmp/{experiment}-uv-cache UV_PYTHON_INSTALL_DIR=/tmp/{experiment}-uv-python
SEEDS=({' '.join(str(s) for s in SEEDS)})
TASK_INDEX="${{BATCH_TASK_INDEX:?Missing Batch task index}}"
[[ "$TASK_INDEX" =~ ^[0-{len(SEEDS) - 1}]$ ]] || {{ echo "Invalid task index" >&2; exit 2; }}
SEED="${{SEEDS[$TASK_INDEX]}}"
WORK_ROOT="/workspace/{experiment}-seed-$SEED"
REPOSITORY="$WORK_ROOT/repository"
OUTPUT_ROOT="$WORK_ROOT/output"
SEED_DIR="$OUTPUT_ROOT/seed_$SEED"
REMOTE_ROOT={q(metadata['remote_root'] + '/production')}
SOURCE_URI={q(metadata['source_uri'])}
SOURCE_SHA256={q(metadata['archive_sha256'])}
if command -v sudo >/dev/null 2>&1; then SUDO=sudo; else SUDO=; fi
$SUDO apt-get update
$SUDO apt-get install -y curl ca-certificates python3 python3-venv python3-dev build-essential util-linux
mkdir -p "$REPOSITORY" "$SEED_DIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
UPLOAD_PID=""
sync_outputs() {{
  (
    flock -x 9
    gcloud storage rsync --recursive --exclude='.*[.]tmp$' "$SEED_DIR" "$REMOTE_ROOT/seed_$SEED"
  ) 9>"$WORK_ROOT/upload.lock"
}}
finish() {{
  exit_status=$?
  trap - EXIT
  if [[ -n "$UPLOAD_PID" ]]; then
    kill "$UPLOAD_PID" 2>/dev/null || true
    wait "$UPLOAD_PID" 2>/dev/null || true
  fi
  if ! sync_outputs; then
    [[ "$exit_status" -ne 0 ]] || exit_status=1
  fi
  exit "$exit_status"
}}
trap finish EXIT
gcloud storage cp "$SOURCE_URI" "$WORK_ROOT/source.tar.gz"
echo "$SOURCE_SHA256  $WORK_ROOT/source.tar.gz" | sha256sum --check --strict
tar -xzf "$WORK_ROOT/source.tar.gz" -C "$REPOSITORY"
cp "$REPOSITORY/SOURCE_SNAPSHOT.json" "$SEED_DIR/SOURCE_SNAPSHOT.json"
printf '%s\\n' "$SOURCE_SHA256" > "$SEED_DIR/source_archive_sha256.txt"
curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/tmp/{experiment}-uv-bin UV_NO_MODIFY_PATH=1 sh
export PATH="/tmp/{experiment}-uv-bin:$PATH"
uv python install 3.9
uv venv --python 3.9 --seed "$WORK_ROOT/venv"
source "$WORK_ROOT/venv/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install --no-cache-dir --no-build-isolation -r "$REPOSITORY/requirements.txt"
python -m pip install --no-cache-dir --no-build-isolation -e "$REPOSITORY"
python -m pip check
python -m pip freeze > "$SEED_DIR/runtime_packages.txt"
python --version > "$SEED_DIR/python_version.txt"
python - "$SEED_DIR/host.json" <<'PY'
import json, os, pathlib, platform, psutil, sys
pathlib.Path(sys.argv[1]).write_text(json.dumps({{
    "hostname": platform.node(), "platform": platform.platform(),
    "logical_cpus": os.cpu_count(), "memory_bytes": psutil.virtual_memory().total,
    "expected_machine_type": "{MACHINE_TYPE}",
    "thread_environment": {{k: os.environ[k] for k in (
        "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}},
}}, indent=2) + "\\n")
PY
curl --fail --silent --show-error --retry 3 -H 'Metadata-Flavor: Google' \\
  http://metadata.google.internal/computeMetadata/v1/instance/machine-type > "$SEED_DIR/machine_type.txt"
[[ "$(cat "$SEED_DIR/machine_type.txt")" == */{MACHINE_TYPE} ]] || {{ echo "Wrong VM type" >&2; exit 2; }}
(
  while sleep 300; do
    sync_outputs || echo "Periodic artifact upload failed; final upload will retry" >&2
  done
) &
UPLOAD_PID=$!
cd "$REPOSITORY"
python -m {module} --stage train --seed "$SEED" --output-root "$OUTPUT_ROOT"
# A fresh process releases the learner's TensorFlow/replay memory before fitting policies.
python -m {module} --stage evaluate --seed "$SEED" --output-root "$OUTPUT_ROOT"
'''


def build_job(metadata: dict) -> dict:
    duration = int(metadata["max_run_seconds"])
    if duration <= TRAINING_SECONDS:
        raise ValueError("The task ceiling must allow installation, checkpoint I/O and deferred fitting")
    tasks = len(SEEDS)
    return {
        "taskGroups": [{
            "taskSpec": {
                "runnables": [{"script": {"text": worker_script(metadata)}}],
                "computeResource": {"cpuMilli": 4000, "memoryMib": 14336},
                "maxRetryCount": 0, "maxRunDuration": f"{duration}s",
            },
            "taskCount": tasks, "parallelism": tasks, "taskCountPerNode": 1,
        }],
        "allocationPolicy": {
            "location": {"allowedLocations": [f"regions/{metadata['region']}"]},
            "serviceAccount": {"email": metadata["service_account"]},
            "instances": [{"policy": {
                "machineType": MACHINE_TYPE, "provisioningModel": "STANDARD",
                "bootDisk": {"sizeGb": 100, "type": "pd-balanced"},
            }}],
        },
        "logsPolicy": {"destination": "CLOUD_LOGGING"},
        "labels": {"experiment": metadata.get("experiment_label", "escher-chance-36h"), "stage": "train",
                   "source-sha": metadata["archive_sha256"][:32]},
    }


def prepare(args: argparse.Namespace, *, experiment_id: int = EXPERIMENT_ID,
            module: str = MODULE, experiment_label: str = "escher-chance-36h") -> dict:
    validate_cloud_target(args.project_id, args.region, args.bucket_root, args.service_account,
                          experiment_id=experiment_id)
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,28}[a-z0-9]", args.run_id):
        raise ValueError("run-id must be 2-30 lowercase letters, digits or hyphens")
    if not args.bucket_root.startswith("gs://"):
        raise ValueError("bucket-root must begin with gs://")
    if args.max_run_seconds <= TRAINING_SECONDS:
        raise ValueError("max-run-seconds must exceed the 36-hour active training budget")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty directory to preserve prepared source snapshots")
    frozen = freeze_source(ROOT, output / "source.tar.gz", experiment_id=experiment_id,
                           required_module=module)
    remote_root = args.bucket_root.rstrip("/") + "/" + args.run_id
    metadata = {
        **frozen, "experiment_id": experiment_id, "run_id": args.run_id,
        "worker_module": module, "experiment_label": experiment_label,
        "project_id": args.project_id, "region": args.region,
        "service_account": args.service_account, "seeds": list(SEEDS),
        "machine_type": MACHINE_TYPE, "training_seconds_per_seed": TRAINING_SECONDS,
        "max_run_seconds": args.max_run_seconds, "remote_root": remote_root,
        "source_uri": remote_root + "/source/source.tar.gz",
        "production_job": args.run_id + "-train",
    }
    path = output / "production_job.json"
    path.write_text(json.dumps(build_job(metadata), indent=2) + "\n")
    metadata["job_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    (output / "launch.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main(*, experiment_id: int = EXPERIMENT_ID, module: str = MODULE,
         experiment_label: str = "escher-chance-36h", description: str = __doc__) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--project-id", default=PROJECT_ID)
    parser.add_argument("--region", default=REGION)
    parser.add_argument("--bucket-root", default=BUCKET_ROOT)
    parser.add_argument("--service-account", default=SERVICE_ACCOUNT)
    parser.add_argument("--max-run-seconds", type=int, default=MAX_RUN_SECONDS)
    args = parser.parse_args()
    try:
        metadata = prepare(args, experiment_id=experiment_id, module=module,
                           experiment_label=experiment_label)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({k: v for k, v in metadata.items() if k != "snapshot_manifest"}, indent=2))


if __name__ == "__main__":
    main()
