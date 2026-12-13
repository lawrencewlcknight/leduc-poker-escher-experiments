#!/usr/bin/env bash
# Default is local preparation; run uploads the snapshot and submits production directly.
set -Eeuo pipefail
ACTION="${1:-dry-run}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"

if [[ "$ACTION" == "dry-run" ]]; then
  RUN_ID="${RUN_ID:-exp51-chance-$(date -u '+%Y%m%d-%H%M%S')}"
  PREPARED_DIR="${PREPARED_DIR:-/tmp/$RUN_ID}"
  # The builder owns the Praxis defaults and rejects conflicting old settings.
  FLAGS=(--output-dir "$PREPARED_DIR" --run-id "$RUN_ID" --max-run-seconds "${MAX_RUN_SECONDS:-259200}")
  if [[ -n "${PROJECT_ID:-}" ]]; then FLAGS+=(--project-id "$PROJECT_ID"); fi
  if [[ -n "${REGION:-}" ]]; then FLAGS+=(--region "$REGION"); fi
  if [[ -n "${SA_EMAIL:-}" ]]; then FLAGS+=(--service-account "$SA_EMAIL"); fi
  if [[ -n "${BUCKET:-}" ]]; then
    if [[ "$BUCKET" == gs://* ]]; then BUCKET_ROOT="${BUCKET%/}"; else BUCKET_ROOT="gs://${BUCKET%/}"; fi
    FLAGS+=(--bucket-root "$BUCKET_ROOT")
  fi
  "$PYTHON" "$SCRIPT_DIR/escher_chance_corrected_36h_batch.py" "${FLAGS[@]}"
  echo "Prepared only; no cloud resources were created."
  echo "Set PREPARED_DIR=$PREPARED_DIR for run, status and download."
  exit 0
fi

: "${PREPARED_DIR:?Set PREPARED_DIR to the directory returned by dry-run}"
MANIFEST="$PREPARED_DIR/launch.json"
[[ -f "$MANIFEST" ]] || { echo "Missing prepared launch.json" >&2; exit 2; }
field() {
  "$PYTHON" - "$MANIFEST" "$1" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as handle:
    print(json.load(handle)[sys.argv[2]])
PY
}
PROJECT_ID="$(field project_id)"
REGION="$(field region)"
PRODUCTION_JOB="$(field production_job)"
REMOTE_ROOT="$(field remote_root)"
SOURCE_URI="$(field source_uri)"

verify_snapshot() {
  "$PYTHON" - "$PREPARED_DIR" "$SCRIPT_DIR" <<'PY'
import hashlib, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(sys.argv[2]).parent))
from gcp.escher_chance_corrected_36h_batch import EXPERIMENT_ID, MODULE, validate_cloud_target
root = pathlib.Path(sys.argv[1])
metadata = json.loads((root / "launch.json").read_text())
if metadata["experiment_id"] != EXPERIMENT_ID or metadata.get("worker_module", MODULE) != MODULE:
    raise SystemExit(f"Prepared bundle belongs to a different experiment; expected Experiment {EXPERIMENT_ID}")
validate_cloud_target(metadata["project_id"], metadata["region"], metadata["remote_root"],
                      metadata["service_account"])
expected = {"source.tar.gz": metadata["archive_sha256"],
            "production_job.json": metadata["job_sha256"]["production_job.json"]}
for name, checksum in expected.items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != checksum:
        raise SystemExit(f"Prepared {name} changed: prepare a new snapshot")
allocation = json.loads((root / "production_job.json").read_text())["allocationPolicy"]
if (allocation.get("location", {}).get("allowedLocations") != [f"regions/{metadata['region']}"]
        or allocation.get("serviceAccount", {}).get("email") != metadata["service_account"]):
    raise SystemExit("Prepared job has the wrong compute region or service account: prepare a new snapshot")
PY
}

case "$ACTION" in
  run)
    verify_snapshot
    gcloud storage cp "$PREPARED_DIR/source.tar.gz" "$SOURCE_URI"
    gcloud storage cp "$MANIFEST" "$REMOTE_ROOT/source/launch.json"
    gcloud batch jobs submit "$PRODUCTION_JOB" --project "$PROJECT_ID" \
      --location "$REGION" --config "$PREPARED_DIR/production_job.json"
    echo "Submitted five seeds, 36 active training hours each, one n2-standard-4 per seed."
    echo "Artifacts: $REMOTE_ROOT/production/"
    ;;
  status)
    gcloud batch jobs list --project "$PROJECT_ID" --location "$REGION" \
      --filter="name:$(field run_id)" --format='table(name.basename(),status.state,createTime)'
    echo "Artifacts: $REMOTE_ROOT/"
    ;;
  download)
    RESULTS_DIR="${RESULTS_DIR:-$PREPARED_DIR/results}"
    mkdir -p "$RESULTS_DIR"
    gcloud storage rsync --recursive "$REMOTE_ROOT/production" "$RESULTS_DIR"
    echo "Downloaded to $RESULTS_DIR"
    echo "Using the project Python environment, aggregate all five completed seeds with:"
    echo "python -m experiments.leduc_poker.escher_chance_corrected_36h.run --stage aggregate --output-root \"$RESULTS_DIR\""
    ;;
  *)
    echo "Usage: bash $0 [dry-run|run|status|download]" >&2
    exit 2
    ;;
esac
