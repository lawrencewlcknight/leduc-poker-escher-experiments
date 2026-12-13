#!/usr/bin/env bash
# Default is local preparation; run uploads the snapshot and submits production directly.
set -Eeuo pipefail
ACTION="${1:-dry-run}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"

if [[ "$ACTION" == "dry-run" ]]; then
  : "${PROJECT_ID:?Set PROJECT_ID}"
  : "${REGION:?Set REGION}"
  : "${BUCKET:?Set BUCKET}"
  : "${SA_EMAIL:?Set SA_EMAIL}"
  RUN_ID="${RUN_ID:-exp51-chance-$(date -u '+%Y%m%d-%H%M%S')}"
  PREPARED_DIR="${PREPARED_DIR:-/tmp/$RUN_ID}"
  if [[ "$BUCKET" == gs://* ]]; then BUCKET_ROOT="${BUCKET%/}"; else BUCKET_ROOT="gs://${BUCKET%/}"; fi
  "$PYTHON" "$SCRIPT_DIR/escher_chance_corrected_36h_batch.py" \
    --output-dir "$PREPARED_DIR" --run-id "$RUN_ID" \
    --project-id "$PROJECT_ID" --region "$REGION" \
    --bucket-root "$BUCKET_ROOT" --service-account "$SA_EMAIL" \
    --max-run-seconds "${MAX_RUN_SECONDS:-259200}"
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
  "$PYTHON" - "$PREPARED_DIR" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
metadata = json.loads((root / "launch.json").read_text())
expected = {"source.tar.gz": metadata["archive_sha256"],
            "production_job.json": metadata["job_sha256"]["production_job.json"]}
for name, checksum in expected.items():
    if hashlib.sha256((root / name).read_bytes()).hexdigest() != checksum:
        raise SystemExit(f"Prepared {name} changed: prepare a new snapshot")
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
