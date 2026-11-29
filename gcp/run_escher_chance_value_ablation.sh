#!/usr/bin/env bash
# Freeze the current source; smoke-test that exact snapshot before production.
set -Eeuo pipefail

ACTION="${1:-dry-run}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"

if [[ "$ACTION" == "dry-run" ]]; then
  : "${PROJECT_ID:?Set PROJECT_ID}"
  : "${REGION:?Set REGION}"
  : "${BUCKET:?Set BUCKET}"
  : "${SA_EMAIL:?Set SA_EMAIL}"
  RUN_ID="${RUN_ID:-exp50-chance-$(date -u '+%Y%m%d-%H%M%S')}"
  PREPARED_DIR="${PREPARED_DIR:-/tmp/$RUN_ID}"
  if [[ "$BUCKET" == gs://* ]]; then BUCKET_ROOT="${BUCKET%/}"; else BUCKET_ROOT="gs://${BUCKET%/}"; fi
  "$PYTHON" "$SCRIPT_DIR/escher_chance_value_ablation_batch.py" \
    --output-dir "$PREPARED_DIR" --run-id "$RUN_ID" \
    --project-id "$PROJECT_ID" --region "$REGION" \
    --bucket-root "$BUCKET_ROOT" --service-account "$SA_EMAIL" \
    --seed "${SEED:-1234}" --max-run-seconds "${MAX_RUN_SECONDS:-129600}"
  echo "Prepared only; no cloud resources were created."
  echo "Set PREPARED_DIR=$PREPARED_DIR for smoke-cloud, status, run and download."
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
SMOKE_JOB="$(field smoke_job)"
PRODUCTION_JOB="$(field production_job)"
REMOTE_ROOT="$(field remote_root)"
SOURCE_URI="$(field source_uri)"
SOURCE_SHA="$(field archive_sha256)"

verify_snapshot() {
  "$PYTHON" - "$PREPARED_DIR/source.tar.gz" "$SOURCE_SHA" <<'PY'
import hashlib, pathlib, sys
actual = hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest()
if actual != sys.argv[2]:
    raise SystemExit("Prepared archive changed: prepare and smoke a new snapshot")
PY
}

case "$ACTION" in
  smoke-cloud)
    verify_snapshot
    gcloud storage cp "$PREPARED_DIR/source.tar.gz" "$SOURCE_URI"
    gcloud storage cp "$MANIFEST" "$REMOTE_ROOT/source/launch.json"
    gcloud batch jobs submit "$SMOKE_JOB" --project "$PROJECT_ID" \
      --location "$REGION" --config "$PREPARED_DIR/smoke_job.json"
    echo "Smoke submitted. Use status; run will require its successful completion."
    ;;
  run)
    verify_snapshot
    SMOKE_STATE="$(gcloud batch jobs describe "$SMOKE_JOB" --project "$PROJECT_ID" \
      --location "$REGION" --format='value(status.state)')"
    SMOKE_SOURCE="$(gcloud batch jobs describe "$SMOKE_JOB" --project "$PROJECT_ID" \
      --location "$REGION" --format='value(labels.source-sha)')"
    [[ "$SMOKE_STATE" == "SUCCEEDED" && "$SMOKE_SOURCE" == "${SOURCE_SHA:0:32}" ]] || {
      echo "The smoke job for this exact source snapshot must succeed before production." >&2
      exit 1
    }
    gcloud batch jobs submit "$PRODUCTION_JOB" --project "$PROJECT_ID" \
      --location "$REGION" --config "$PREPARED_DIR/production_job.json"
    echo "Submitted two isolated tasks: seed $(field seed), baseline and chance correction."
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
    echo "Using the project Python 3.9 environment, aggregate with:"
    echo "python -m experiments.leduc_poker.escher_chance_value_ablation.run --stage aggregate --seed $(field seed) --output-root \"$RESULTS_DIR\""
    ;;
  *)
    echo "Usage: bash $0 [dry-run|smoke-cloud|status|run|download]" >&2
    exit 2
    ;;
esac
