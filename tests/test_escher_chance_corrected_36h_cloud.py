"""Validate the five-worker Batch allocation and launcher without cloud spending."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "exp51_batch", ROOT / "gcp/escher_chance_corrected_36h_batch.py"
)
BATCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BATCH)
LAUNCHER = ROOT / "gcp/run_escher_chance_corrected_36h.sh"


def arguments(tmp_path):
    return argparse.Namespace(
        output_dir=tmp_path / "prepared", run_id="exp51-test", project_id="test-project",
        region="europe-west1", bucket_root="gs://test-bucket", service_account="test@example.invalid",
        max_run_seconds=259200,
    )


def test_prepared_snapshot_and_exact_vm_resources(tmp_path):
    args = arguments(tmp_path)
    metadata = BATCH.prepare(args)
    assert metadata["training_seconds_per_seed"] == 129600
    assert metadata["seeds"] == [1234, 2025, 31415, 27182, 16180]
    archive = args.output_dir / "source.tar.gz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == metadata["archive_sha256"]
    with tarfile.open(archive) as handle:
        assert BATCH.MODULE.replace(".", "/") + ".py" in handle.getnames()
        snapshot = json.load(handle.extractfile("SOURCE_SNAPSHOT.json"))
        assert snapshot["experiment_id"] == 51
        for name, record in snapshot["files"].items():
            assert hashlib.sha256(handle.extractfile(name).read()).hexdigest() == record["sha256"]
    for filename, tasks in (("smoke_job.json", 1), ("production_job.json", 5)):
        path = args.output_dir / filename
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["job_sha256"][filename]
        job = json.loads(path.read_text())
        group = job["taskGroups"][0]
        assert group["taskCount"] == group["parallelism"] == tasks
        assert group["taskCountPerNode"] == 1
        spec = group["taskSpec"]
        assert spec["computeResource"] == {"cpuMilli": 4000, "memoryMib": 14336}
        assert spec["maxRetryCount"] == 0
        assert spec["maxRunDuration"] == ("7200s" if tasks == 1 else "259200s")
        policy = job["allocationPolicy"]["instances"][0]["policy"]
        assert policy["machineType"] == "n2-standard-4"
        assert policy["provisioningModel"] == "STANDARD"
        script = spec["runnables"][0]["script"]["text"]
        assert '--stage train --seed "$SEED"' in script
        assert '--stage evaluate --seed "$SEED"' in script
        assert ("--smoke" in script) == (tasks == 1)
        assert 'SEEDS=(1234 2025 31415 27182 16180)' in script or tasks == 1
        assert 'sha256sum --check --strict' in script
        assert 'while sleep 300' in script
        assert 'trap finish EXIT' in script
        worker = tmp_path / f"worker-{tasks}.sh"
        worker.write_text(script)
        subprocess.run(["bash", "-n", str(worker)], check=True)
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    with pytest.raises(ValueError, match="empty directory"):
        BATCH.prepare(args)


def test_task_ceiling_cannot_truncate_training_and_fitting(tmp_path):
    args = arguments(tmp_path)
    args.max_run_seconds = 129600
    with pytest.raises(ValueError, match="must exceed"):
        BATCH.prepare(args)


def test_launcher_refuses_production_without_matching_successful_smoke(tmp_path):
    args = arguments(tmp_path)
    metadata = BATCH.prepare(args)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    mock = bin_dir / "gcloud"
    mock.write_text('''#!/usr/bin/env bash
echo "$*" >> "$CALL_LOG"
if [[ "$*" == *"value(status.state)"* ]]; then echo "$MOCK_STATE";
elif [[ "$*" == *"value(labels.source-sha)"* ]]; then echo "$MOCK_SOURCE";
elif [[ "$*" == *"jobs submit"* ]]; then echo SUBMITTED;
else exit 20; fi
''')
    mock.chmod(0o755)
    log = tmp_path / "calls.txt"
    env = dict(os.environ, PREPARED_DIR=str(args.output_dir), PYTHON=sys.executable,
               PATH=str(bin_dir) + os.pathsep + os.environ["PATH"], CALL_LOG=str(log),
               MOCK_STATE="RUNNING", MOCK_SOURCE=metadata["archive_sha256"][:32])
    for state, source in (("RUNNING", metadata["archive_sha256"][:32]),
                          ("SUCCEEDED", "wrong-source")):
        env.update(MOCK_STATE=state, MOCK_SOURCE=source)
        result = subprocess.run(["bash", str(LAUNCHER), "run"], env=env, capture_output=True, text=True)
        assert result.returncode != 0
        assert "must succeed" in result.stderr
        assert "jobs submit" not in log.read_text()
    env.update(MOCK_STATE="SUCCEEDED", MOCK_SOURCE=metadata["archive_sha256"][:32])
    result = subprocess.run(["bash", str(LAUNCHER), "run"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "jobs submit exp51-test-train" in log.read_text()
    # A changed VM/worker config must not bypass the prepared smoke contract.
    (args.output_dir / "production_job.json").write_text("{}")
    before = log.read_text()
    result = subprocess.run(["bash", str(LAUNCHER), "run"], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "changed" in result.stderr
    assert log.read_text() == before
