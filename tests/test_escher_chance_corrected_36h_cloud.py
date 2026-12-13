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
@pytest.fixture(params=("escher_chance_corrected_36h", "escher_author_defaults_36h"),
                ids=("exp51", "exp52"))
def batch(request):
    spec = importlib.util.spec_from_file_location(request.param, ROOT / f"gcp/{request.param}_batch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def launcher(batch):
    return ROOT / "gcp" / f"run_{batch.MODULE.split('.')[-2]}.sh"


def arguments(tmp_path, batch):
    return argparse.Namespace(
        output_dir=tmp_path / "prepared", run_id=f"exp{batch.EXPERIMENT_ID}-test", project_id=batch.PROJECT_ID,
        region=batch.REGION, bucket_root=batch.BUCKET_ROOT, service_account=batch.SERVICE_ACCOUNT,
        max_run_seconds=259200,
    )


def test_prepared_snapshot_and_exact_vm_resources(tmp_path, batch):
    args = arguments(tmp_path, batch)
    metadata = batch.prepare(args)
    assert metadata["project_id"] == "praxis-citron-391817"
    assert metadata["region"] == "us-central1"
    assert metadata["remote_root"] == f"gs://praxis-citron-391817-leduc-poker-escher-results/{args.run_id}"
    assert metadata["training_seconds_per_seed"] == 129600
    assert metadata["seeds"] == [1234, 2025, 31415, 27182, 16180]
    archive = args.output_dir / "source.tar.gz"
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == metadata["archive_sha256"]
    with tarfile.open(archive) as handle:
        assert batch.MODULE.replace(".", "/") + ".py" in handle.getnames()
        snapshot = json.load(handle.extractfile("SOURCE_SNAPSHOT.json"))
        assert snapshot["experiment_id"] == batch.EXPERIMENT_ID
        for name, record in snapshot["files"].items():
            assert hashlib.sha256(handle.extractfile(name).read()).hexdigest() == record["sha256"]
    assert "smoke_job" not in metadata
    assert not (args.output_dir / "smoke_job.json").exists()
    assert set(metadata["job_sha256"]) == {"production_job.json"}
    path = args.output_dir / "production_job.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["job_sha256"][path.name]
    job = json.loads(path.read_text())
    assert job["allocationPolicy"]["location"] == {"allowedLocations": ["regions/us-central1"]}
    assert job["allocationPolicy"]["serviceAccount"]["email"] == (
        "leduc-escher-runner@praxis-citron-391817.iam.gserviceaccount.com"
    )
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == 5
    assert group["taskCountPerNode"] == 1
    spec = group["taskSpec"]
    assert spec["computeResource"] == {"cpuMilli": 4000, "memoryMib": 14336}
    assert spec["maxRetryCount"] == 0
    assert spec["maxRunDuration"] == "259200s"
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "n2-standard-4"
    assert policy["provisioningModel"] == "STANDARD"
    script = spec["runnables"][0]["script"]["text"]
    assert f'python -m {batch.MODULE} --stage train --seed "$SEED"' in script
    assert f'python -m {batch.MODULE} --stage evaluate --seed "$SEED"' in script
    assert "--smoke" not in script
    assert 'SEEDS=(1234 2025 31415 27182 16180)' in script
    assert 'sha256sum --check --strict' in script
    assert 'while sleep 300' in script
    assert 'trap finish EXIT' in script
    worker = tmp_path / "worker.sh"
    worker.write_text(script)
    subprocess.run(["bash", "-n", str(worker)], check=True)
    subprocess.run(["bash", "-n", str(launcher(batch))], check=True)
    with pytest.raises(ValueError, match="empty directory"):
        batch.prepare(args)


def test_task_ceiling_cannot_truncate_training_and_fitting(tmp_path, batch):
    args = arguments(tmp_path, batch)
    args.max_run_seconds = 129600
    with pytest.raises(ValueError, match="must exceed"):
        batch.prepare(args)


def test_launcher_defaults_prepare_praxis_without_cloud_actions(tmp_path, batch):
    args = arguments(tmp_path, batch)
    env = dict(os.environ, PREPARED_DIR=str(args.output_dir), RUN_ID=args.run_id, PYTHON=sys.executable)
    for name in ("PROJECT_ID", "REGION", "BUCKET", "SA_EMAIL", "MAX_RUN_SECONDS"):
        env.pop(name, None)
    result = subprocess.run(["bash", str(launcher(batch)), "dry-run"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    metadata = json.loads((args.output_dir / "launch.json").read_text())
    assert metadata["project_id"] == args.project_id
    assert metadata["region"] == args.region
    assert metadata["service_account"] == args.service_account
    assert metadata["remote_root"] == args.bucket_root + "/" + args.run_id
    assert "Prepared only" in result.stdout


@pytest.mark.parametrize("name,value", [
    ("PROJECT_ID", "clever-overview-399515"),
    ("REGION", "europe-west1"),
    ("BUCKET", "gs://clever-overview-399515-leduc-poker-escher-results"),
    ("SA_EMAIL", "leduc-escher-runner@clever-overview-399515.iam.gserviceaccount.com"),
])
def test_launcher_rejects_stale_environment_before_preparing(tmp_path, batch, name, value):
    args = arguments(tmp_path, batch)
    env = dict(os.environ, PREPARED_DIR=str(args.output_dir), RUN_ID=args.run_id, PYTHON=sys.executable,
               PROJECT_ID=args.project_id, REGION=args.region, BUCKET=args.bucket_root,
               SA_EMAIL=args.service_account)
    env[name] = value
    result = subprocess.run(["bash", str(launcher(batch)), "dry-run"], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert f"Experiment {batch.EXPERIMENT_ID} requires" in result.stderr
    assert not args.output_dir.exists()


def prepared_launcher(tmp_path, batch):
    args = arguments(tmp_path, batch)
    metadata = batch.prepare(args)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    mock = bin_dir / "gcloud"
    mock.write_text(f'''#!{sys.executable}
import json, os, sys
with open(os.environ["CALL_LOG"], "a") as handle:
    handle.write(json.dumps(sys.argv[1:]) + "\\n")
if sys.argv[1:3] == ["storage", "cp"]:
    sys.exit(1 if os.environ.get("FAIL_UPLOAD") == os.path.basename(sys.argv[3]) else 0)
if sys.argv[1:4] == ["batch", "jobs", "submit"]:
    sys.exit(0)
# In particular, no smoke-job lookup is available.
sys.exit(20)
''')
    mock.chmod(0o755)
    log = tmp_path / "calls.txt"
    env = dict(os.environ, PREPARED_DIR=str(args.output_dir), PYTHON=sys.executable,
               PATH=str(bin_dir) + os.pathsep + os.environ["PATH"], CALL_LOG=str(log))
    return args, metadata, env, log


def test_launcher_uploads_and_submits_production_directly(tmp_path, batch):
    args, metadata, env, log = prepared_launcher(tmp_path, batch)
    result = subprocess.run(["bash", str(launcher(batch)), "run"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert [json.loads(line) for line in log.read_text().splitlines()] == [
        ["storage", "cp", str(args.output_dir / "source.tar.gz"), metadata["source_uri"]],
        ["storage", "cp", str(args.output_dir / "launch.json"),
         metadata["remote_root"] + "/source/launch.json"],
        ["batch", "jobs", "submit", args.run_id + "-train", "--project", args.project_id,
         "--location", args.region, "--config", str(args.output_dir / "production_job.json")],
    ]


@pytest.mark.parametrize("filename", ["source.tar.gz", "production_job.json"])
def test_launcher_verifies_artifacts_before_any_cloud_action(tmp_path, batch, filename):
    args, _, env, log = prepared_launcher(tmp_path, batch)
    (args.output_dir / filename).write_text("changed")
    result = subprocess.run(["bash", str(launcher(batch)), "run"], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "changed" in result.stderr
    assert not log.exists()


@pytest.mark.parametrize("name,value", [
    ("project_id", "clever-overview-399515"),
    ("region", "europe-west1"),
    ("remote_root", "gs://clever-overview-399515-leduc-poker-escher-results/exp51-test"),
    ("service_account", "leduc-escher-runner@clever-overview-399515.iam.gserviceaccount.com"),
])
def test_launcher_rejects_old_prepared_target_before_any_cloud_action(tmp_path, batch, name, value):
    args, metadata, env, log = prepared_launcher(tmp_path, batch)
    metadata[name] = value
    (args.output_dir / "launch.json").write_text(json.dumps(metadata))
    result = subprocess.run(["bash", str(launcher(batch)), "run"], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert f"Experiment {batch.EXPERIMENT_ID} requires" in result.stderr
    assert not log.exists()


@pytest.mark.parametrize("allocation_field", ["location", "serviceAccount"])
def test_launcher_rejects_inconsistent_prepared_allocation(tmp_path, batch, allocation_field):
    args, metadata, env, log = prepared_launcher(tmp_path, batch)
    path = args.output_dir / "production_job.json"
    job = json.loads(path.read_text())
    del job["allocationPolicy"][allocation_field]
    path.write_text(json.dumps(job))
    metadata["job_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output_dir / "launch.json").write_text(json.dumps(metadata))
    result = subprocess.run(["bash", str(launcher(batch)), "run"], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "wrong compute region or service account" in result.stderr
    assert not log.exists()


@pytest.mark.parametrize("filename", ["source.tar.gz", "launch.json"])
def test_failed_upload_does_not_submit_production(tmp_path, batch, filename):
    _, _, env, log = prepared_launcher(tmp_path, batch)
    env["FAIL_UPLOAD"] = filename
    result = subprocess.run(["bash", str(launcher(batch)), "run"], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls
    assert all(call[:2] == ["storage", "cp"] for call in calls)


@pytest.mark.parametrize("field", ["experiment_id", "worker_module"])
def test_launcher_rejects_bundle_for_other_experiment(tmp_path, batch, field):
    args, metadata, env, log = prepared_launcher(tmp_path, batch)
    metadata[field] = 50 if field == "experiment_id" else "experiments.leduc_poker.other.run"
    (args.output_dir / "launch.json").write_text(json.dumps(metadata))
    result = subprocess.run(["bash", str(launcher(batch)), "run"], env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "different experiment" in result.stderr
    assert not log.exists()
