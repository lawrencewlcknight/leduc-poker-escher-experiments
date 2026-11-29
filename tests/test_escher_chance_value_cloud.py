"""Check the exact-source cloud launcher without submitting any jobs."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "exp50_batch", ROOT / "gcp/escher_chance_value_ablation_batch.py"
)
BATCH = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BATCH)


def test_snapshot_includes_uncommitted_experiment_and_matches_checksums(tmp_path):
    archive = tmp_path / "source.tar.gz"
    result = BATCH.freeze_source(ROOT, archive)
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == result["archive_sha256"]
    with tarfile.open(archive) as handle:
        names = handle.getnames()
        assert "experiments/leduc_poker/escher_chance_value_ablation/run.py" in names
        assert "requirements-dev.txt" in names
        assert "requirements.txt" in names
        assert not any(name.startswith((".git/", "outputs/", "tests/")) for name in names)
        manifest = json.load(handle.extractfile("SOURCE_SNAPSHOT.json"))
        for name, entry in manifest["files"].items():
            data = handle.extractfile(name).read()
            assert hashlib.sha256(data).hexdigest() == entry["sha256"]
            assert data == (ROOT / name).read_bytes()


def test_job_pairs_isolated_tasks_and_preserves_budget(tmp_path):
    metadata = dict(
        remote_root="gs://test/exp50", source_uri="gs://test/source.tar.gz",
        archive_sha256="a" * 64, seed=1234, max_run_seconds=129600,
        service_account="test@example.invalid",
    )
    for smoke in (True, False):
        job = BATCH.build_job(metadata, smoke=smoke)
        group = job["taskGroups"][0]
        assert group["taskCount"] == group["parallelism"] == 2
        assert group["taskCountPerNode"] == 1
        assert group["taskSpec"]["maxRetryCount"] == 0
        assert group["taskSpec"]["maxRunDuration"] == ("7200s" if smoke else "129600s")
        script = group["taskSpec"]["runnables"][0]["script"]["text"]
        assert ('--smoke' in script) == smoke
        assert '--stage all --arm "$ARM" --seed 1234' in script
        assert 'pip check' in script
        assert 'sha256sum --check --strict' in script
        script_file = tmp_path / f"worker-{smoke}.sh"
        script_file.write_text(script)
        subprocess.run(["bash", "-n", str(script_file)], check=True)
    subprocess.run(["bash", "-n", str(ROOT / "gcp/run_escher_chance_value_ablation.sh")], check=True)
