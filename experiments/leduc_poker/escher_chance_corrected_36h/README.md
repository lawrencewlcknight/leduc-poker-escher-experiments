# Experiment 51: chance-corrected ESCHER, five seeds × 36 hours

Train Experiment 50's `chance_expectation` implementation for **36 active
training hours per seed**, on five separate **`n2-standard-4` VMs (4 vCPUs,
16 GiB each)**. Seeds are fixed at `1234, 2025, 31415, 27182, 16180`.
The production Batch job schedules all five tasks concurrently, one per VM.

## Scientific contract

The learner, replay capacities, architectures, optimizer, regret target
processing and grouped soft-target cross-entropy policy extraction are unchanged
from Experiment 50's corrected arm. Chance states use the probability-weighted
critic values of their successors; terminal payoffs remain exact. This remains
our adapted implementation, not a claim of an exact author-supplied Leduc setup.

Each seed receives 129,600 active training seconds. A complete iteration,
including both players' updates, finishes before checking the time boundary;
the recorded overshoot is therefore expected. There is **no node-count stop**.
The inherited iteration guard must not terminate a successful run early.
Checkpoint saving and policy fitting/evaluation are excluded from the training
budget. The worker exits after evaluation completes, so billed VM runtime is
longer than 36 hours. The 72-hour task ceiling includes setup and evaluation;
it does not extend training to 72 hours. No automatic retries are enabled.

Freeze average-policy reservoirs every six active hours, at the first complete
iteration crossing 5 million and 15 million sampled nodes (if reached), and at
the final endpoint. Requests crossed in the same iteration share one snapshot.
All measurements retain actual node/time coordinates; no interpolated or
partially updated policies are presented as observations. The five-million-node
landmark permits a descriptive comparison with Experiment 50. Checkpoints use
a coarser schedule than Experiment 49 to limit deferred evaluation cost.

Training and evaluation run in separate processes on the same seed's VM,
releasing TensorFlow and replay memory between stages. Each snapshot receives
the retained 100-million-input-example policy-fit budget and exact OpenSpiel
neural and empirical-policy exploitability measurements. Fit initialization is
seed-specific and shared across that seed's snapshots. Record peak resident
memory for both stages, node counts, active time, budget overshoot, extra critic
evaluations and chance expansions. The task requests 4 CPUs and 14 GiB, leaving
2 GiB of the VM's physical RAM for the OS and Batch agent.

The primary result is final neural-policy exploitability for all five seeds,
with mean, sample standard deviation and standard error. Empirical-policy
exploitability and the fitting gap are secondary diagnostics. These reuse the
earlier development seed set and provide an internal replication, not a fresh
holdout. Hardware differs from the earlier eight-vCPU runs: compare actual
sampled nodes as well as training time. Do not infer matched compute budgets
from equal elapsed training hours across VM sizes.

## Optional local validation

Use Python 3.9 with the pinned `requirements.txt` and `requirements-dev.txt`:

```bash
python -m pytest -q tests/test_escher_chance_corrected_36h.py \
  tests/test_escher_chance_corrected_36h_cloud.py \
  tests/test_escher_chance_value_experiment.py tests/test_escher_chance_value_cloud.py \
  tests/test_escher_chance_value.py
```

The smoke exercises real chance-corrected traversal, training, frozen reservoirs,
deferred fitting, exact exploitability, artifact verification and five-seed
aggregation using tiny networks and budgets. Smoke measurements are not results.
For a manual smoke using a fresh output directory:

```bash
for seed in 1234 2025 31415 27182 16180; do
  python -m experiments.leduc_poker.escher_chance_corrected_36h.run \
    --stage all --seed "$seed" --smoke --output-root outputs/exp51-local-smoke
done
python -m experiments.leduc_poker.escher_chance_corrected_36h.run \
  --stage aggregate --smoke --output-root outputs/exp51-local-smoke
```

For full local workers, omit `--smoke` and use separate `--stage train` and
`--stage evaluate` invocations. `--stage all` is a single-seed convenience.

## Cloud preparation and launch

Run from the repository root. Preparation is local and creates no cloud resources.
It packages the working-tree source, including uncommitted experiment code,
and writes SHA-256 manifests and `production_job.json`. The `run` action uploads
the prepared source and submits the five production workers directly. No cloud
smoke job is generated or required; local validation is optional.

The launch target is **`praxis-citron-391817`**, with Batch and all five VMs in
**`us-central1`**. Results continue to use the existing
`gs://praxis-citron-391817-leduc-poker-escher-results` bucket in **`europe-west1`**;
the compute region does not move or recreate the bucket. The worker identity is
`leduc-escher-runner@praxis-citron-391817.iam.gserviceaccount.com`, which has
`roles/storage.objectAdmin` on that bucket. These are the launcher's defaults.

```bash
export PROJECT_ID=praxis-citron-391817
export REGION=us-central1
export BUCKET=gs://praxis-citron-391817-leduc-poker-escher-results
export SA_EMAIL=leduc-escher-runner@praxis-citron-391817.iam.gserviceaccount.com
export RUN_ID="exp51-chance-$(date -u '+%Y%m%d-%H%M%S')"
export PREPARED_DIR="$PWD/outputs/$RUN_ID-prepared"
bash gcp/run_escher_chance_corrected_36h.sh dry-run

# Upload the prepared source and submit the five production workers directly.
bash gcp/run_escher_chance_corrected_36h.sh run
bash gcp/run_escher_chance_corrected_36h.sh status
```

Production submission verifies the prepared source archive and job checksums
before upload and submission. Changed archives/job files require fresh preparation.
Preparation rejects conflicting project, region, bucket or service-account
settings. Submission also checks the saved target and VM placement before any
cloud action. **Create a fresh prepared directory after updating the launcher**;
old snapshots targeting another project or region cannot be submitted.
Workers install the pinned environment, verify the archive, check the actual
machine type through instance metadata, save host/runtime details, and upload
artifacts every five minutes and on exit. A final upload failure fails the task.
Cloud Logging contains worker stdout/stderr.

No controller VM or separate evaluation VMs are created. Do not resubmit a failed
training job under the same run ID: partial training snapshots are diagnostic
reservoirs, not resumable solver state. Use a new run ID after investigation.
Evaluation of completed training may resume with matching source, configuration
and runtime. Completed artifacts are reused only after checksum validation.

## Collecting results

```bash
bash gcp/run_escher_chance_corrected_36h.sh download
python -m experiments.leduc_poker.escher_chance_corrected_36h.run \
  --stage aggregate --output-root "$PREPARED_DIR/results"
```

Each `seed_<seed>/` has `training/` and `evaluation/`, plus source and host
metadata. Final critic and regret-network weights support diagnosis.
Aggregation requires all five completed seeds with the same source, learner
configuration and recorded runtime versions; missing/short/mixed runs fail.
It verifies the frozen reservoirs, policy weights, checkpoint manifests and
evaluation records before producing:

- `analysis/summary.json`: five-seed endpoint statistics and per-seed details;
- `analysis/seed_endpoints.csv` and `analysis/checkpoint_metrics.csv`;
- `analysis/exploitability_by_active_training_seconds.png` and
  `analysis/exploitability_by_nodes_touched.png`: actual per-seed trajectories.
