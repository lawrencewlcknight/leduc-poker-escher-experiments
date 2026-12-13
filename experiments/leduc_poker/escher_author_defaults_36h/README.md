# Experiment 52: author-default architecture and replay, five seeds × 36 hours

Experiment 52 applies the authors' released **network and replay defaults** to
Experiment 51's chance-corrected learner. All other learner, policy-extraction,
evaluation, scheduling and cloud-resource settings are inherited from
[Experiment 51](../escher_chance_corrected_36h/README.md). This tests the
architecture/replay package within our adapted Leduc implementation.

## Treatment

| Setting | Experiment 51 | Experiment 52 |
| --- | --- | --- |
| Policy, regret and value hidden layers | `(256, 256, 128)` | `(256, 128)` |
| Regret output | One nonlinear 64-unit head per action | Shared linear action-output layer |
| LayerNorm | Off | Before the final hidden layer in all three network types |
| Residual mode | Off | Conditional same-width skips; none active at `(256, 128)` |
| Hidden activation | LeakyReLU | LeakyReLU, slope 0.2 |
| Regret reservoir per player | 50,000 | 100,000 |
| Value-training reservoir | 50,000 | 100,000 |
| Value-validation reservoir | 50,000 | 100,000 |
| Average-policy reservoir | 1,000,000 | 100,000 |

These settings follow the defaults in the
[released ESCHER solver](https://github.com/Sandholm-Lab/ESCHER/blob/main/ESCHER.py).
The policy's final legal-action masking and softmax remain in place. The value
network retains its scalar output. Configuration validation permits only this
fixed treatment and updated experiment/variant labels relative to Experiment 51.

## Retained protocol

- Chance states use probability-weighted successor critic values; terminal
  payoffs are exact. Regret-target standardisation, the history-value baseline,
  disabled importance sampling and uniform zero-regret fallback are retained.
- Seeds: `1234, 2025, 31415, 27182, 16180`.
- Each seed receives **129,600 active training seconds (36 hours)**. Complete
  iterations finish before stopping; recorded overshoot is expected. There is
  no node-count stop. Checkpoint I/O and deferred evaluation are excluded.
- Regret/value traversals: **1,000 each**; minibatches: **2,048 each**;
  training steps: **5,000 each**. Optimisers and reinitialisation are unchanged.
- Frozen reservoirs at six-hour intervals, at five-million and fifteen-million
  sampled-node landmarks if reached, and at the final endpoint.
- Deferred grouped soft-target cross-entropy policy fitting uses the same
  **100-million-input-example budget**, followed by exact neural and empirical
  exploitability evaluation. The policy fit also uses the new `(256, 128)`
  LayerNorm architecture. Training and evaluation use separate processes.
- Five **`n2-standard-4`** VMs (4 vCPUs, 16 GiB each), one seed per VM, run
  concurrently. Tasks request 4 CPUs and 14 GiB, with 100 GB boot disks, the
  same CPU thread limits, a 72-hour total task ceiling and no automatic retries.

Equal active-time budgets do not imply equal numbers of sampled nodes or
optimiser updates across the two architectures. Report both time and actual
sampled-node coordinates. The primary endpoint remains final neural-policy
exploitability, summarised with mean, sample SD and SE over the five seeds.

## Prepare and launch

Run from the repository root. The project, service account and bucket are the
same as Experiment 51. Compute runs in **`us-central1`**; the existing results
bucket stays in **`europe-west1`**. No cloud smoke job is generated or required.

```bash
export PROJECT_ID=praxis-citron-391817
export REGION=us-central1
export BUCKET=gs://praxis-citron-391817-leduc-poker-escher-results
export SA_EMAIL=leduc-escher-runner@praxis-citron-391817.iam.gserviceaccount.com
export RUN_ID="exp52-author-$(date -u '+%Y%m%d-%H%M%S')"
export PREPARED_DIR="$PWD/outputs/$RUN_ID-prepared"

# Local source snapshot and job specification only; creates no cloud resources.
bash gcp/run_escher_author_defaults_36h.sh dry-run

# Upload that snapshot and submit the five production workers.
bash gcp/run_escher_author_defaults_36h.sh run
bash gcp/run_escher_author_defaults_36h.sh status
```

The launcher verifies the experiment identity, cloud target, source archive and
job checksums before submission. Use a new run ID and empty prepared directory.
Experiment 51 bundles and results cannot be used as Experiment 52 artifacts.
Incomplete training requires a new run; completed training/evaluation is reused
only when configuration, seed, source, runtime and artifact checksums agree.

## Results and local verification

```bash
bash gcp/run_escher_author_defaults_36h.sh download
python -m experiments.leduc_poker.escher_author_defaults_36h.run \
  --stage aggregate --output-root "$PREPARED_DIR/results"
```

The output layout matches Experiment 51: `seed_<seed>/training/`,
`seed_<seed>/evaluation/`, and `analysis/` with `summary.json`,
`seed_endpoints.csv`, `checkpoint_metrics.csv`, and exploitability plots against
training time and sampled nodes. Aggregation requires five completed seeds from
one source snapshot and runtime.

Optional local tests, using the project Python 3.9 environment:

```bash
python -m pytest -q tests/test_escher_author_defaults_36h.py \
  tests/test_escher_chance_corrected_36h.py \
  tests/test_escher_chance_corrected_36h_cloud.py
```

The tests check the precise configuration difference, instantiated solver and
deferred-policy networks, artifact identity and both cloud launchers. The local
integration test uses tiny training/fitting budgets but retains Experiment 52's
production architecture and capacity settings. Its measurements are validation
artifacts, not experimental results.
