# Experiment 50: chance-state value correction

This is a paired, single-seed screening experiment. It asks whether replacing
unsupported chance-state critic predictions with the expected value of their
post-deal successors materially improves the retained standard ESCHER learner.

## Comparison

| Setting | Specification |
|---|---|
| Seed | 1234 in both arms |
| Baseline | Retained Experiment 49 / Experiment 46 learner |
| Treatment | Probability-weighted critic values after each possible chance outcome |
| Training budget | 5,000,000 sampled training nodes per arm |
| Checkpoints | 250k, 500k, 1m, 1.5m, 2m, 3m, 4m and 5m nodes |
| Policy extraction | Retained grouped, iteration-weighted soft-target cross-entropy |
| Evaluation | Exact Leduc exploitability, neural and direct empirical policies |

The only learner difference between arms is `chance_value_mode`: `network`
retains the historical behaviour; `expectation` recursively averages successor
values using OpenSpiel's chance probabilities. Terminal payoffs remain exact.
For the public-card transition in standard Leduc this sums four possible deals.
It adds inference work using the known game model; it does not sample another
training trajectory or reveal the realised public card to a player's policy.

Both arms retain the existing state-value baseline, batch-centred regret
targets, replay settings, network sizes, sequential update ordering and critic
labels. This experiment isolates the chance correction; it does not combine
the other changes proposed in the code review.

## Budget and reproducibility

A node is a visit counted by the existing sampled training traversal. Extra
critic evaluations from chance integration are counted separately. A full
iteration completes before stopping, so each checkpoint records its requested
and actual node counts. No partial player update is truncated to hit exactly
five million. Charts use actual nodes and active training time.

The retained configuration performs 5,000 regret/value gradient steps per fit.
Five million nodes can consequently still require several hours per arm.
Checkpoint persistence is excluded from the active learner clock; neural policy
fitting happens after training, so it cannot alter training RNG streams. Both
arms and all checkpoints use the same seed-specific policy initialization and
the original matched-example policy-fitting budget.

Source hashes include uncommitted Python files. Completed training/evaluation
artifacts are reused only with matching configuration, seed, source and runtime versions. Partial
training is not silently restarted in the same output directory. Use a fresh
directory after a training failure; evaluation of completed training can resume.
The endpoint also saves critic and both regret-network weights for diagnosis.

## Local smoke test

Use the repository's TensorFlow 2.15 / Keras 2 environment:

```bash
python -m experiments.leduc_poker.escher_chance_value_ablation.run \
  --stage all --seed 1234 --smoke \
  --output-root outputs/exp50-chance-smoke
```

This executes both arms, deferred policy fitting, checksum checks and paired
analysis with tiny budgets. Smoke results are not scientific evidence.

## Full local run

```bash
python -m experiments.leduc_poker.escher_chance_value_ablation.run \
  --stage all --seed 1234 \
  --output-root outputs/exp50-chance-seed1234
```

For separate workers, supply `--arm baseline` or `--arm chance_expectation`.
`--stage train` and `--stage evaluate` permit deferred evaluation to run in a
separate process. Once both arms finish, use `--stage aggregate` with their
shared output root.

For cloud preparation and submission, use
`gcp/run_escher_chance_value_ablation.sh`. Its source snapshot includes new
uncommitted experiment files and requires a successful smoke of that snapshot
before production submission. Its default action prepares files without
launching a job. Each production task has a 36-hour safety limit, including
training and deferred evaluation; training still stops at the node budget.
Prepare a new snapshot for this five-million-node version rather than reusing
the earlier two-million-node archive.

## Outputs and interpretation

Each arm contains `training/` and `evaluation/` directories. The shared
`analysis/` directory contains:

- `paired_checkpoint_comparison.csv`: actual nodes, time, extra inference work
  and corrected-minus-baseline exploitability at each requested boundary;
- `checkpoint_metrics.csv`: neural/empirical exploitability and fitting gaps;
- `comparison_summary.json`: endpoint absolute and relative reductions;
- `exploitability_by_nodes.png` and `exploitability_by_time.png`.

Lower exploitability is better; a negative corrected-minus-baseline difference
indicates improvement. Inspect the whole curve and the empirical policy as well
as the fitted neural policy. One paired seed is an exploratory screen, not a
significance test. A substantial consistent improvement would justify a
multi-seed confirmation; an inconclusive result would not by itself establish
that ESCHER has an inherent convergence floor.
