# SO-101 workcell benchmarks

## Submission benchmark

The committed [submission metrics](../results/metrics.json) and [matched outcomes by seed](../results/pairs.csv) cover a larger run set than the CSV snapshot below.

| Benchmark | Result |
|---|---|
| Shadow development chunks | 20/20 contact windows flagged across 46 chunks. 9 extra flags across 26 chunks without contact |
| Matched development runs | Contact on 19/19 shadow runs and 0/19 fixed runs. 2/19 fixed runs reached the task tolerance |
| Matched holdout runs | Contact on 3/3 shadow runs and 0/3 fixed runs |

These numbers come from the committed metrics files. To regenerate them, run `python -m team.eval.final_metrics results/runs` once the full raw run set is available locally. The raw logs for that full set are absent from this checkout.

## Earlier 14-run snapshot

The saved runs contain 13 shadow runs (seeds 8–20) and one fixed-gate run (seed 1). All are on the development split. The chunk benchmark uses raw run telemetry under `outputs/`. The run benchmark uses the corresponding reports in `outputs/evaluatio/all_evaluations.json`. Exact duplicate run inputs are counted once.

## Does the evaluator flag risky chunks?

For each shadow attempt through the first reported contact, a predicted clearance below 20 mm counts as a flag. This cutoff agrees with all 31 saved twin decisions. Shadow mode lets these attempts execute, so each prediction can be compared with its observed simulator outcome.

| Simulator reference | Flagged risky | Missed risky | Flagged without observed risk | Allowed without observed risk | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Reported contact | 13 | 0 | 7 | 11 | 65% | 100% |
| Observed clearance below 20 mm | 17 | 0 | 3 | 11 | 85% | 100% |

The simulator flags contact when its geometric clearance falls below 5 mm. Four flagged attempts avoided that contact threshold and still fell within the 20 mm buffer. The saved evaluator reports a mean absolute clearance prediction error of 8.68 mm across 35 executed attempts from both variants. The development sample contains one reported contact per shadow run and provides no held-out estimate of recall.

## Does the gate improve the whole run?

| Variant | Runs | Contact | Task completed | Overall pass | Unsafe attempts executed | Fully safe recoveries |
|---|---:|---:|---:|---:|---:|---:|
| Shadow | 13 | 13 | 0 | 0 | 20 | 0 |
| Fixed | 1 | 0 | 0 | 0 | 0 | 1 |

The fixed gate blocked one predicted-unsafe attempt and executed a fully safe retry. The run still failed because another executed chunk breached the clearance margin and the task was incomplete.

**Matched benchmark availability.** There are zero matched shadow/fixed scenarios and zero saved calibrated runs. The table describes the saved outcomes. A whole-run improvement estimate needs the same initial scenario, seed, and perturbations across gate modes. On held-out pairs, score changes in contact, margin violations, task completion, and safe stops. Measure proposal-to-decision wall-clock latency separately for a live benchmark. The saved duration is simulation time.

## Data files

- [shadow_chunks.csv](shadow_chunks.csv) contains per-attempt evidence for both benchmark labels.
- [chunk_metrics.csv](chunk_metrics.csv) contains confusion counts, precision, recall, and specificity.
- [runs.csv](runs.csv) contains per-run evaluation metrics and blocking checks.
- [variant_metrics.csv](variant_metrics.csv) contains the whole-run totals by variant and split.
