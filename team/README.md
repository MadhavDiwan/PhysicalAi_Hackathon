# team/

Twin check on the SO-101 workcell (`sim/workcell_twin_check.py`).

```
uv run antioch scenario run so101_workcell_twin_check --no-stream          # params: seed, variant=shadow|fixed|calibrated
python -m sim.twin_scenarios                                          # seeds -> team/configs/scenarios.json
python -m team.eval.calibrate_margins runs                            # shadow dev runs -> sim/twin_margins.json
python -m team.eval.compare_gates runs [--split dev|holdout]          # -> metrics_*.json, accuracy_*.csv, per_seed_*.csv
python -m team.eval.make_fake_runs [--calibrated]                     # fake runs in runs_fake/ for testing
python -m pytest team/gate
```

Downloaded run logs go in `runs/<variant>/<run_id>/` (config.json, chunks.jsonl, summary.json).
Variants: v0_shadow (twin predicts, never blocks), v1_fixed (2 cm), v2_calibrated (sim/twin_margins.json).
Holdout seeds 101-110 run once, after the final variant is frozen.

Gate code and margins live in sim/ because Antioch only syncs sim/ and so101/ to the GPU.
