# Twin Check: a preview step for every robot action

**Alloy Robotics × OpenAI Physical AI Hackathon · Sydney · 5 Dec 2026**
Team: Nancy Nguyen · Apurva Lohia · Albert · Madhav Diwan · Rei

🎥 **Video (3 min):** VIDEO_LINK

Robot arms execute their plans blind. Before every chunk of motion, our SO-101 arm first runs it through a fast geometric twin. If the twin predicts the arm will come too close to an obstacle, a gate blocks the chunk and plans a detour. Then we measure where that preview is wrong, so we know when it can be trusted.

## Results

All numbers come from the logs in [`results/runs/`](results/runs) and can be reproduced with one command:

```bash
python -m team.eval.final_metrics results/runs
```

**The gate prevents contact.** On the same 19 dev seeds, with a fixed 2 cm margin chosen before any data:

| | Runs that hit the obstacle |
|---|---|
| No gate (`shadow`) | **19 / 19** |
| With gate (`fixed`) | **0 / 19** · 12 completed the motion, 7 stopped safely |
| Holdout seeds 108–110 | 3 / 3 → **0 / 3** |

Only 2 of 19 gated runs ended within 1 cm of the target hover point. The gate prevents collisions today. Making the revised path finish the reach is the next step.

**The twin is a good detector on straight paths.** Across 20 shadow dev runs (46 chunks, 20 real contacts), the twin flagged **20/20 contacts with 0 misses**, at the cost of **9 false alarms out of 26 safe chunks**. On straight approaches it was never optimistic: it always predicted less clearance than the arm really had (median gap 3.4 mm, max 29 mm).

**The twin is over-confident after a detour.** In the 22 gated runs:
- 28 chunks where the twin predicted more clearance than the real arm had. **All 28 came after a revised path.** Largest miss: 38.2 mm.
- 9 **false-safe** chunks, where the twin said safe but the real arm came closer than 2 cm. **All 9 came after a revised path.** Closest: 5.9 mm, just above our 5 mm contact threshold.

So a margin that depends only on speed is not enough. It has to depend on the kind of path. That is our next experiment.

Per-seed outcomes: [`results/pairs.csv`](results/pairs.csv). Full metrics: [`results/metrics.json`](results/metrics.json).

## How it works

```
plan chunk ─▶ twin rehearses ─▶ gate ─▶ execute on the "real" arm ─▶ log
                (geometric)      │        (Isaac Sim, with latency)
                                 └─ blocked ─▶ revise: lift · carry · lower (max 3 tries, then safe stop)
```

- **Scene:** Madhav's SO-101 workcell. The arm reaches to hover above a green target block. A 4 cm red block sits near the path.
- **Seeds** set the red block's position (35–75% along the path, ±4 cm sideways, ±3 cm height), speed (0.3 / 0.6 / 1.0), command latency (0–50 ms) and sometimes an injected unsafe chunk (`through_intruder` or `too_fast`). Dev seeds 1–20, holdout 101–110.
- **Each reach is split into 4 chunks.** For each chunk the twin samples 12 points and measures distance from the gripper tip (r 1.5 cm) and gripper link (r 2.5 cm) to the block, assuming perfect tracking and no latency.
- **The gate** blocks a chunk if predicted clearance is below 2 cm, then replans with a cubic lift–carry–lower curve from the current pose.
- **The "real" arm** is Isaac Sim at 120 Hz on Antioch, with seeded command latency. Clearance is measured on every link. Closer than 5 mm counts as contact and ends the run.
- **Why the twin is wrong:** it ignores latency, only checks the gripper, and assumes the arm tracks the plan perfectly.
- **Variants:** `shadow` (twin predicts, never blocks), `fixed` (2 cm margin), `calibrated` (per-cell margins learned from shadow dev runs). On our data the calibration learned 2 cm in every cell, the same as `fixed`, because on straight paths the twin was never optimistic. We dropped it from the final comparison.

## Alloy in the loop

Every finished run is evaluated and uploaded to Alloy automatically:

```
run_batch.sh ─▶ download logs ─▶ evaluate_batch.py ─▶ alloy_batch.py ─▶ Alloy
                                  (per-run verdict)    (MCAP + upload + investigation prompt)
```

`team/run_batch.sh` calls `team/alloy_sync.sh` after each run. It skips runs already uploaded. Set `ALLOY_SYNC=0` to skip on machines without Alloy credentials.

We then asked the Alloy agent across the uploaded runs:
- *"Which chunks were false-safe?"* On the first 14 runs, it independently found the same false-safe chunk we did (seed 1, chunk 3: twin 3.05 cm, real 1.81 cm), right after a detour. It also confirmed that no shadow run had a false-safe chunk: every contact there was predicted unsafe and executed anyway.
- *"Does the gap grow with speed?"* Mean twin-to-real gap: 1.40 mm at speed 0.3, 6.92 mm at 0.6, 10.55 mm at 1.0. The twin grows more cautious at speed, which is where most false alarms happen. The agent noted this is an association, not proof.

Each MCAP carries config, per-chunk prediction vs execution, gate decision, summary and the evaluation verdict. Right now Alloy gets the decision log per chunk, not the full 120 Hz telemetry.

## What is simulated (please read)

- There is **no physical arm** in these results. The "real" arm is Isaac Sim with seeded command latency.
- The twin is **geometric**, not a physics simulation.
- The obstacle position is **known** to the twin at the start of each chunk. An object appearing mid-chunk is not handled.
- The task is **reach-to-hover**, not grasp or place.
- Path revision is **geometric**, not AI-generated.
- Tested in simulation only. No hardware trials yet.

## Run it

Windows users: run the scripts in **Git Bash**, not PowerShell.

```bash
uv sync
# one run
uv run antioch scenario run so101_workcell_twin_check --no-stream --set seed=1 --set variant=fixed --set video=true
# a batch (downloads logs into runs/, evaluates and uploads to Alloy if .env has credentials)
bash team/run_batch.sh 1 20 shadow fixed
# reproduce the numbers above
python -m team.eval.final_metrics results/runs
# gate unit tests
python -m pytest team/gate
```

## Repository map

| Path | What it is |
|---|---|
| `sim/workcell_twin_check.py` | Antioch scenario `so101_workcell_twin_check` (params `seed`, `variant`, `video`) |
| `sim/twin_gate.py` | Twin, gate, cubic path revision, latency buffer, chunk logging |
| `sim/twin_scenarios.py` | Seed → scenario parameters |
| `team/run_batch.sh`, `team/alloy_sync.sh` | Batch runner with automatic evaluation and Alloy upload |
| `team/eval/` | `final_metrics.py` (README numbers), `calibrate_margins.py`, `compare_gates.py`, `to_alloy.py` |
| `evaluate_batch.py`, `so101/evaluator.py` | Per-run safety and task evaluation (Apurva) |
| `alloy_batch.py`, `so101/alloy_integration.py` | MCAP export, Alloy upload, investigation prompts (Apurva) |
| `results/` | The exact runs and metrics behind every number in this README and the video |
| `docs/antioch_starter.md` | The original Antioch hackathon starter README |

Gate and margin code live in `sim/` because Antioch only syncs `sim/` and `so101/` to the GPU.

## AI tools used

- **Claude (Anthropic):** gate and evaluation code, batch and Alloy sync scripts, data analysis, video animation.
- **Alloy agent:** cross-run analysis of the uploaded runs (findings above).
- **OpenAI API:** used in `so101/recovery.py` for recovery suggestions. Not used in the results above.
- AI_TOOLS_TEAM_CHECK

## Team

- **Nancy Nguyen:** twin check design, gate, evaluation and analysis
- **Apurva Lohia:** run evaluation and the Alloy pipeline
- **Madhav Diwan:** SO-101 workcell scene and repository
- **Rei:** shadow dev runs 8–15, fixed runs 9–14, README draft
- **Albert:** fixed runs 15–20, holdout runs 108–110, video

Built on the Antioch hackathon starter. See [`UPSTREAM.md`](UPSTREAM.md) for sources and asset usage.
