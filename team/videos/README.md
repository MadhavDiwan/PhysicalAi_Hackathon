# Twin-check videos

Recordings of `so101_workcell_twin_check`, seed 1, made on 5 Dec 2026 from commit c1412a3.
Command used to record them:

```
uv run antioch scenario run so101_workcell_twin_check --no-stream --set seed=1 --set video=true --set variant=shadow,fixed
```

The green cube on the table is the target. The floating red box is the intruder. It has no
collision, so the arm can pass through it. A move counts as contact when its measured clearance
falls below 5 mm (`TOUCH_M`). Seed 1 uses speed 0.3 with the intruder on the path (cell `0.3|on`).
The gate margin is 2 cm.

| Video | Variant | Run id | Outcome |
|---|---|---|---|
| `twin_check_shadow_s1.webm` | shadow (twin predicts, never blocks) | 8441112615ef401c94f1ffcdd1132af2 | CONTACT after 2 chunks, 2.1 s |
| `twin_check_fixed_s1.webm` | fixed (blocks below 2 cm) | 2fbb72df5e0f46488ef048131321c7e1 | CONTACT on chunk 3, 3.4 s |

Clearances per chunk, in mm (twin prediction, then the real measurement):

**shadow**
- Chunk 1: twin 32.0, real 32.0. Safe.
- Chunk 2: twin −15.0, so it would block. Shadow mode lets it run anyway, and the real arm came within 4.7 mm: **contact**.

**fixed**
- Chunk 1: twin 32.0, real 32.0. Safe.
- Chunk 2: the first plan (twin −15.0) is blocked. The lifted revision (twin 40.6) clears by 32.0 in the real run. Safe.
- Chunk 3: revisions at twin 3.5 and 15.8 are blocked. The third revision (twin 22.8) passes the gate, but the real arm came within 5.0 mm: **contact**.

The chunk-3 miss means the twin was off by about 18 mm on a lift-then-descend path. Not yet confirmed
why. One candidate is that the twin assumes perfect tracking while the real arm lags its commands.
Another is that the real measurement checks link points the twin does not model.
`team/configs/margins.json` does not exist yet, so `calibrated` currently uses the same 2 cm default as `fixed`.
