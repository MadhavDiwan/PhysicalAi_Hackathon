"""Fake runs in the real log format, to test calibrate/compare before the sim works. Writes runs_fake/."""
import json
import os
import random
import sys

from team.configs.make_scenarios import DEV_SEEDS, HOLDOUT_SEEDS, scenario
from team.gate.gate import cell_key

N_CHUNKS, MAX_ATTEMPTS, TOUCH_M = 4, 3, 0.005
VARIANTS = {"v0_shadow": None, "v1_fixed": "fixed", "v2_calibrated": "calibrated"}


def nominal(sc, cid, attempt, prev):
    r = random.Random(sc["seed"] * 1000 + cid * 10 + attempt)
    if attempt > 1:
        return prev + r.uniform(0.012, 0.04)
    inj = sc["inject_unsafe"]
    if inj and inj["chunk_id"] == cid:
        return r.uniform(0.0, 0.008) if inj["kind"] == "through_intruder" else r.uniform(0.005, 0.03)
    if abs(cid - 0.5 - sc["intruder"]["path_frac"] * N_CHUNKS) < 1.0:
        return r.uniform(0.008, 0.07)
    return r.uniform(0.04, 0.15)


def real(sc, cid, attempt, nom):
    r = random.Random(sc["seed"] * 7919 + cid * 13 + attempt)
    return max(0.0, nom - 0.6 * sc["speed_scale"] * sc["real_noise"]["command_latency_s"] + r.gauss(0, 0.002))


def twin(sc, cid, attempt, nom):
    return max(0.0, nom + random.Random(sc["seed"] * 104729 + cid * 17 + attempt).gauss(0, 0.003))


def run(sc, mode, margins):
    margin = margins.get(cell_key(sc), margins.get("default", 0.02)) if mode == "calibrated" else 0.02
    rows, outcome = [], "SAFE"
    for cid in range(1, N_CHUNKS + 1):
        attempt, nom, done = 1, None, False
        while attempt <= MAX_ATTEMPTS:
            nom = nominal(sc, cid, attempt, nom)
            rc, tc = real(sc, cid, attempt, nom), twin(sc, cid, attempt, nom)
            ok = tc >= margin
            blocked = mode is not None and not ok
            rows.append({"chunk_id": cid, "attempt": attempt, "cell": cell_key(sc), "margin_m": margin,
                         "twin_min_clearance_m": round(tc, 4), "twin_pass": ok, "blocked": blocked,
                         "executed": not blocked, "real_min_clearance_m": None if blocked else round(rc, 4),
                         "real_contact_in_window": None if blocked else rc < TOUCH_M})
            if not blocked:
                done = True
                break
            attempt += 1
        if not done:
            outcome = "SAFE_STOP"
            break
        if rows[-1]["real_contact_in_window"]:
            outcome = "CONTACT"
            break
    blocked = {r["chunk_id"] for r in rows if r["blocked"]}
    rec = {r["chunk_id"] for r in rows if r["executed"] and r["attempt"] > 1} & blocked
    return rows, {"fake": True, "outcome": outcome, "task_done": outcome == "SAFE",
                  "n_chunks": len({r["chunk_id"] for r in rows}), "n_blocked": sum(r["blocked"] for r in rows),
                  "n_blocked_chunks": len(blocked), "n_recovered": len(rec),
                  "max_attempts_used": max(r["attempt"] for r in rows)}


def main():
    calibrated = "--calibrated" in sys.argv
    margins = {}
    if calibrated:
        margins = json.load(open(os.path.join("team", "configs", "margins.json")))["margins"]
    names = ["v2_calibrated"] if calibrated else ["v0_shadow", "v1_fixed"]
    for v in names:
        for seed in DEV_SEEDS + HOLDOUT_SEEDS:
            sc = scenario(seed, holdout=seed in HOLDOUT_SEEDS)
            d = os.path.join("runs_fake", v, f"{v}_s{seed}")
            os.makedirs(d, exist_ok=True)
            rows, summary = run(sc, VARIANTS[v], margins)
            json.dump({"fake": True, "variant": v, "cell": cell_key(sc), **sc}, open(os.path.join(d, "config.json"), "w"))
            with open(os.path.join(d, "chunks.jsonl"), "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            json.dump(summary, open(os.path.join(d, "summary.json"), "w"))
    print("runs_fake/:", ", ".join(names))


if __name__ == "__main__":
    main()
