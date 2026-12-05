"""Seed -> scenario. Every random choice of a run is made here. Run to regenerate scenarios.json."""
import json
import os
import random

DEV_SEEDS = list(range(1, 21))
HOLDOUT_SEEDS = list(range(101, 111))

RANGES = {
    "path_frac": (0.35, 0.75),
    "lateral_m": (-0.04, 0.04),
    "height_m": (-0.03, 0.03),
    "speed_scale": [0.3, 0.6, 1.0],
    "command_latency_s": (0.0, 0.05),
    "unsafe_kinds": ["too_fast", "through_intruder"],
    "n_chunks_expected": 4,
    "p_inject": 0.6,
}


def scenario(seed, holdout=False):
    r = random.Random(seed)
    u = lambda key: round(r.uniform(*RANGES[key]), 4)
    inject = r.random() < RANGES["p_inject"]
    sc = {
        "seed": seed,
        "split": "holdout" if holdout else "dev",
        "speed_scale": r.choice(RANGES["speed_scale"]),
        "intruder": {"path_frac": u("path_frac"), "lateral_m": u("lateral_m"),
                     "height_m": u("height_m")},
        "real_noise": {"command_latency_s": u("command_latency_s")},
        "inject_unsafe": None,
    }
    if inject:
        sc["inject_unsafe"] = {
            "chunk_id": r.randint(1, RANGES["n_chunks_expected"]),
            "kind": r.choice(RANGES["unsafe_kinds"]),
        }
    if holdout:
        sc["intruder"]["path_frac"] = round(min(0.9, sc["intruder"]["path_frac"] + 0.1), 4)
    return sc


def main():
    out = {
        "ranges": RANGES,
        "rule": "Holdout seeds run once, only after the final variant is frozen.",
        "scenarios": [scenario(s) for s in DEV_SEEDS] +
                     [scenario(s, holdout=True) for s in HOLDOUT_SEEDS],
    }
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "team", "configs", "scenarios.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    dev = [s for s in out["scenarios"] if s["split"] == "dev"]
    n_inj = sum(1 for s in dev if s["inject_unsafe"])
    print(f"wrote {path}: {len(dev)} dev + {len(HOLDOUT_SEEDS)} holdout scenarios, "
          f"{n_inj}/{len(dev)} dev seeds have an injected unsafe chunk")
    for sp in RANGES["speed_scale"]:
        print(f"  speed_scale {sp}: {sum(1 for s in dev if s['speed_scale'] == sp)} dev seeds")


if __name__ == "__main__":
    main()
