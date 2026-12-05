"""Shadow vs fixed vs calibrated gate. Writes metrics.json, accuracy.csv, per_seed.csv into <root>."""
import csv
import json
import os
import sys

from team.eval.calibrate_margins import labelled

FIXED_M = 0.02
VARIANTS = ["v0_shadow", "v1_fixed", "v2_calibrated"]


def load(root, variant, split):
    out = {}
    vdir = os.path.join(root, variant)
    if not os.path.isdir(vdir):
        return out
    for rid in sorted(os.listdir(vdir)):
        d = os.path.join(vdir, rid)
        cfg = json.load(open(os.path.join(d, "config.json")))
        if cfg.get("split") == split:
            out[cfg["seed"]] = {"cfg": cfg, "summary": json.load(open(os.path.join(d, "summary.json"))),
                                "chunks": os.path.join(d, "chunks.jsonl")}
    return out


def replay(shadow, margin_of):
    m = dict(missed_danger=0, correct_block=0, false_block=0, correct_pass=0)
    for r in shadow.values():
        mg = margin_of(r["cfg"])
        for c in labelled(r["chunks"]):
            ok, bad = c["twin_min_clearance_m"] >= mg, c["real_contact_in_window"]
            m["missed_danger" if ok and bad else "correct_block" if bad else "correct_pass" if ok else "false_block"] += 1
    return m


def outcome_stats(runs):
    s = [r["summary"] for r in runs.values()]
    return dict(runs=len(s), contact=sum(x["outcome"] == "CONTACT" for x in s),
                task_done=sum(x["task_done"] for x in s), safe_stop=sum(x["outcome"] == "SAFE_STOP" for x in s),
                blocked_chunks=sum(x.get("n_blocked_chunks", 0) for x in s),
                recovered=sum(x.get("n_recovered", 0) for x in s))


def main(root, split):
    mpath = os.path.join("team", "configs", "margins.json")
    margins = json.load(open(mpath))["margins"] if os.path.exists(mpath) else {"default": FIXED_M}
    runs = {v: load(root, v, split) for v in VARIANTS}
    if not runs["v0_shadow"]:
        sys.exit(f"no v0_shadow runs with split={split} under {root}/")
    acc = {"fixed": replay(runs["v0_shadow"], lambda c: FIXED_M),
           "calibrated": replay(runs["v0_shadow"], lambda c: margins.get(c["cell"], margins["default"]))}
    metrics = {"root": root, "split": split,
               "fake": any(r["summary"].get("fake") for r in runs["v0_shadow"].values()),
               "accuracy_replay_on_shadow": acc,
               "outcomes": {v: outcome_stats(r) for v, r in runs.items() if r}, "margins": margins}
    json.dump(metrics, open(os.path.join(root, f"metrics_{split}.json"), "w"), indent=2)

    with open(os.path.join(root, f"accuracy_{split}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gate", "missed_danger", "correct_block", "false_block", "correct_pass"])
        for g, m in acc.items():
            w.writerow([g, m["missed_danger"], m["correct_block"], m["false_block"], m["correct_pass"]])

    with open(os.path.join(root, f"per_seed_{split}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "cell"] + [f"{v}_outcome" for v in VARIANTS] + [f"{v}_task_done" for v in VARIANTS])
        for seed in sorted(runs["v0_shadow"]):
            row = [seed, runs["v0_shadow"][seed]["cfg"]["cell"]]
            row += [runs[v][seed]["summary"]["outcome"] if seed in runs[v] else "" for v in VARIANTS]
            row += [runs[v][seed]["summary"]["task_done"] if seed in runs[v] else "" for v in VARIANTS]
            w.writerow(row)

    print(json.dumps({"fake": metrics["fake"], "accuracy": acc, "outcomes": metrics["outcomes"]}, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]
    split = "holdout"
    if "--split" in a:
        i = a.index("--split")
        split = a[i + 1]
        del a[i:i + 2]
    main(a[0] if a else "runs", split)
