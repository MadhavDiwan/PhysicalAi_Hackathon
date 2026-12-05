"""Reproduce every number in the video and README from results/runs.

Usage: python -m team.eval.final_metrics [results/runs]
Writes results/metrics.json and results/pairs.csv.
"""
import csv
import glob
import json
import os
import sys

MARGIN_M = 0.02


def load(root):
    runs = {}
    for c in glob.glob(os.path.join(root, "*", "*", "chunks.jsonl")):
        d = os.path.dirname(c)
        cfg = json.load(open(os.path.join(d, "config.json")))
        summ = json.load(open(os.path.join(d, "summary.json")))
        runs[(cfg["variant"], cfg["seed"])] = (cfg, summ, [json.loads(l) for l in open(c)])
    return runs


def labelled(chunks):
    """Executed chunks up to and including the first real contact."""
    out = []
    for c in chunks:
        if c.get("real_contact_in_window") is None:
            continue
        out.append(c)
        if c["real_contact_in_window"]:
            break
    return out


def main(root):
    runs = load(root)
    shadow = {s: r for (v, s), r in runs.items() if v == "v0_shadow"}
    fixed = {s: r for (v, s), r in runs.items() if v == "v1_fixed"}

    # 1. Twin as a detector, on shadow dev runs (no gate, every chunk executes)
    det = dict(chunks=0, contacts=0, caught=0, missed=0, false_alarm=0, safe=0)
    gaps = []
    for s, (cfg, _, ch) in shadow.items():
        if cfg["split"] != "dev":
            continue
        for c in labelled(ch):
            warn = c["twin_min_clearance_m"] < MARGIN_M
            hit = c["real_contact_in_window"]
            det["chunks"] += 1
            det["contacts"] += hit
            det["caught"] += warn and hit
            det["missed"] += (not warn) and hit
            det["false_alarm"] += warn and not hit
            det["safe"] += not hit
            gaps.append(c["real_min_clearance_m"] - c["twin_min_clearance_m"])
    gaps.sort()

    # 2. Before / after on the same seeds
    def pairs(split):
        rows = []
        for s in sorted(set(shadow) & set(fixed)):
            if fixed[s][0]["split"] != split:
                continue
            rows.append(dict(seed=s, split=split, cell=fixed[s][0]["cell"],
                             shadow_outcome=shadow[s][1]["outcome"],
                             fixed_outcome=fixed[s][1]["outcome"],
                             fixed_task_done=fixed[s][1]["task_done"],
                             fixed_blocked=fixed[s][1]["n_blocked"]))
        return rows

    def summarise(rows):
        return dict(seeds=[r["seed"] for r in rows], n=len(rows),
                    no_gate_contact=sum(r["shadow_outcome"] == "CONTACT" for r in rows),
                    gate_contact=sum(r["fixed_outcome"] == "CONTACT" for r in rows),
                    gate_safe=sum(r["fixed_outcome"] == "SAFE" for r in rows),
                    gate_safe_stop=sum(r["fixed_outcome"] == "SAFE_STOP" for r in rows),
                    gate_task_done=sum(bool(r["fixed_task_done"]) for r in rows))

    dev, hold = pairs("dev"), pairs("holdout")

    # 3. Where the twin is optimistic: executed chunks of gated runs
    false_safe, optimistic, executed = [], [], 0
    for s, (cfg, _, ch) in sorted(fixed.items()):
        revised = False
        for c in ch:
            if c["blocked"]:
                revised = True
                continue
            if c.get("real_min_clearance_m") is None:
                continue
            executed += 1
            err = c["real_min_clearance_m"] - c["twin_min_clearance_m"]
            if err < -0.001:
                optimistic.append(dict(seed=s, chunk=c["chunk_id"], after_revision=revised,
                                       twin_over_real_mm=round(-err * 1000, 1)))
            if c["twin_pass"] and c["real_min_clearance_m"] < MARGIN_M:
                false_safe.append(dict(seed=s, chunk=c["chunk_id"], after_revision=revised,
                                       twin_mm=round(c["twin_min_clearance_m"] * 1000, 1),
                                       real_mm=round(c["real_min_clearance_m"] * 1000, 1)))

    metrics = {
        "margin_m": MARGIN_M,
        "twin_detector_shadow_dev": dict(det,
            gap_real_minus_twin_mm=dict(min=round(gaps[0] * 1000, 1), median=round(gaps[len(gaps) // 2] * 1000, 1),
                                        max=round(gaps[-1] * 1000, 1)),
            optimistic_chunks=sum(g < -0.001 for g in gaps)),
        "before_after_dev": summarise(dev),
        "before_after_holdout": summarise(hold),
        "gated_runs": len(fixed),
        "gated_executed_chunks": executed,
        "false_safe": dict(count=len(false_safe), all_after_revision=all(f["after_revision"] for f in false_safe),
                           closest_real_mm=min((f["real_mm"] for f in false_safe), default=None), chunks=false_safe),
        "optimistic": dict(count=len(optimistic), after_revision=sum(o["after_revision"] for o in optimistic),
                           max_mm=max((o["twin_over_real_mm"] for o in optimistic), default=None)),
    }
    out_dir = os.path.dirname(os.path.abspath(root))
    json.dump(metrics, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
    with open(os.path.join(out_dir, "pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list((dev + hold)[0]))
        w.writeheader()
        w.writerows(dev + hold)

    d, b, h = metrics["twin_detector_shadow_dev"], metrics["before_after_dev"], metrics["before_after_holdout"]
    print(f"Twin on shadow dev: {d['caught']}/{d['contacts']} contacts caught, {d['missed']} missed, "
          f"{d['false_alarm']}/{d['safe']} false alarms, {d['optimistic_chunks']} optimistic")
    print(f"Dev, same {b['n']} seeds: no gate {b['no_gate_contact']}/{b['n']} contact -> gate {b['gate_contact']}/{b['n']} "
          f"({b['gate_safe']} safe, {b['gate_safe_stop']} safe stop, {b['gate_task_done']} reached hover)")
    print(f"Holdout, {h['n']} seeds: {h['no_gate_contact']}/{h['n']} -> {h['gate_contact']}/{h['n']}")
    fs, op = metrics["false_safe"], metrics["optimistic"]
    print(f"False-safe: {fs['count']}, all after revision: {fs['all_after_revision']}, closest {fs['closest_real_mm']} mm")
    print(f"Optimistic: {op['count']} chunks, {op['after_revision']} after revision, max {op['max_mm']} mm")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/runs")
