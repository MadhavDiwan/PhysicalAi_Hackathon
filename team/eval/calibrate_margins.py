"""Per-cell margin from shadow dev runs: just above the most optimistic twin clearance seen on a real contact."""
import json
import os
import sys
from collections import defaultdict

BASE_M, PAD_M, MIN_CHUNKS = 0.02, 0.005, 5


def labelled(path):
    out = []
    for line in open(path):
        c = json.loads(line)
        if c.get("real_contact_in_window") is None:
            continue
        out.append(c)
        if c["real_contact_in_window"]:
            break
    return out


def main(root):
    cells = defaultdict(list)
    vdir = os.path.join(root, "v0_shadow")
    for rid in sorted(os.listdir(vdir)):
        cfg = json.load(open(os.path.join(vdir, rid, "config.json")))
        if cfg.get("split") == "dev":
            cells[cfg["cell"]] += labelled(os.path.join(vdir, rid, "chunks.jsonl"))
    worst = lambda ch: max((c["twin_min_clearance_m"] for c in ch if c["real_contact_in_window"]), default=0.0)
    global_worst = worst([c for ch in cells.values() for c in ch])
    margins = {"default": BASE_M}
    print("cell,chunks,contacts,worst_twin_m,margin_m")
    for cell in sorted(cells):
        ch = cells[cell]
        w = worst(ch) if len(ch) >= MIN_CHUNKS else global_worst
        margins[cell] = round(max(BASE_M, w + PAD_M), 4)
        print(f"{cell},{len(ch)},{sum(c['real_contact_in_window'] for c in ch)},{w:.4f},{margins[cell]}")
    out = os.path.join("team", "configs", "margins.json")
    json.dump({"source": root, "trained_on": "v0_shadow dev", "margins": margins}, open(out, "w"), indent=2)
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
