"""Turn twin-check runs into MCAP files and (optionally) upload them to Alloy.

Usage:
  uv run python -m team.eval.to_alloy outputs            # write MCAPs to alloy_mcap/
  uv run python -m team.eval.to_alloy outputs --upload   # also upload to Alloy storage
  uv run python -m team.eval.to_alloy outputs --eval outputs/evaluation --upload
      # attach Apurva's evaluate_batch verdict (alloy_input.json) to each run

Each run becomes one MCAP with:
  /twin_check/config   seed, variant, split, cell, latency, injected fault
  /twin_check/chunk    one message per chunk attempt: twin vs real clearance,
                       twin_error_m (real - twin), gate decision
  /twin_check/summary  outcome, task_done, blocked/recovered counts
MCAP metadata carries seed, variant, split, cell and outcome so runs can be filtered.
"""
import csv
import glob
import json
import os
import sys

from mcap.writer import Writer

OUT_DIR = "alloy_mcap"


def find_runs(root):
    seen = {}
    for chunks in sorted(glob.glob(os.path.join(root, "**", "chunks.jsonl"), recursive=True)):
        d = os.path.dirname(chunks)
        try:
            cfg = json.load(open(os.path.join(d, "config.json")))
            summ = json.load(open(os.path.join(d, "summary.json")))
        except (OSError, ValueError):
            continue
        key = (cfg["variant"], cfg["seed"])
        seen.setdefault(key, (d, cfg, summ))
    return [seen[k] for k in sorted(seen)]


def decision(c, variant):
    if c["blocked"]:
        return "blocked"
    if not c["twin_pass"]:
        return "warned_not_blocked" if variant == "v0_shadow" else "passed"
    return "passed"


def find_eval(eval_dir, cfg):
    """Apurva's evaluate_batch output for this run (alloy_input.json), if any."""
    if not eval_dir:
        return None
    hits = sorted(glob.glob(os.path.join(eval_dir, f"{cfg['variant']}_s{cfg['seed']}-*", "alloy_input.json")))
    return json.load(open(hits[0])) if hits else None


def write_mcap(d, cfg, summ, path, ev=None):
    chunks = [json.loads(l) for l in open(os.path.join(d, "chunks.jsonl"))]
    with open(path, "wb") as f:
        w = Writer(f)
        w.start(profile="", library="twin-check")
        sid = w.register_schema(name="TwinCheck", encoding="jsonschema",
                                data=json.dumps({"type": "object", "additionalProperties": True}).encode())
        ch = {t: w.register_channel(topic=f"/twin_check/{t}", message_encoding="json", schema_id=sid)
              for t in ("config", "chunk", "summary", "evaluation")}
        w.add_message(channel_id=ch["config"], log_time=0, publish_time=0, data=json.dumps(cfg).encode())
        last = 0
        for c in chunks:
            t = int(c["t_start"] * 1e9) + c["attempt"]
            last = max(last, t)
            real, twin = c.get("real_min_clearance_m"), c["twin_min_clearance_m"]
            msg = dict(c, seed=cfg["seed"], variant=cfg["variant"], split=cfg["split"],
                       speed_scale=cfg["speed_scale"], decision=decision(c, cfg["variant"]),
                       twin_error_m=None if real is None else round(real - twin, 4),
                       twin_optimistic=None if real is None else real < twin)
            w.add_message(channel_id=ch["chunk"], log_time=t, publish_time=t, data=json.dumps(msg).encode())
        end = last + 1
        w.add_message(channel_id=ch["summary"], log_time=end, publish_time=end,
                      data=json.dumps(dict(summ, seed=cfg["seed"], variant=cfg["variant"], split=cfg["split"])).encode())
        if ev is not None:
            w.add_message(channel_id=ch["evaluation"], log_time=end + 1, publish_time=end + 1,
                          data=json.dumps(ev).encode())
        w.add_metadata("run", {k: str(v) for k, v in {
            "evaluation_status": (ev or {}).get("evaluation_status", "not_evaluated"),
            "seed": cfg["seed"], "variant": cfg["variant"], "split": cfg["split"], "cell": cfg["cell"],
            "outcome": summ["outcome"], "task_done": summ["task_done"],
            "latency_steps": cfg.get("latency_steps"),
            "injected": (cfg.get("inject_unsafe") or {}).get("kind", "none")}.items()})
        w.finish()


def main(root, upload, eval_dir=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    runs = find_runs(root)
    rows = []
    for d, cfg, summ in runs:
        name = f"{cfg['split']}_{cfg['variant']}_s{cfg['seed']}.mcap"
        path = os.path.join(OUT_DIR, name)
        write_mcap(d, cfg, summ, path, find_eval(eval_dir, cfg))
        rows.append({"file": path, "remote": f"twin_check/{cfg['split']}/{cfg['variant']}/s{cfg['seed']}.mcap",
                     "seed": cfg["seed"], "variant": cfg["variant"], "outcome": summ["outcome"], "uploaded": ""})
    print(f"wrote {len(rows)} MCAP files to {OUT_DIR}/")
    if upload:
        done_path = os.path.join(OUT_DIR, "uploaded.txt")
        done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
        todo = [r for r in rows if r["remote"] not in done]
        print(f"{len(todo)} new, {len(rows) - len(todo)} already in Alloy")
        if todo:
            from dotenv import load_dotenv
            from alloy import storage
            load_dotenv()
            with storage.connect() as store, open(done_path, "a") as log:
                for r in todo:
                    try:
                        r["uploaded"] = str(store.upload_file(r["file"], path=r["remote"]))
                    except Exception as e:  # keep going, retry on next sync
                        print("upload failed", r["remote"], e)
                        continue
                    log.write(r["remote"] + "\n")
                    log.flush()
                    print("uploaded", r["remote"])
    with open(os.path.join(OUT_DIR, "index.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["file"])
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    argv = sys.argv[1:]
    ev = argv[argv.index("--eval") + 1] if "--eval" in argv else None
    args = [a for a in argv if not a.startswith("--") and a != ev]
    main(args[0] if args else "runs", "--upload" in argv, ev)
