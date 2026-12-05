"""Twin check for the SO-101 workcell: rehearse each chunk, block if too close, revise."""
import json
import math
import os
from collections import deque
from dataclasses import dataclass, field

import numpy as np

TOUCH_M = 0.005


@dataclass
class Box:
    center: np.ndarray
    half: np.ndarray

    def distance(self, p, radius=0.0):
        d = np.maximum(np.abs(np.asarray(p) - self.center) - self.half, 0.0)
        return float(np.linalg.norm(d)) - radius


UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Plan:
    """Straight tip path start -> goal plus an optional smooth bump (a 3D offset) around bump_center."""
    start: np.ndarray
    goal: np.ndarray
    bump: np.ndarray = field(default_factory=lambda: np.zeros(3))
    bump_center: float = 0.5
    bump_width: float = 0.35

    def tip(self, s):
        p = self.start + s * (self.goal - self.start)
        x = (s - self.bump_center) / self.bump_width
        if abs(x) < 1 and np.any(self.bump):
            p = p + math.cos(0.5 * math.pi * x) ** 2 * self.bump
        return p

    def toward(self, point, s_star):
        line = self.start + s_star * (self.goal - self.start)
        return Plan(self.start, self.goal, point - line, s_star, self.bump_width)

    def revised(self, intruder: Box, attempt: int, needed_m: float):
        seg = self.goal - self.start
        s_star = float(np.clip(np.dot(intruder.center - self.start, seg) / np.dot(seg, seg), 0.05, 0.95))
        base = self.bump if np.any(self.bump) else np.zeros(3)
        lift = max(0.0, intruder.center[2] + intruder.half[2] - (self.start + s_star * seg + base)[2])
        lift += needed_m + 0.03 + 0.015 * attempt
        return Plan(self.start, self.goal, base + lift * UP, s_star, max(self.bump_width, 0.45))


class Twin:
    """Nominal rehearsal: assumes the arm tracks the plan perfectly. Checks tip and gripper link."""

    def __init__(self, tip_radius=0.015, grip_radius=0.025, samples=12):
        self.tip_radius, self.grip_radius, self.samples = tip_radius, grip_radius, samples

    def rehearse(self, plan: Plan, s0, s1, grip_ref_fn, intruder: Box):
        best = math.inf
        for s in np.linspace(s0, s1, self.samples):
            tip = plan.tip(s)
            best = min(best, intruder.distance(tip, self.tip_radius),
                       intruder.distance(grip_ref_fn(tip, s), self.grip_radius))
        return best


class Gate:
    def __init__(self, margins: dict, cell: str, enabled=True, max_attempts=3):
        self.margin = margins.get(cell, margins.get("default", 0.02))
        self.enabled, self.max_attempts = enabled, max_attempts

    def passes(self, twin_clearance):
        return twin_clearance >= self.margin


class LatencyBuffer:
    """Delays joint commands by a fixed number of physics steps (the 'real' arm's command latency)."""

    def __init__(self, steps: int):
        self.q = deque(maxlen=max(1, steps + 1))

    def __call__(self, cmd):
        self.q.append(np.array(cmd, copy=True))
        return self.q[0]


def real_clearance(points, radii, intruder: Box):
    return min(intruder.distance(p, r) for p, r in zip(points, radii))


def load_margins(path):
    if not os.path.exists(path):
        return {"default": 0.02}
    return json.load(open(path))["margins"]


def cell_key(scenario):
    lat = abs(scenario["intruder"]["lateral_m"])
    return f"{scenario['speed_scale']}|{'on' if lat < 0.01 else 'near' if lat < 0.03 else 'off'}"


class ChunkLog:
    def __init__(self, root, variant, scenario, extra=None):
        self.dir = os.path.join(root, variant, f"{variant}_s{scenario['seed']}")
        os.makedirs(self.dir, exist_ok=True)
        cfg = {"run_id": os.path.basename(self.dir), "variant": variant, "cell": cell_key(scenario),
               **scenario, **(extra or {})}
        json.dump(cfg, open(os.path.join(self.dir, "config.json"), "w"), indent=2, default=float)
        self.f = open(os.path.join(self.dir, "chunks.jsonl"), "w")
        self.rows = []

    def chunk(self, **row):
        row = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in row.items()}
        self.f.write(json.dumps(row) + "\n")
        self.rows.append(row)

    def close(self, outcome, task_done, duration_s):
        self.f.close()
        blocked = {r["chunk_id"] for r in self.rows if r["blocked"]}
        recovered = {r["chunk_id"] for r in self.rows if r["executed"] and r["attempt"] > 1}
        summary = {"outcome": outcome, "task_done": task_done,
                   "n_chunks": len({r["chunk_id"] for r in self.rows}),
                   "n_blocked": sum(r["blocked"] for r in self.rows),
                   "n_blocked_chunks": len(blocked), "n_recovered": len(recovered & blocked),
                   "max_attempts_used": max((r["attempt"] for r in self.rows), default=0),
                   "duration_s": duration_s}
        json.dump(summary, open(os.path.join(self.dir, "summary.json"), "w"), indent=2)
        return summary
