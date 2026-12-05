import json
import os
import tempfile

import numpy as np

from team.gate.gate import Box, ChunkLog, Gate, LatencyBuffer, Plan, Twin


def test_box_distance():
    b = Box(np.zeros(3), np.full(3, 0.02))
    assert b.distance([0, 0, 0]) == 0.0
    assert abs(b.distance([0.1, 0, 0]) - 0.08) < 1e-9
    assert abs(b.distance([0.1, 0, 0], radius=0.01) - 0.07) < 1e-9


def test_plan_endpoints_and_revision_lifts_over_intruder():
    start, goal = np.array([0.0, 0, 0.5]), np.array([0.3, 0, 0.5])
    p = Plan(start, goal)
    assert np.allclose(p.tip(0), start) and np.allclose(p.tip(1), goal)
    box = Box(np.array([0.15, 0, 0.5]), np.full(3, 0.02))
    twin = Twin(samples=50)
    grip = lambda tip, s: tip + np.array([0, 0, 0.05])
    before = twin.rehearse(p, 0, 1, grip, box)
    r = p.revised(box, 1, 0.02, 0.0)
    after = twin.rehearse(r, 0, 1, grip, box)
    assert np.allclose(r.tip(0), start) and np.allclose(r.tip(1), goal)
    assert before < 0 < 0.02 <= after


def test_toward_drives_path_into_intruder():
    p = Plan(np.array([0.0, 0, 0.5]), np.array([0.3, 0, 0.5]))
    target = np.array([0.15, 0.05, 0.45])
    assert np.allclose(p.toward(target, 0.5).tip(0.5), target)


def test_gate_margin_lookup():
    g = Gate({"default": 0.02, "1.0|near": 0.03}, "1.0|near")
    assert g.margin == 0.03 and not g.passes(0.025) and g.passes(0.031)


def test_latency_buffer_delays_by_steps():
    d = LatencyBuffer(2)
    out = [float(d(np.array([i]))[0]) for i in range(5)]
    assert out == [0, 0, 0, 1, 2]


def test_chunk_log_summary():
    sc = {"seed": 7, "speed_scale": 1.0, "intruder": {"lateral_m": 0.0}}
    with tempfile.TemporaryDirectory() as root:
        log = ChunkLog(root, "v1_fixed", sc)
        log.chunk(chunk_id=1, attempt=1, blocked=True, executed=False)
        log.chunk(chunk_id=1, attempt=2, blocked=False, executed=True)
        s = log.close("SAFE", True, 2.0)
        assert s["n_blocked_chunks"] == 1 and s["n_recovered"] == 1
        assert json.load(open(os.path.join(log.dir, "config.json")))["cell"] == "1.0|on"


def test_revision_is_continuous_from_current_point():
    p = Plan(np.array([0.0, 0, 0.5]), np.array([0.3, 0, 0.45]))
    box = Box(np.array([0.15, 0, 0.48]), np.full(3, 0.02))
    r = p.revised(box, 1, 0.02, 0.3)
    assert np.allclose(r.tip(0.3), p.tip(0.3))
    assert np.allclose(r.tip(1.0), p.goal)
    assert max(r.tip(s)[2] for s in np.linspace(0.3, 1, 50)) < 0.65
