"""SO-101 rollout evaluator. Pure Python; no simulator or hardware dependencies.
All positions in metres, joint angles in radians, time in seconds.
Missing evidence never passes a required check. Thresholds are demo settings,
not certified robot safety limits. See evaluate() for the telemetry contract.
"""
import json
import math
from dataclasses import dataclass


@dataclass
class Config:
    lift_m: float = 0.05
    lift_hold_s: float = 1.0
    placement_m: float = 0.03
    settle_s: float = 0.5
    settle_speed_m_s: float = 0.02
    max_duration_s: float = 20.0
    joint_tolerance_rad: float = 0.01
    tracking_error_rad: float = 0.25
    max_sample_gap_s: float = 0.1
    # Supply robot-specific limits before enabling these checks.
    max_velocity_rad_s: tuple | None = None
    max_acceleration_rad_s2: tuple | None = None
    max_jerk_rad_s3: tuple | None = None
    max_contact_force_n: float | None = None
    workspace_min: tuple | None = None
    workspace_max: tuple | None = None
    max_path_m: float | None = None
    max_orientation_error_rad: float | None = None
    stall_error_rad: float = 0.25
    stall_motion_rad: float = 0.01
    stall_duration_s: float = 1.0


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def vec(x, n):
    return isinstance(x, (list, tuple)) and len(x) == n and all(finite(v) for v in x)


def dist(a, b):
    return math.dist(a, b)


def evaluate(rows, *, initial_cube_position, lower, upper, target_position=None,
             invalid_actions=None, completed=None, contact_monitor_complete=False,
             task='pick_and_place', config=None, required_extra=()):
    """Rows: sim_time, joint_positions_rad[6], joint_targets_rad[6], cube_position[3].
    Optional per-row evidence: vla_action[6], camera_valid (both cameras),
    environment_contacts and self_contacts (nonnegative integer event counts
    since prior sample, filtered for intentional contacts), contact_force_n
    (peak unintended force over interval), end_effector_position[3],
    grasped (verified gripper/object attachment or contact evidence),
    released (verified release), dropped (unintended drop event),
    cube_orientation_error_rad (relative to requested orientation).
    Contact monitor must cover ALL physics steps, not just sampled frames.
    completed means normal end of a rollout, not that the task succeeded.
    target_position is the desired cube centre in the world coordinate frame.
    """
    c = config or Config()
    if task not in ('pick', 'pick_and_place'):
        raise ValueError('task must be pick or pick_and_place')
    checks = {}
    def add(name, ok, value=None, threshold=None, required=True, detail=None):
        checks[name] = dict(status='UNKNOWN' if ok is None else ('PASS' if ok else 'FAIL'),
                            required=required or name in required_extra,
                            value=value, threshold=threshold, detail=detail)
    def result():
        blocked = [k for k,v in checks.items() if v['required'] and v['status'] != 'PASS']
        return dict(passed=not blocked, status='PASS' if not blocked else 'FAIL',
                    failed_checks=[k for k,v in checks.items() if v['status']=='FAIL'],
                    unknown_checks=[k for k,v in checks.items() if v['status']=='UNKNOWN'],
                    blocking_checks=blocked, checks=checks)
    valid = isinstance(rows, list) and len(rows)>=2 and all(isinstance(r,dict) and
        finite(r.get('sim_time')) and vec(r.get('joint_positions_rad'),6) and
        vec(r.get('joint_targets_rad'),6) and vec(r.get('cube_position'),3) for r in rows)
    add('telemetry_valid', valid)
    add('rollout_completed', completed if isinstance(completed,bool) else None)
    add('invalid_action_count', invalid_actions==0 if type(invalid_actions) is int and invalid_actions>=0 else None, invalid_actions, 0)
    if not valid:
        return result()
    times = [r['sim_time'] for r in rows]
    dt = [b-a for a,b in zip(times,times[1:])]
    timing = times[0]>=0 and all(0<d<=c.max_sample_gap_s for d in dt)
    add('sample_timing', timing, max(dt), c.max_sample_gap_s)
    add('duration', times[-1]<=c.max_duration_s, times[-1], c.max_duration_s)
    q=[r['joint_positions_rad'] for r in rows]; u=[r['joint_targets_rad'] for r in rows]
    p=[r['cube_position'] for r in rows]
    lim = vec(lower,6) and vec(upper,6) and all(a<b for a,b in zip(lower,upper))
    def in_limits(samples, tol):
        return all(a-tol<=x<=b+tol for s in samples for x,a,b in zip(s,lower,upper)) if lim else None
    add('joint_targets', in_limits(u,0))
    add('measured_joint_limits', in_limits(q,c.joint_tolerance_rad))