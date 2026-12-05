"""SO-101 workcell reach with an intruder on the path and a twin check before every chunk."""

from typing import Literal

import antioch

from sim.motion import Telemetry, WebmVideo, dls, min_jerk, rgb_frame
from sim.workcell import (ARM, CUBES, DROP_M, DT, HOVER_GAP_M, IK_DAMPING, IK_GAIN, IK_MAX_STEP_RAD,
                          ROBOT_YAW_DEG, SETTLE_S, VIDEO_EVERY, _repair_transform_order)
from so101.recording import KEYS, dof_indices, to_sim
from sim.twin_scenarios import scenario as make_scenario
from sim.twin_gate import (TOUCH_M, Box, ChunkLog, Gate, LatencyBuffer, Plan, Twin, cell_key,
                            load_margins, real_clearance)

REACH_BASE_S = 2.0
N_CHUNKS = 4
INTRUDER_HALF_M = 0.02
TIP_R, GRIP_R, LINK_R = 0.015, 0.025, 0.03
VARIANT_DIR = {"shadow": "v0_shadow", "fixed": "v1_fixed", "calibrated": "v2_calibrated"}


@antioch.scenario(
    tags=["so101", "workcell", "twin-check"],
    capture=False,
    config=antioch.SimulationConfig(physics_dt=DT, render_dt=DT, viewport_updates=True),
)
def so101_workcell_twin_check(
    run: antioch.ScenarioRun,
    seed: int = antioch.param(1, ge=1, le=200, description="Scenario seed from team/configs"),
    variant: Literal["shadow", "fixed", "calibrated"] = "shadow",
    cube: Literal["small", "medium", "large"] = "medium",
    video: bool = antioch.param(False, description="Record gate.webm"),
    robot_asset: str = "robots/so101-follower",
    robot_version: str = "v2",
    workcell_version: str = "1.0.0",
    cube_set_version: str = "1.0.0",
) -> None:
    """Reach to hover over a cube. Before each chunk the twin rehearses it; the gate may block and revise."""
    import math
    from pathlib import Path

    import numpy as np
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

    sc = make_scenario(seed, holdout=seed >= 101)
    speed = sc["speed_scale"]
    latency_steps = round(sc["real_noise"]["command_latency_s"] / DT)
    margins = {"default": 0.02}
    if variant == "calibrated":
        margins = load_margins(str(Path(__file__).resolve().parent / "twin_margins.json"))
    gate = Gate(margins, cell_key(sc), enabled=variant != "shadow")
    twin = Twin(TIP_R, GRIP_R)
    log = ChunkLog("outputs/twin_check", VARIANT_DIR[variant], sc, {"latency_steps": latency_steps, "margin_m": gate.margin})

    world = antioch.world()
    stage = antioch.stage()
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)
    workcell = antioch.load_asset("hackathon/so101-workcell", prim_path="/World/workcell", version=workcell_version)
    _repair_transform_order(workcell)
    surface_z = float(workcell.GetAttribute("workcell:surface_height_m").Get())
    mount = np.array(stage.GetPrimAtPath("/World/workcell/RobotMount")
                     .GetAttribute("workcell:recommended_pose_m").Get(), dtype=float)

    robot_frame = UsdGeom.Xform.Define(stage, "/World/robot_mount")
    robot_frame.AddTranslateOp().Set(Gf.Vec3d(*mount))
    robot_frame.AddRotateZOp().Set(ROBOT_YAW_DEG)
    antioch.load_asset(robot_asset, prim_path="/World/robot_mount/so101", version=robot_version)

    cube_frame = UsdGeom.Xform.Define(stage, "/World/cube_mount")
    antioch.load_asset("hackathon/so101-cube-set", prim_path="/World/cube_mount/set", version=cube_set_version)
    for label, name in CUBES.items():
        if label != cube:
            stage.GetPrimAtPath(f"/World/cube_mount/set/{name}").SetActive(False)
    cube_path = f"/World/cube_mount/set/{CUBES[cube]}"
    cube_prim = stage.GetPrimAtPath(cube_path)
    cube_size = float(cube_prim.GetAttribute("size").Get())
    cube_offset = np.array(cube_prim.GetAttribute("xformOp:translate").Get(), dtype=float)
    yaw = math.radians(ROBOT_YAW_DEG)
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    cube_start = mount + 0.20 * forward
    cube_start[2] = surface_z + cube_size / 2 + DROP_M
    cube_frame.AddTranslateOp().Set(Gf.Vec3d(*(cube_start - cube_offset)))

    intruder_geom = UsdGeom.Cube.Define(stage, "/World/intruder")
    intruder_geom.CreateSizeAttr(1.0)
    intruder_geom.CreateDisplayColorAttr([(0.9, 0.2, 0.15)])
    intruder_move = intruder_geom.AddTranslateOp()
    intruder_geom.AddScaleOp().Set(Gf.Vec3f(*(2 * INTRUDER_HALF_M,) * 3))
    intruder_move.Set(Gf.Vec3d(0.0, 0.0, -1.0))

    world.reset()
    robot_root = stage.GetPrimAtPath("/World/robot_mount")
    roots = [str(p.GetPath()) for p in Usd.PrimRange(robot_root) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    robot = Articulation(roots[0])
    indices = dof_indices(list(robot.dof_names))
    lower, upper = (a.numpy()[0, indices].tolist() for a in robot.get_dof_limits())
    ready = np.asarray(to_sim({**dict.fromkeys(KEYS, 0), "gripper.pos": 30}, lower, upper))
    robot.set_dof_positions([ready], dof_indices=indices)
    robot.set_dof_velocities(np.zeros((1, len(indices))), dof_indices=indices)
    robot.set_dof_position_targets([ready], dof_indices=indices)
    body = RigidPrim(paths=cube_path)
    links = {p.GetName(): str(p.GetPath()) for p in Usd.PrimRange(robot_root) if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    tips = RigidPrim(paths=[links["gripper_frame_link"], links["gripper_link"]])
    other_names = [n for n in links if n not in ("gripper_frame_link", "gripper_link", "base_link", "base")]
    others = RigidPrim(paths=[links[n] for n in other_names]) if other_names else None
    rows = [int(robot.get_link_indices(n).numpy()[0]) - 1 for n in ("gripper_frame_link", "gripper_link")]
    columns = [indices[i] for i in ARM]
    up = np.array([0.0, 0.0, 1.0])

    output = Path("outputs/twin_check")
    output.mkdir(parents=True, exist_ok=True)
    set_camera_view(eye=[0.8, 0.35, 0.8], target=[0.0, -0.02, 0.47])
    antioch.capture_viewport()
    recorder = WebmVideo(output / f"twin_check_{variant}_s{seed}.webm", fps=round(1 / (DT * VIDEO_EVERY))) if video else None
    telemetry = Telemetry(KEYS)

    def capture(step):
        telemetry.at(step * DT)
        if recorder is not None and step % VIDEO_EVERY == 0:
            frame = rgb_frame(antioch.capture_viewport())
            if frame is not None:
                recorder.add(frame)
                telemetry.frame(frame)

    delay = LatencyBuffer(latency_steps)
    q_cmd = ready.copy()
    step = 0
    telemetry.at(0.0)
    telemetry.phase(f"seed {seed}, {variant}: settle")
    for _ in range(round(SETTLE_S / DT)):
        robot.set_dof_position_targets([delay(q_cmd)], dof_indices=indices)
        world.step(render=True)
        capture(step)
        step += 1

    cube_settled = body.get_world_poses()[0].numpy()[0]
    hover = cube_settled + np.array([0.0, 0.0, cube_size / 2 + HOVER_GAP_M])
    tip_pos = tips.get_world_poses()[0].numpy()
    tcp0, grip_offset = tip_pos[0], tip_pos[1] - tip_pos[0]
    grip_distance = float(np.linalg.norm(grip_offset))
    u0 = grip_offset / grip_distance

    def grip_ref(tip, s):
        axis = (1 - s) * u0 + s * up
        return tip + grip_distance * axis / np.linalg.norm(axis)

    seg = hover - tcp0
    side = np.cross(seg / np.linalg.norm(seg), up)
    side = side / (np.linalg.norm(side) or 1.0)
    ic = tcp0 + sc["intruder"]["path_frac"] * seg + sc["intruder"]["lateral_m"] * side + sc["intruder"]["height_m"] * up
    intruder = Box(ic, np.full(3, INTRUDER_HALF_M))
    intruder_move.Set(Gf.Vec3d(*ic))

    plan = Plan(tcp0, hover)
    inject = sc["inject_unsafe"]
    reach_steps = round(REACH_BASE_S / speed / DT)
    chunk_steps = max(1, reach_steps // N_CHUNKS)
    outcome, min_real = "SAFE", math.inf
    t0 = step * DT

    for cid in range(1, N_CHUNKS + 1):
        s0, s1 = (cid - 1) / N_CHUNKS, cid / N_CHUNKS
        chunk_plan = plan
        if inject and inject["chunk_id"] == cid and inject["kind"] == "through_intruder":
            chunk_plan = plan.toward(ic, sc["intruder"]["path_frac"])
        steps_this = chunk_steps // 2 if inject and inject["chunk_id"] == cid and inject["kind"] == "too_fast" else chunk_steps

        attempt, executed = 1, False
        while attempt <= gate.max_attempts:
            predicted = twin.rehearse(chunk_plan, min_jerk(s0), min_jerk(s1), grip_ref, intruder)
            ok = gate.passes(predicted)
            blocked = gate.enabled and not ok
            row = dict(t_start=round(step * DT - t0, 3), chunk_id=cid, attempt=attempt, cell=cell_key(sc),
                       margin_m=gate.margin, twin_min_clearance_m=round(predicted, 4), twin_pass=ok,
                       blocked=blocked, executed=not blocked)
            telemetry.signal("twin_prediction_mm", 1000 * predicted)
            telemetry.phase(f"move {cid} try {attempt}: {'BLOCKED' if blocked else 'RUN'}, "
                            f"twin {1000 * predicted:.1f} mm (margin {1000 * gate.margin:.0f} mm)")
            if blocked:
                log.chunk(**row, real_min_clearance_m=None, real_contact_in_window=None,
                          alloy_note="lift path over intruder")
                chunk_plan = chunk_plan.revised(intruder, attempt, gate.margin, min_jerk(s0), GRIP_R + 0.01)
                plan = chunk_plan
                attempt += 1
                continue
            chunk_min = math.inf
            for k in range(steps_this):
                s = min_jerk(s0 + (s1 - s0) * (k + 1) / steps_this)
                tcp_ref = chunk_plan.tip(s)
                tip_pos = tips.get_world_poses()[0].numpy()
                jac = robot.get_jacobian_matrices().numpy()[0]
                stacked = np.vstack([jac[r, :3][:, columns] for r in rows])
                err = np.concatenate([tcp_ref - tip_pos[0], grip_ref(tcp_ref, s) - tip_pos[1]])
                q_cmd[ARM] += np.clip(IK_GAIN * dls(stacked, err, IK_DAMPING), -IK_MAX_STEP_RAD, IK_MAX_STEP_RAD)
                robot.set_dof_position_targets([delay(q_cmd)], dof_indices=indices)
                world.step(render=True)
                capture(step)
                step += 1
                pts = list(tips.get_world_poses()[0].numpy())
                radii = [TIP_R, GRIP_R]
                if others is not None:
                    extra = others.get_world_poses()[0].numpy()
                    pts += list(extra)
                    radii += [LINK_R] * len(extra)
                now = real_clearance(pts, radii, intruder)
                chunk_min = min(chunk_min, now)
                telemetry.joints(robot.get_dof_positions().numpy()[0, indices])
                telemetry.signal("real_clearance_mm", 1000 * now)
                telemetry.signal("margin_mm", 1000 * gate.margin)
                if chunk_min < TOUCH_M:
                    break
            min_real = min(min_real, chunk_min)
            log.chunk(**row, real_min_clearance_m=round(chunk_min, 4),
                      real_contact_in_window=bool(chunk_min < TOUCH_M), alloy_note="")
            executed = True
            break
        if not executed:
            outcome = "SAFE_STOP"
            break
        if min_real < TOUCH_M:
            outcome = "CONTACT"
            break

    tip_end = tips.get_world_poses()[0].numpy()[0]
    task_done = outcome == "SAFE" and float(np.linalg.norm(tip_end - hover)) <= 0.01
    telemetry.phase(f"outcome: {outcome}, task_done={task_done}")
    summary = log.close(outcome, task_done, round(step * DT - t0, 3))
    if recorder is not None:
        recorder.close()
        run.add_artifact(output / f"twin_check_{variant}_s{seed}.webm", description="Gate run")
    for name in ("config.json", "chunks.jsonl", "summary.json"):
        run.add_artifact(Path(log.dir) / name, description=f"gate log {name}")
    run.add_results({**summary, "seed": seed, "variant": variant, "min_real_clearance_m": min_real if math.isfinite(min_real) else None,
                     "margin_m": gate.margin, "latency_steps": latency_steps, "log_dir": log.dir,
                     "telemetry_frames": telemetry.frames})
    run.check("run finished", True, detail=f"{outcome}, task_done={task_done}")
