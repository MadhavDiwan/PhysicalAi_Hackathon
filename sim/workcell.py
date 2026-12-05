"""SO-101 on the Alloy workcell: reach to hover over a catalog cube and return, recorded on video."""

from typing import Literal

import antioch

from sim.motion import Telemetry, WebmVideo, dls, min_jerk, rgb_frame
from so101.recording import KEYS, dof_indices, to_sim

DT = 1 / 120
CUBES = {"small": "Cube_Small", "medium": "Cube_Medium", "large": "Cube_Large"}
# The SO-101 model reaches along its +x. Turned 90 degrees at the workcell's RobotMount
# (back edge of the table), it faces +y, across the tabletop.
ROBOT_YAW_DEG = 90.0
DROP_M = 0.002  # start the cube just above the tabletop so it settles under gravity
# Gripper tip above the cube top while hovering. Pointing straight down, the tip reaches about
# 8 cm above the table across the cube placement range (measured on Isaac Sim 6.0.1); higher
# runs out of wrist travel. A 3 cm gap keeps even the 5.5 cm cube inside that.
HOVER_GAP_M = 0.03
SETTLE_S, REACH_S, HOVER_S, RETURN_S, REST_S = 0.5, 2.0, 1.0, 2.0, 0.5  # simulated seconds
ARM = [0, 1, 2, 3]  # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, in KEYS order
IK_GAIN, IK_DAMPING, IK_MAX_STEP_RAD = 0.25, 0.05, 0.02
VIDEO_EVERY = 4  # capture every 4th 120 Hz step: 30 fps, so the video plays in real time


def _repair_transform_order(root) -> list[str]:
    """Reorder ["scale", "translate"] xform ops to ["translate", "scale"] under ``root``.

    hackathon/so101-workcell@1.0.0 authors every part scale-then-translate. USD applies the
    last op first, so each offset is scaled as well: the 42 cm tabletop lands on the floor
    and the legs bunch up through its centre. This does nothing to an asset already correct.
    """
    from pxr import Usd, UsdGeom

    repaired = []
    for prim in Usd.PrimRange(root):
        xformable = UsdGeom.Xformable(prim)
        if not xformable:
            continue
        ops = xformable.GetOrderedXformOps()
        if [op.GetOpType() for op in ops] == [UsdGeom.XformOp.TypeScale, UsdGeom.XformOp.TypeTranslate]:
            xformable.SetXformOpOrder([ops[1], ops[0]])
            repaired.append(str(prim.GetPath()))
    return repaired


@antioch.scenario(
    tags=["so101", "workcell"],
    capture=False,
    config=antioch.SimulationConfig(physics_dt=DT, render_dt=DT, viewport_updates=True),
)
def so101_workcell(
    run: antioch.ScenarioRun,
    cube: Literal["small", "medium", "large"] = "medium",
    cube_forward_m: float = antioch.param(
        0.20, ge=0.15, le=0.24, description="Cube centre distance in front of the robot base"
    ),
    cube_lateral_m: float = antioch.param(
        0.0, ge=-0.10, le=0.10, description="Cube centre offset to the robot's left"
    ),
    video: bool = antioch.param(True, description="Record reach.webm of the whole run"),
    robot_asset: str = "robots/so101-follower",
    robot_version: str = "v2",
    workcell_version: str = "1.0.0",
    cube_set_version: str = "1.0.0",
) -> None:
    """Mount the arm on the workcell, hover the open gripper over one cube, and return to ready."""
    import math
    from pathlib import Path

    import numpy as np
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.utils.viewports import set_camera_view
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

    world = antioch.world()
    stage = antioch.stage()
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)

    # Table at the world origin; its own attributes give the surface height and robot mount.
    workcell = antioch.load_asset(
        "hackathon/so101-workcell", prim_path="/World/workcell", version=workcell_version
    )
    repaired = _repair_transform_order(workcell)
    surface_z = float(workcell.GetAttribute("workcell:surface_height_m").Get())
    mount_prim = stage.GetPrimAtPath("/World/workcell/RobotMount")
    mount = np.array(mount_prim.GetAttribute("workcell:recommended_pose_m").Get(), dtype=float)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    top = bounds.ComputeWorldBound(stage.GetPrimAtPath("/World/workcell/Tabletop")).ComputeAlignedRange()
    tabletop_top = float(top.GetMax()[2])
    legs_top = max(
        float(bounds.ComputeWorldBound(leg).ComputeAlignedRange().GetMax()[2])
        for leg in workcell.GetChildren()
        if leg.GetName().startswith("Leg_")
    )

    robot_frame = UsdGeom.Xform.Define(stage, "/World/robot_mount")
    robot_frame.AddTranslateOp().Set(Gf.Vec3d(*mount))
    robot_frame.AddRotateZOp().Set(ROBOT_YAW_DEG)
    antioch.load_asset(robot_asset, prim_path="/World/robot_mount/so101", version=robot_version)

    # Load the cube set, keep only the requested cube, and move the set so that cube sits
    # cube_forward_m ahead of and cube_lateral_m left of the robot base, on the tabletop.
    cube_frame = UsdGeom.Xform.Define(stage, "/World/cube_mount")
    antioch.load_asset(
        "hackathon/so101-cube-set", prim_path="/World/cube_mount/set", version=cube_set_version
    )
    for label, name in CUBES.items():
        if label != cube:
            stage.GetPrimAtPath(f"/World/cube_mount/set/{name}").SetActive(False)
    cube_path = f"/World/cube_mount/set/{CUBES[cube]}"
    cube_prim = stage.GetPrimAtPath(cube_path)
    cube_size = float(cube_prim.GetAttribute("size").Get())
    cube_mass = float(cube_prim.GetAttribute("physics:mass").Get())
    cube_offset = np.array(cube_prim.GetAttribute("xformOp:translate").Get(), dtype=float)
    yaw = math.radians(ROBOT_YAW_DEG)
    forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    cube_start = mount + cube_forward_m * forward + cube_lateral_m * left
    cube_start[2] = surface_z + cube_size / 2 + DROP_M
    cube_frame.AddTranslateOp().Set(Gf.Vec3d(*(cube_start - cube_offset)))

    world.reset()
    robot_root = stage.GetPrimAtPath("/World/robot_mount")
    roots = [str(p.GetPath()) for p in Usd.PrimRange(robot_root) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    if len(roots) != 1:
        raise ValueError(f"expected one articulation root, found {roots}")
    robot = Articulation(roots[0])
    indices = dof_indices(list(robot.dof_names))
    lower, upper = (a.numpy()[0, indices].tolist() for a in robot.get_dof_limits())
    # Upright "L" pose with the gripper open: clear of the table and the cube.
    ready = np.asarray(to_sim({**dict.fromkeys(KEYS, 0), "gripper.pos": 30}, lower, upper))
    robot.set_dof_positions([ready], dof_indices=indices)
    robot.set_dof_velocities(np.zeros((1, len(indices))), dof_indices=indices)
    robot.set_dof_position_targets([ready], dof_indices=indices)
    body = RigidPrim(paths=cube_path)

    # Servo two points: the gripper tip and the gripper link behind it. Stacking their position
    # Jacobians controls where the tip is and which way the gripper points, without orientation
    # maths. The fixed-base Jacobian omits the root link, hence the -1.
    links = {
        p.GetName(): str(p.GetPath()) for p in Usd.PrimRange(robot_root) if p.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    tips = RigidPrim(paths=[links["gripper_frame_link"], links["gripper_link"]])
    rows = [
        int(robot.get_link_indices(name).numpy()[0]) - 1 for name in ("gripper_frame_link", "gripper_link")
    ]
    columns = [indices[i] for i in ARM]
    up = np.array([0.0, 0.0, 1.0])

    output = Path("outputs/workcell")
    output.mkdir(parents=True, exist_ok=True)
    set_camera_view(eye=[0.8, 0.35, 0.8], target=[0.0, -0.02, 0.47])
    antioch.capture_viewport()  # discard the initial pre-scene frame
    recorder = WebmVideo(output / "reach.webm", fps=round(1 / (DT * VIDEO_EVERY))) if video else None

    settle_end = round(SETTLE_S / DT)
    reach_end = settle_end + round(REACH_S / DT)
    hover_end = reach_end + round(HOVER_S / DT)
    return_end = hover_end + round(RETURN_S / DT)
    total = return_end + round(REST_S / DT)
    hover_window = hover_end - round(0.5 / DT)
    telemetry = Telemetry(KEYS)
    phases = {0: "settle", settle_end: "reach", reach_end: "hover", hover_end: "return", return_end: "rest"}

    q_cmd = ready.copy()
    cube_track, hover_tips = [], []
    base_error = 0.0
    tcp_lowest = math.inf
    still = None
    for step in range(total):
        run.raise_if_cancelled()
        telemetry.at(step * DT)
        if step in phases:
            telemetry.phase(phases[step])
        tip_pos = tips.get_world_poses()[0].numpy()  # [gripper tip, gripper link]
        if step == settle_end:
            # Aim from where the cube actually settled (privileged simulator state, no perception).
            cube_settled = cube_track[-1]
            hover = cube_settled + np.array([0.0, 0.0, cube_size / 2 + HOVER_GAP_M])
            tcp0, grip_offset = tip_pos[0], tip_pos[1] - tip_pos[0]
            grip_distance = float(np.linalg.norm(grip_offset))
            u0 = grip_offset / grip_distance
        if settle_end <= step < hover_end:
            # Move the tip along a straight line and turn the gripper from horizontal to pointing down.
            s = min_jerk((step - settle_end) / (reach_end - settle_end))
            tcp_ref = tcp0 + s * (hover - tcp0)
            axis = (1 - s) * u0 + s * up
            grip_ref = tcp_ref + grip_distance * axis / np.linalg.norm(axis)
            jacobian = robot.get_jacobian_matrices().numpy()[0]
            stacked = np.vstack([jacobian[row, :3][:, columns] for row in rows])
            error = np.concatenate([tcp_ref - tip_pos[0], grip_ref - tip_pos[1]])
            # Accumulate on the command, not the measured angle: the soft drives sag under
            # gravity by more than one step, and this integral action removes that offset.
            q_cmd[ARM] += np.clip(
                IK_GAIN * dls(stacked, error, IK_DAMPING), -IK_MAX_STEP_RAD, IK_MAX_STEP_RAD
            )
            if step >= hover_window:
                hover_tips.append(tip_pos.copy())
            q_hold = q_cmd.copy()
        elif hover_end <= step < return_end:
            s = min_jerk((step - hover_end + 1) / (return_end - hover_end))
            q_cmd = q_hold + s * (ready - q_hold)
        robot.set_dof_position_targets([q_cmd], dof_indices=indices)
        world.step(render=True)
        telemetry.at((step + 1) * DT)

        cube_track.append(body.get_world_poses()[0].numpy()[0])
        base = robot.get_world_poses()[0].numpy()[0]
        base_error = max(base_error, float(np.linalg.norm(base - mount)))
        telemetry.joints(robot.get_dof_positions().numpy()[0, indices])
        if step >= settle_end:
            tip_now = tips.get_world_poses()[0].numpy()[0]
            tcp_lowest = min(tcp_lowest, float(tip_now[2]))
            telemetry.signal(
                "cube_moved_mm", 1000 * np.linalg.norm(cube_track[-1] - cube_track[settle_end - 1])
            )
            if step < hover_end:
                telemetry.signal("tip_error_mm", 1000 * np.linalg.norm(tcp_ref - tip_now))
        if recorder is not None and step % VIDEO_EVERY == 0:
            frame = rgb_frame(antioch.capture_viewport())
            if frame is not None:
                recorder.add(frame)
                telemetry.frame(frame)
        if step == hover_end - 1:
            still = rgb_frame(antioch.capture_viewport())

    cube_track = np.asarray(cube_track)
    window = round(0.25 / DT)
    settle_speed = float(np.linalg.norm(cube_track[settle_end - 1] - cube_track[settle_end - 1 - window]))
    settle_speed /= window * DT
    rest_error = abs(float(cube_settled[2]) - (tabletop_top + cube_size / 2))
    settle_drift = float(np.linalg.norm(cube_settled[:2] - cube_start[:2]))
    cube_disturbance = float(np.linalg.norm(cube_track[settle_end:] - cube_settled, axis=1).max())
    hover_tips = np.asarray(hover_tips)
    hover_errors = np.linalg.norm(hover_tips[:, 0] - hover, axis=1)
    pointing = hover_tips[-1, 1] - hover_tips[-1, 0]
    tilt_deg = math.degrees(math.acos(float(pointing[2] / np.linalg.norm(pointing))))
    return_error = float(np.abs(robot.get_dof_positions().numpy()[0, indices] - ready).max())

    run.add_results(
        {
            "workcell_parts_repaired": len(repaired),
            "tabletop_top_m": tabletop_top,
            "tabletop_xy_range_m": [list(top.GetMin())[:2], list(top.GetMax())[:2]],
            "robot_mount_m": mount.tolist(),
            "robot_base_max_error_m": base_error,
            "cube": cube,
            "cube_size_m": cube_size,
            "cube_mass_kg": cube_mass,
            "cube_start_m": cube_start.tolist(),
            "cube_settled_m": cube_settled.tolist(),
            "cube_rest_height_error_m": rest_error,
            "cube_settle_speed_m_s": settle_speed,
            "cube_max_disturbance_m": cube_disturbance,
            "hover_target_m": hover.tolist(),
            "hover_tip_m": hover_tips[-1, 0].tolist(),
            "hover_error_mean_m": float(hover_errors.mean()),
            "hover_error_max_m": float(hover_errors.max()),
            "gripper_tilt_deg": tilt_deg,
            "tip_lowest_above_cube_top_m": tcp_lowest - float(cube_settled[2] + cube_size / 2),
            "return_max_joint_error_rad": return_error,
        }
    )
    run.check(
        "tabletop at authored height",
        abs(tabletop_top - surface_z) <= 1e-3 and legs_top <= tabletop_top + 1e-6,
        detail=f"top {tabletop_top:.4f} m (authored {surface_z:.2f}), legs reach {legs_top:.4f} m",
    )
    run.check("robot base stayed on mount", base_error <= 0.005, detail=f"{base_error * 1000:.2f} mm")
    run.check(
        "cube resting on tabletop",
        rest_error <= 0.003 and settle_speed <= 0.01 and settle_drift <= 0.005,
        detail=f"height error {rest_error * 1000:.2f} mm, speed {settle_speed * 1000:.2f} mm/s, "
        f"drift {settle_drift * 1000:.2f} mm",
    )
    run.check(
        "gripper hovering over cube",
        bool(hover_errors.mean() <= 0.005),
        detail=f"tip error over last 0.5 s: mean {hover_errors.mean() * 1000:.2f} mm, "
        f"max {hover_errors.max() * 1000:.2f} mm",
    )
    run.check("gripper pointing down", tilt_deg <= 5.0, detail=f"{tilt_deg:.2f} deg from vertical")
    run.check(
        "cube undisturbed by arm", cube_disturbance <= 0.002, detail=f"moved {cube_disturbance * 1000:.2f} mm"
    )
    run.check("arm returned to ready", return_error <= 0.05, detail=f"{return_error:.4f} rad")

    run.check("hover frame captured", still is not None)
    if still is not None:
        Image.fromarray(still).save(output / "workcell.png")
        run.add_artifact(output / "workcell.png", description="Open gripper hovering over the cube")
    if recorder is not None:
        expected = -(-total // VIDEO_EVERY)
        decoded = recorder.close()
        run.add_results(
            {
                "video_frames_written": recorder.frames,
                "video_frames_decoded": decoded,
                "video_frames_refitted": recorder.refitted,
                "telemetry_frames": telemetry.frames,
            }
        )
        run.check(
            "video recorded",
            decoded == recorder.frames and decoded >= 0.9 * expected,
            detail=f"{decoded}/{expected} frames decode at {recorder.fps} fps",
        )
        if decoded:
            run.add_artifact(output / "reach.webm", description="Whole run at real-time speed, 30 fps")
