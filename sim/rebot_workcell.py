"""Seeed reBot Arm B601-DM on the Alloy workcell: unfold, hover square over a cube, fold back, on video.

The B601 is not in the Antioch catalog. This scenario references the USD converted from Seeed's
URDF (github.com/Seeed-Projects/reBot-DevArm, CERN-OHL-W-2.0) from a folder on the session.
That folder is git-ignored and so is never synced; copy it to the session, then run there:

    tar -czf /tmp/rebot-b601.tgz -C models/rebot-b601-dm-usd ReBot_Arm_DM
    uv run --no-sync antioch service cp --session "$SESSION" /tmp/rebot-b601.tgz \\
        sim:/workspace/project/rebot-b601.tgz
    uv run --no-sync antioch service exec --session "$SESSION" -- \\
        mkdir -p /workspace/project/models/rebot-b601-dm-usd
    uv run --no-sync antioch service exec --session "$SESSION" -- \\
        tar -xzf /workspace/project/rebot-b601.tgz -C /workspace/project/models/rebot-b601-dm-usd
    uv run --no-sync antioch scenario run rebot_workcell --session "$SESSION" --no-stream
"""

from typing import Literal

import antioch

from sim.motion import Telemetry, WebmVideo, dls, min_jerk, quat_to_matrix, rgb_frame, rotation_error

DT = 1 / 120
CUBES = {"small": "Cube_Small", "medium": "Cube_Medium", "large": "Cube_Large"}
# The B601 reaches along its +x. Turned 90 degrees at the workcell's RobotMount, it faces +y,
# across the tabletop; its 200 x 140 mm base plate then sits flush with the table's back edge.
ROBOT_YAW_DEG = 90.0
DROP_M = 0.002  # start the cube just above the tabletop so it settles under gravity
HOVER_GAP_M = 0.03  # fingertips above the cube top while hovering
JAW_CLEARANCE_M = 0.02  # open each jaw this far beyond the cube's side
SETTLE_S, UNFOLD_S, REACH_S, HOVER_S, RETURN_S, FOLD_S, REST_S = 0.5, 2.0, 2.0, 1.0, 2.0, 2.0, 0.5
ARM_JOINTS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
# All joints at zero is the folded rest pose. Ready points the gripper straight down 25 cm ahead
# of and 15 cm above the base. Higher than that, pointing down runs joint4 into its 90 degree
# limit; here it keeps 11 degrees of margin (measured on Isaac Sim 6.0.1).
READY_RAD = (0.0, -1.50, -1.33, 1.38, 0.0, 0.0)
# Metres of position error worth one radian of orientation error when both are solved together.
ORIENTATION_WEIGHT = 0.3
IK_GAIN, IK_DAMPING, IK_MAX_STEP_RAD = 0.25, 0.05, 0.02
VIDEO_EVERY = 4  # capture every 4th 120 Hz step: 30 fps, so the video plays in real time
ROBOT_USD = "models/rebot-b601-dm-usd/ReBot_Arm_DM/ReBot_Arm_DM.usda"


@antioch.scenario(
    tags=["rebot", "workcell"],
    capture=False,
    config=antioch.SimulationConfig(physics_dt=DT, render_dt=DT, viewport_updates=True),
)
def rebot_workcell(
    run: antioch.ScenarioRun,
    cube: Literal["small", "medium", "large"] = "medium",
    cube_forward_m: float = antioch.param(
        0.30, ge=0.20, le=0.40, description="Cube centre ahead of the robot base"
    ),
    cube_lateral_m: float = antioch.param(
        0.0, ge=-0.20, le=0.20, description="Cube centre to the robot's left (negative: right)"
    ),
    video: bool = antioch.param(True, description="Record reach.webm of the whole run"),
    robot_usd: str = antioch.param(
        ROBOT_USD, description="B601-DM USD on the session, absolute or relative to the project"
    ),
    workcell_version: str = "1.0.1",
    cube_set_version: str = "1.0.0",
) -> None:
    """Unfold the B601 from rest, hover its open gripper square over one cube, and fold back."""
    import math
    import os
    from pathlib import Path

    import numpy as np
    from isaacsim.core.experimental.prims import Articulation, RigidPrim
    from isaacsim.core.utils.viewports import set_camera_view
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom, UsdLux, UsdPhysics

    usd_path = Path(robot_usd)
    if not usd_path.is_absolute():
        usd_path = Path(os.environ.get("ANTIOCH_PROJECT_DIR", ".")) / usd_path
    if not usd_path.is_file():
        raise FileNotFoundError(
            f"{usd_path} is not on this session. models/ is git-ignored and never synced: copy the "
            "converted B601 to the session first (commands in sim/rebot_workcell.py) and run with --session."
        )

    world = antioch.world()
    stage = antioch.stage()
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)

    # Table at the world origin; its own attributes give the surface height and robot mount.
    workcell = antioch.load_asset(
        "hackathon/so101-workcell", prim_path="/World/workcell", version=workcell_version
    )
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
    stage.DefinePrim("/World/robot_mount/rebot", "Xform").GetReferences().AddReference(str(usd_path))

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
    names = list(robot.dof_names)
    arm = [names.index(joint) for joint in ARM_JOINTS]
    # finger_right mirrors finger_left through the asset's mimic joint and has no drive of its
    # own, so finger_left's target alone sets the jaw. The fingertips meet at zero, which makes
    # the jaw gap left minus right (measured on the converted asset's colliders).
    finger_l, finger_r = names.index("finger_left"), names.index("finger_right")
    lower, upper = (a.numpy()[0] for a in robot.get_dof_limits())
    rest = np.zeros(len(names))
    ready = rest.copy()
    ready[arm] = READY_RAD
    ready[finger_l] = min(cube_size / 2 + JAW_CLEARANCE_M, float(upper[finger_l]))
    robot.set_dof_positions([rest])
    robot.set_dof_velocities([np.zeros(len(names))])
    robot.set_dof_position_targets([rest])
    body = RigidPrim(paths=cube_path)

    # end_link sits at the fingertip centre with +x pointing out of the jaws and the fingers
    # sliding along +y, so it is the tool point and frame. The fixed-base Jacobian omits the
    # root link, hence the -1.
    links = {
        p.GetName(): str(p.GetPath())
        for p in Usd.PrimRange(robot_root, Usd.TraverseInstanceProxies())
        if p.HasAPI(UsdPhysics.RigidBodyAPI)
    }
    tip = RigidPrim(paths=links["end_link"])
    tip_row = int(robot.get_link_indices("end_link").numpy()[0]) - 1
    weights = np.array([1.0, 1.0, 1.0] + [ORIENTATION_WEIGHT] * 3)
    # Pointing down with the jaws closing along the robot's left-right axis, onto two cube faces.
    # Either jaw may face left; the reach keeps whichever is nearer so the wrist never half-turns.
    down = np.array([0.0, 0.0, -1.0])
    square = [np.column_stack([down, side, np.cross(down, side)]) for side in (left, -left)]

    output = Path("outputs/rebot_workcell")
    output.mkdir(parents=True, exist_ok=True)
    set_camera_view(eye=[1.1, 0.6, 1.05], target=[0.0, -0.08, 0.62])
    antioch.capture_viewport()  # discard the initial pre-scene frame
    recorder = WebmVideo(output / "reach.webm", fps=round(1 / (DT * VIDEO_EVERY))) if video else None

    settle_end = round(SETTLE_S / DT)
    unfold_end = settle_end + round(UNFOLD_S / DT)
    reach_end = unfold_end + round(REACH_S / DT)
    hover_end = reach_end + round(HOVER_S / DT)
    return_end = hover_end + round(RETURN_S / DT)
    fold_end = return_end + round(FOLD_S / DT)
    total = fold_end + round(REST_S / DT)
    hover_window = hover_end - round(0.5 / DT)
    telemetry = Telemetry(ARM_JOINTS)
    phases = {
        0: "settle", settle_end: "unfold", unfold_end: "reach", reach_end: "hover",
        hover_end: "return", return_end: "fold", fold_end: "rest",
    }  # fmt: skip

    q_cmd = rest.copy()
    cube_track, hover_poses, hover_jaws = [], [], []
    base_error = 0.0
    tip_lowest = math.inf
    still = None
    for step in range(total):
        run.raise_if_cancelled()
        telemetry.at(step * DT)
        if step in phases:
            telemetry.phase(phases[step])
        tip_pos, tip_quat = (a.numpy()[0] for a in tip.get_world_poses())
        tip_rot = quat_to_matrix(tip_quat)
        if settle_end <= step < unfold_end:
            # Unfold from rest to ready in joint space, opening the jaws on the way.
            q_cmd = rest + min_jerk((step - settle_end + 1) / (unfold_end - settle_end)) * (ready - rest)
        elif step == unfold_end:
            # Aim from where the cube actually settled (privileged simulator state, no perception).
            cube_settled = cube_track[-1]
            hover = cube_settled + np.array([0.0, 0.0, cube_size / 2 + HOVER_GAP_M])
            tip0 = tip_pos
            target_rot = min(square, key=lambda r: float(np.linalg.norm(rotation_error(r, tip_rot))))
        if unfold_end <= step < hover_end:
            # Straight min-jerk line to the hover point, holding the gripper square to the cube.
            s = min_jerk((step - unfold_end + 1) / (reach_end - unfold_end))
            tip_ref = tip0 + s * (hover - tip0)
            error = np.concatenate([tip_ref - tip_pos, rotation_error(target_rot, tip_rot)])
            jacobian = robot.get_jacobian_matrices().numpy()[0][tip_row][:, arm]
            step_rad = dls(weights[:, None] * jacobian, weights * error, IK_DAMPING)
            # Accumulate on the command, not the measured angle: the soft drives sag under
            # gravity by more than one step, and this integral action removes that offset.
            q_cmd[arm] = np.clip(
                q_cmd[arm] + np.clip(IK_GAIN * step_rad, -IK_MAX_STEP_RAD, IK_MAX_STEP_RAD),
                lower[arm],
                upper[arm],
            )
            q_hold = q_cmd.copy()
        elif hover_end <= step < return_end:
            q_cmd = q_hold + min_jerk((step - hover_end + 1) / (return_end - hover_end)) * (ready - q_hold)
        elif return_end <= step < fold_end:
            q_cmd = ready + min_jerk((step - return_end + 1) / (fold_end - return_end)) * (rest - ready)
        robot.set_dof_position_targets([q_cmd])
        world.step(render=True)
        telemetry.at((step + 1) * DT)

        cube_track.append(body.get_world_poses()[0].numpy()[0])
        base = robot.get_world_poses()[0].numpy()[0]
        base_error = max(base_error, float(np.linalg.norm(base - mount)))
        tip_pos, tip_quat = (a.numpy()[0] for a in tip.get_world_poses())
        q_now = robot.get_dof_positions().numpy()[0]
        telemetry.joints(q_now[arm])
        telemetry.signal("jaw_gap_mm", 1000 * (q_now[finger_l] - q_now[finger_r]))
        if step >= settle_end:
            tip_lowest = min(tip_lowest, float(tip_pos[2]))
            telemetry.signal(
                "cube_moved_mm", 1000 * np.linalg.norm(cube_track[-1] - cube_track[settle_end - 1])
            )
        if unfold_end <= step < hover_end:
            telemetry.signal("tip_error_mm", 1000 * np.linalg.norm(tip_ref - tip_pos))
            angle_error = np.linalg.norm(rotation_error(target_rot, quat_to_matrix(tip_quat)))
            telemetry.signal("gripper_angle_error_deg", math.degrees(angle_error))
        if hover_window <= step < hover_end:
            hover_poses.append((tip_pos.copy(), quat_to_matrix(tip_quat)))
            hover_jaws.append(q_now[[finger_l, finger_r]])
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
    hover_errors = np.array([np.linalg.norm(p - hover) for p, _ in hover_poses])
    turn_errors = np.degrees([np.linalg.norm(rotation_error(target_rot, r)) for _, r in hover_poses])
    last_rot = hover_poses[-1][1]
    tilt_deg = math.degrees(math.acos(min(1.0, float(last_rot[:, 0] @ down))))
    jaw_yaw_deg = math.degrees(math.acos(min(1.0, abs(float(last_rot[:, 1] @ left)))))
    hover_jaws = np.asarray(hover_jaws)
    jaw_gap = float((hover_jaws[:, 0] - hover_jaws[:, 1]).min())
    mirror_error = float(np.abs(hover_jaws[:, 0] + hover_jaws[:, 1]).max())
    rest_joint_error = float(np.abs(robot.get_dof_positions().numpy()[0, arm]).max())

    run.add_results(
        {
            "robot_usd": str(usd_path),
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
            "ready_rad": list(READY_RAD),
            "hover_rad": q_hold[arm].tolist(),
            "hover_target_m": hover.tolist(),
            "hover_tip_m": hover_poses[-1][0].tolist(),
            "hover_error_mean_m": float(hover_errors.mean()),
            "hover_error_max_m": float(hover_errors.max()),
            "gripper_orientation_error_max_deg": float(turn_errors.max()),
            "gripper_tilt_deg": tilt_deg,
            "jaw_yaw_error_deg": jaw_yaw_deg,
            "jaw_gap_m": jaw_gap,
            "finger_mirror_error_max_m": mirror_error,
            "tip_lowest_above_cube_top_m": tip_lowest - float(cube_settled[2] + cube_size / 2),
            "rest_max_joint_error_rad": rest_joint_error,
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
        bool(hover_errors.mean() <= 0.002),
        detail=f"tip error over last 0.5 s: mean {hover_errors.mean() * 1000:.2f} mm, "
        f"max {hover_errors.max() * 1000:.2f} mm",
    )
    run.check(
        "gripper square over cube",
        bool(turn_errors.max() <= 2.0),
        detail=f"{turn_errors.max():.2f} deg worst; {tilt_deg:.2f} deg from vertical, jaws {jaw_yaw_deg:.2f} deg off the cube faces",
    )
    run.check(
        "jaws open around cube",
        jaw_gap >= cube_size + 0.02 and mirror_error <= 0.001,
        detail=f"gap {jaw_gap * 1000:.1f} mm for a {cube_size * 1000:.0f} mm cube, fingers mirror within "
        f"{mirror_error * 1000:.2f} mm",
    )
    run.check(
        "cube undisturbed by arm", cube_disturbance <= 0.002, detail=f"moved {cube_disturbance * 1000:.2f} mm"
    )
    run.check("arm folded back to rest", rest_joint_error <= 0.05, detail=f"{rest_joint_error:.4f} rad")

    run.check("hover frame captured", still is not None)
    if still is not None:
        Image.fromarray(still).save(output / "rebot_workcell.png")
        run.add_artifact(
            output / "rebot_workcell.png", description="Open gripper hovering square over the cube"
        )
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
