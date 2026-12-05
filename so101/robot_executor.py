import json
import hashlib

from pathlib import Path

from so101.recording import (
    JOINTS,
    from_sim,
    to_sim
)


def prepare_execution(
    rollout_path,
    evaluation,
    output_dir
):

    rollout_path = Path(rollout_path)
    output_dir = Path(output_dir)

    if evaluation.get("passed") is not True:

        raise RuntimeError(
            "Execution blocked: simulation failed."
        )

    if evaluation.get("blocking_checks"):

        raise RuntimeError(
            "Execution blocked: unresolved checks."
        )

    raw = rollout_path.read_bytes()

    digest = hashlib.sha256(
        raw
    ).hexdigest()

    if evaluation.get("rollout_sha256") != digest:

        raise RuntimeError(
            "Evaluation does not match trajectory."
        )

    rollout = json.loads(raw)

    lower = rollout["lower"]
    upper = rollout["upper"]

    trajectory = []

    for row in rollout["telemetry"]:

        hardware_targets = from_sim(
            row["joint_targets_rad"],
            lower,
            upper
        )

        # Verify the unit conversion does not produce
        # commands outside the simulated joint limits.

        to_sim(
            hardware_targets,
            lower,
            upper
        )

        trajectory.append({

            "sim_time": row["sim_time"],

            "joint_targets": hardware_targets,

            "simulated_joint_targets_rad": row[
                "joint_targets_rad"
            ]
        })

    if not trajectory:

        raise RuntimeError(
            "Approved trajectory is empty."
        )

    execution_plan = {

        "simulation_passed": True,

        # Passing simulation alone does not authorize
        # physical robot movement.

        "hardware_execution_authorized": False,

        "instruction": rollout["instruction"],

        "rollout_sha256": digest,

        "robot": "SO-101",

        "joint_order": list(JOINTS),

        "initial_state_rad": rollout.get(
            "initial_joint_positions_rad"
        ),

        "initial_cube_position": rollout.get(
            "initial_cube_position"
        ),

        "target_position": rollout.get(
            "target_position"
        ),

        "units": {
            "joints": "degrees",
            "gripper": "0_100"
        },

        "simulation_metrics": evaluation[
            "metrics"
        ],

        "trajectory": trajectory
    }

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "approved_trajectory.json"
    )

    output_path.write_text(
        json.dumps(
            execution_plan,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n===== APPROVED TRAJECTORY =====")

    print(
        "Number of actions:",
        len(trajectory)
    )

    print(
        "Trajectory exported:",
        output_path
    )

    print(
        "Physical execution requires hardware review."
    )

    return output_path