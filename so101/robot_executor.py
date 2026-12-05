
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
    output_path
):

    rollout_path = Path(rollout_path)
    output_path = Path(output_path)

    if evaluation.get("passed") is not True:
        raise RuntimeError(
            "Execution blocked: simulation failed."
        )

    if evaluation.get("blocking_checks"):
        raise RuntimeError(
            "Execution blocked: unresolved evaluation checks."
        )

    raw = rollout_path.read_bytes()

    digest = hashlib.sha256(raw).hexdigest()

    if evaluation.get("rollout_sha256") != digest:
        raise RuntimeError(
            "Evaluation does not match the rollout."
        )

    rollout = json.loads(raw)

    lower = rollout["lower"]
    upper = rollout["upper"]

    trajectory = []

    for row in rollout["telemetry"]:

        targets = from_sim(
            row["joint_targets_rad"],
            lower,
            upper
        )

        # Validate the converted command again.
        to_sim(targets, lower, upper)

        trajectory.append({
            "sim_time": row["sim_time"],
            "joint_targets": targets
        })

    execution_plan = {
        "simulation_passed": True,
        "hardware_execution_authorized": False,
        "rollout_sha256": digest,
        "joint_order": list(JOINTS),
        "initial_state_rad": rollout["telemetry"][0][
            "joint_positions_rad"
        ],
        "initial_cube_position": rollout[
            "initial_cube_position"
        ],
        "units": {
            "joints": "degrees",
            "gripper": "0_100"
        },
        "trajectory": trajectory
    }

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    output_path.write_text(
        json.dumps(
            execution_plan,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n===== EXECUTION PLAN =====")
    print("Simulation passed.")
    print("Trajectory exported:", output_path)
    print("Physical hardware review required.")

    return execution_plan
