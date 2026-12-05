
import json
import hashlib
from pathlib import Path

from so101.evaluator import Config, evaluate, save_report


def evaluate_rollout(rollout_path):

    rollout_path = Path(rollout_path)
    raw = rollout_path.read_bytes()
    rollout = json.loads(raw)

    task_type = rollout.get("task_type", "pick_and_place")

    required_checks = [
        "verified_grasp",
        "no_unintended_drop"
    ]

    if task_type == "pick_and_place":
        required_checks.append("object_released")

    report = evaluate(
        rollout["telemetry"],
        initial_cube_position=rollout["initial_cube_position"],
        lower=rollout["lower"],
        upper=rollout["upper"],
        target_position=rollout.get("target_position"),
        invalid_actions=rollout.get("invalid_actions"),
        completed=rollout.get("completed"),
        contact_monitor_complete=rollout.get(
            "contact_monitor_complete", False
        ),
        task=task_type,
        required_extra=tuple(required_checks),
        config=Config(
            lift_m=0.05,
            lift_hold_s=1.0,
            placement_m=0.03,
            max_duration_s=20.0
        )
    )

    report["rollout_sha256"] = hashlib.sha256(raw).hexdigest()

    report_path = rollout_path.parent / "evaluation.json"

    save_report(report_path, report)

    print("\n===== EVALUATION =====")

    for name, check in report["checks"].items():
        print(f"{name}: {check['status']}")

    print("Overall result:", report["status"])
    print("Blocking checks:", report["blocking_checks"])

    return rollout, report
