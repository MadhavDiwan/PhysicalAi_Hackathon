
import argparse
import json
from pathlib import Path

from so101.simulation_adapter import evaluate_rollout

from so101.alloy_integration import (
    upload_failure,
    load_diagnosis
)

from so101.recovery import generate_correction
from so101.robot_executor import prepare_execution


MAX_ATTEMPTS = 5


def save_json(path, data):

    Path(path).write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )


def process_attempt(
    rollout_path,
    attempt=1,
    diagnosis_path=None
):

    rollout_path = Path(rollout_path)
    directory = rollout_path.parent

    print(f"\n===== ATTEMPT {attempt} =====")

    # STEP 1: Evaluate Antioch simulation

    rollout, evaluation = evaluate_rollout(
        rollout_path
    )

    # STEP 2: PASS branch

    if evaluation["passed"]:

        print("\nSIMULATION PASSED")

        prepare_execution(
            rollout_path,
            evaluation,
            directory / "approved_trajectory.json"
        )

        return {
            "status": "APPROVED_FOR_HARDWARE_REVIEW",
            "attempt": attempt
        }

    # STEP 3: FAIL branch

    print("\nSIMULATION FAILED")

    receipt_path = directory / "alloy_upload.json"

    already_uploaded = False

    if receipt_path.exists():
        receipt = json.loads(
            receipt_path.read_text()
        )

        already_uploaded = (
            receipt.get("rollout_sha256")
            == evaluation["rollout_sha256"]
        )

    if not already_uploaded:

        upload_failure(
            rollout,
            evaluation,
            directory
        )

    # STEP 4: Check whether retry is appropriate

    unknown_required = set(
        evaluation["unknown_checks"]
    ).intersection(
        evaluation["blocking_checks"]
    )

    infrastructure_checks = {
        "telemetry_valid",
        "rollout_completed",
        "sample_timing",
        "camera_frames",
        "vla_outputs"
    }

    infrastructure_failures = infrastructure_checks.intersection(
        evaluation["failed_checks"]
    )

    if unknown_required or infrastructure_failures:

        print("Engineering review required.")
        print("Missing evidence:", sorted(unknown_required))
        print(
            "Infrastructure failures:",
            sorted(infrastructure_failures)
        )

        return {
            "status": "ENGINEERING_REVIEW_REQUIRED",
            "unknown_required": sorted(unknown_required),
            "infrastructure_failures": sorted(
                infrastructure_failures
            )
        }

    if attempt >= MAX_ATTEMPTS:

        print("Maximum retry attempts reached.")

        return {
            "status": "RETRY_LIMIT_REACHED"
        }

    # STEP 5: Obtain Alloy diagnosis

    if diagnosis_path is None:

        print("Waiting for Alloy diagnosis.")

        return {
            "status": "AWAITING_ALLOY_DIAGNOSIS"
        }

    diagnosis = load_diagnosis(diagnosis_path)

    # STEP 6: Generate a correction using OpenAI

    correction = generate_correction(
        original_instruction=rollout.get(
            "original_instruction",
            rollout["instruction"]
        ),
        current_instruction=rollout["instruction"],
        alloy_diagnosis=diagnosis,
        evaluation=evaluation,
        previous_attempts=rollout.get(
            "previous_attempts", []
        )
    )

    save_json(
        directory / "correction.json",
        correction
    )

    if not correction["retry"]:

        return {
            "status": "ENGINEERING_REVIEW_REQUIRED"
        }

    # STEP 7: Prepare the next VLA attempt

    previous_attempts = rollout.get(
        "previous_attempts", []
    )

    history = previous_attempts + [{
        "attempt": attempt,
        "instruction": rollout["instruction"],
        "failed_checks": evaluation["failed_checks"],
        "correction": correction
    }]

    next_attempt = {
        "attempt": attempt + 1,
        "original_instruction": rollout.get(
            "original_instruction",
            rollout["instruction"]
        ),
        "instruction": correction["revised_instruction"],
        "previous_attempts": history
    }

    next_path = directory / "next_attempt.json"

    save_json(next_path, next_attempt)

    print("\n===== NEXT VLA ATTEMPT =====")
    print(next_attempt["instruction"])

    return {
        "status": "RETRY_REQUESTED",
        "request_file": str(next_path)
    }


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rollout",
        required=True
    )

    parser.add_argument(
        "--attempt",
        type=int,
        default=1
    )

    parser.add_argument(
        "--diagnosis",
        default=None
    )

    args = parser.parse_args()

    if not 1 <= args.attempt <= MAX_ATTEMPTS:
        parser.error("Attempt must be between 1 and 5.")

    result = process_attempt(
        rollout_path=args.rollout,
        attempt=args.attempt,
        diagnosis_path=args.diagnosis
    )

    print("\n===== FINAL STATUS =====")
    print(json.dumps(result, indent=2))
