import argparse
import json
import hashlib

from pathlib import Path

from dotenv import load_dotenv

from so101.simulation_adapter import (
    evaluate_rollout
)

from so101.alloy_integration import (
    create_mcap,
    upload_failure,
    create_diagnosis_placeholder,
    load_saved_diagnosis
)

from so101.recovery import (
    generate_correction,
    save_vla_input
)

from so101.robot_executor import (
    prepare_execution
)

load_dotenv()


INPUT_DIR = Path("inputs")

OUTPUT_DIR = Path("outputs/pipeline")


def save_json(path, data):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        json.dumps(
            data,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )


def process_simulation(
    simulation_path,
    offline=False
):

    simulation_path = Path(
        simulation_path
    )

    digest = hashlib.sha256(
        simulation_path.read_bytes()
    ).hexdigest()

    output_dir = OUTPUT_DIR / (
        simulation_path.stem
        + "-"
        + digest[:12]
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)

    print(
        "PROCESSING:",
        simulation_path.name
    )

    print(
        "OUTPUT:",
        output_dir
    )

    print("=" * 60)

    # Remove stale handoffs so a failed or
    # interrupted rerun cannot expose an old approval.

    for filename in [
        "approved_trajectory.json",
        "vla_input.json",
        "result.json"
    ]:

        (output_dir / filename).unlink(
            missing_ok=True
        )

    # =====================================
    # STEP 1: EVALUATE SIMULATION
    # =====================================

    rollout, evaluation = evaluate_rollout(
        simulation_path,
        output_dir
    )

    # =====================================
    # STEP 2: PASS BRANCH
    # =====================================

    if evaluation["passed"]:

        print("\nSIMULATION PASSED")

        trajectory_path = prepare_execution(
            simulation_path,
            evaluation,
            output_dir
        )

        result = {

            "simulation": simulation_path.name,

            "evaluation_status": "PASS",

            "next_stage": "HARDWARE_REVIEW",

            "approved_trajectory": str(
                trajectory_path
            )
        }

        save_json(
            output_dir / "result.json",
            result
        )

        return result

    # =====================================
    # STEP 3: FAIL BRANCH
    # =====================================

    print("\nSIMULATION FAILED")

    print(
        "Failed checks:",
        evaluation["failed_checks"]
    )

    print(
        "Unknown checks:",
        evaluation["unknown_checks"]
    )

    # Export an MCAP file for usable telemetry.

    telemetry_usable = (
        evaluation["checks"].get(
            "telemetry_valid", {}
        ).get("status") == "PASS"

        and evaluation["checks"].get(
            "sample_timing", {}
        ).get("status") == "PASS"
    )

    if telemetry_usable:

        create_mcap(
            rollout,
            evaluation,
            output_dir / "failed_run.mcap"
        )

    # =====================================
    # STEP 4: CREATE ALLOY PLACEHOLDER
    # =====================================

    diagnosis_path = create_diagnosis_placeholder(
        evaluation,
        output_dir
    )

    # Offline mode performs local evaluation and
    # creates handoff files without API calls.

    if offline:

        result = {
            "simulation": simulation_path.name,
            "evaluation_status": "FAIL",
            "next_stage": "OFFLINE_EVALUATION",
            "diagnosis_placeholder": str(
                diagnosis_path
            )
        }

        save_json(
            output_dir / "result.json",
            result
        )

        return result

    # =====================================
    # STEP 5: LOAD SAVED ALLOY DIAGNOSIS
    # =====================================

    diagnosis = load_saved_diagnosis(
        output_dir,
        evaluation
    )

    # If a prerecorded Alloy investigation is
    # already available, no new upload is needed.

    if diagnosis is None:

        if telemetry_usable:

            receipt = upload_failure(
                rollout,
                evaluation,
                output_dir
            )

            placeholder = json.loads(
                diagnosis_path.read_text(
                    encoding="utf-8"
                )
            )

            placeholder["storage_path"] = receipt[
                "storage_path"
            ]

            save_json(
                diagnosis_path,
                placeholder
            )

        else:

            result = {
                "simulation": simulation_path.name,
                "evaluation_status": "FAIL",
                "next_stage": "ENGINEERING_REVIEW",
                "reason": "Telemetry is unusable."
            }

            save_json(
                output_dir / "result.json",
                result
            )

            return result

        print(
            "\nSave Alloy's investigation in:",
            diagnosis_path
        )

        result = {

            "simulation": simulation_path.name,

            "evaluation_status": "FAIL",

            "next_stage": "AWAITING_ALLOY_DIAGNOSIS",

            "diagnosis_file": str(
                diagnosis_path
            )
        }

        save_json(
            output_dir / "result.json",
            result
        )

        return result

    # =====================================
    # STEP 6: CHECK IF RETRY IS APPROPRIATE
    # =====================================

    unknown_required = set(
        evaluation["unknown_checks"]
    ).intersection(
        evaluation["blocking_checks"]
    )

    infrastructure_checks = {
        "sufficient_telemetry",
        "telemetry_valid",
        "sample_timing",
        "rollout_completed",
        "valid_joint_limit_metadata",
        "complete_contact_monitoring",
        "initial_cube_position_valid",
        "camera_frames",
        "vla_outputs"
    }

    infrastructure_failures = set(
        evaluation["failed_checks"]
    ).intersection(
        infrastructure_checks
    )

    if unknown_required or infrastructure_failures:

        result = {

            "simulation": simulation_path.name,

            "evaluation_status": "FAIL",

            "next_stage": "ENGINEERING_REVIEW",

            "missing_evidence": sorted(
                unknown_required
            ),

            "infrastructure_failures": sorted(
                infrastructure_failures
            )
        }

        save_json(
            output_dir / "result.json",
            result
        )

        return result

    # =====================================
    # STEP 7: SEND SAVED ALLOY DIAGNOSIS
    # TO OPENAI
    # =====================================

    correction = generate_correction(
        rollout,
        evaluation,
        diagnosis,
        output_dir
    )

    # =====================================
    # STEP 8: SAVE CORRECTION FOR VLA
    # =====================================

    if correction.get("retry") is True:

        vla_input = save_vla_input(
            rollout,
            evaluation,
            correction,
            output_dir
        )

        result = {

            "simulation": simulation_path.name,

            "evaluation_status": "FAIL",

            "next_stage": "VLA_RETRY_READY",

            "revised_instruction": correction[
                "revised_instruction"
            ],

            "vla_input_file": str(
                vla_input
            )
        }

    else:

        result = {

            "simulation": simulation_path.name,

            "evaluation_status": "FAIL",

            "next_stage": "ENGINEERING_REVIEW",

            "reason": correction[
                "explanation"
            ]
        }

    save_json(
        output_dir / "result.json",
        result
    )

    return result


def main():

    parser = argparse.ArgumentParser(
        description="PreFlight offline robotics pipeline"
    )

    parser.add_argument(
        "--input",
        default="inputs",
        help="Simulation JSON file or directory"
    )

    parser.add_argument(
        "--offline",
        action="store_true",
        help="Evaluate without API calls"
    )

    args = parser.parse_args()

    INPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    source = Path(args.input)

    if source.is_dir():

        simulation_files = sorted(
            source.glob("*.json")
        )

    elif source.is_file():

        simulation_files = [source]

    else:

        parser.error(
            "Input file or directory does not exist."
        )

    if not simulation_files:

        print(
            "No simulation logs available yet."
        )

        print(
            "Place teammate JSON files inside inputs/."
        )

        return

    results = []

    for simulation_path in simulation_files:

        try:

            result = process_simulation(
                simulation_path,
                offline=args.offline
            )

        except Exception as error:

            result = {
                "simulation": simulation_path.name,
                "evaluation_status": "ERROR",
                "error": str(error)
            }

            print(
                "\nERROR:",
                error
            )

        results.append(result)

    passed = sum(
        result["evaluation_status"] == "PASS"
        for result in results
    )

    failed = sum(
        result["evaluation_status"] == "FAIL"
        for result in results
    )

    errors = sum(
        result["evaluation_status"] == "ERROR"
        for result in results
    )

    total = len(results)

    summary = {

        "total_simulations": total,

        "passed": passed,

        "failed": failed,

        "errors": errors,

        "pass_rate_percent": (
            100 * passed / total
            if total else 0
        ),

        "results": results
    }

    save_json(
        OUTPUT_DIR / "summary.json",
        summary
    )

    print("\n" + "=" * 60)

    print("FINAL PIPELINE SUMMARY")

    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )


if __name__ == "__main__":
    main()