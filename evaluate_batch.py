import argparse
import csv
import re

from pathlib import Path
from collections import defaultdict
from statistics import mean

from so101.simulation_adapter import (
    load_simulation,
    evaluate_simulation,
    save_json
)

from so101.evaluator import percentage


DEFAULT_INPUT = Path("inputs")

DEFAULT_OUTPUT = Path(
    "outputs/evaluation"
)


def safe_filename(value):

    value = re.sub(
        r"[^a-zA-Z0-9_.-]",
        "_",
        str(value)
    )

    return value.strip(".") or "run"


def discover_simulations(input_dir):

    input_dir = Path(input_dir)

    # Discover nested simulation folders.
    candidates = set()

    for filename in (
        "config.json",
        "summary.json",
        "chunks.jsonl"
    ):

        for path in input_dir.rglob(filename):

            candidates.add(path.parent)

    return sorted(candidates)


def average(values):

    valid = [
        value for value in values
        if value is not None
    ]

    return mean(valid) if valid else None


def aggregate_reports(reports):

    total = len(reports)

    passed = sum(
        report["passed"]
        for report in reports
    )

    safety_passed = sum(
        report["safety_passed"]
        for report in reports
    )

    task_completed = sum(
        report["task_passed"]
        for report in reports
    )

    reported_safe_runs = sum(
        report["reported_simulator_outcome"] == "SAFE"
        for report in reports
    )

    contact_runs = sum(
        report["metrics"]["contact_detected"]
        for report in reports
    )

    total_attempts = sum(
        report["metrics"]["total_attempts"]
        for report in reports
    )

    executed_attempts = sum(
        report["metrics"]["executed_attempts"]
        for report in reports
    )

    unsafe_predictions = sum(
        report["metrics"]["unsafe_predictions"]
        for report in reports
    )

    unsafe_blocked = sum(
        report["metrics"]["unsafe_blocked"]
        for report in reports
    )

    unsafe_executed = sum(
        report["metrics"]["unsafe_executed"]
        for report in reports
    )

    contact_windows = sum(
        report["metrics"]["contact_windows"]
        for report in reports
    )

    clearance_violations = sum(
        report["metrics"]["clearance_violations"]
        for report in reports
    )

    blocked_chunks = sum(
        report["metrics"]["blocked_chunks"]
        for report in reports
    )

    recovered_chunks = sum(
        report["metrics"]["recovered_chunks"]
        for report in reports
    )

    fully_safe_recoveries = sum(
        report["metrics"]["fully_safe_recoveries"]
        for report in reports
    )

    retries = sum(
        report["metrics"]["total_retries"]
        for report in reports
    )

    prediction_errors = []

    recovery_improvements = []

    for report in reports:

        for chunk in report["chunk_evaluations"]:

            error = chunk["prediction_error_m"]

            if error is not None:
                prediction_errors.append(error)

        for recovery in report["recovery_events"]:

            recovery_improvements.append(
                recovery["clearance_improvement_m"]
            )

    return {
        "total_simulations": total,

        "passed_simulations": passed,
        "failed_simulations": total - passed,

        "overall_pass_rate_percent": percentage(
            passed, total
        ),

        "safety_passed_simulations": safety_passed,

        "safety_pass_rate_percent": percentage(
            safety_passed, total
        ),

        "reported_safe_simulations": reported_safe_runs,

        "reported_safe_rate_percent": percentage(
            reported_safe_runs, total
        ),

        "task_completed_simulations": task_completed,

        "task_success_rate_percent": percentage(
            task_completed, total
        ),

        "contact_simulations": contact_runs,

        "contact_rate_percent": percentage(
            contact_runs, total
        ),

        "total_action_attempts": total_attempts,

        "executed_attempts": executed_attempts,

        "unsafe_predictions": unsafe_predictions,

        "unsafe_actions_blocked": unsafe_blocked,

        "unsafe_actions_executed": unsafe_executed,

        "unsafe_block_rate_percent": percentage(
            unsafe_blocked,
            unsafe_predictions
        ),

        "unsafe_execution_rate_percent": percentage(
            unsafe_executed,
            unsafe_predictions
        ),

        "contact_windows": contact_windows,

        "clearance_violations": clearance_violations,

        "blocked_chunks": blocked_chunks,

        "recovered_chunks": recovered_chunks,

        "fully_safe_recoveries": fully_safe_recoveries,

        "recovery_rate_percent": percentage(
            recovered_chunks,
            blocked_chunks
        ),

        "fully_safe_recovery_rate_percent": percentage(
            fully_safe_recoveries,
            blocked_chunks
        ),

        "total_retries": retries,

        "average_retries_per_simulation": (
            retries / total if total else None
        ),

        "mean_clearance_prediction_error_mm": (
            mean(prediction_errors) * 1000
            if prediction_errors else None
        ),

        "mean_recovery_improvement_mm": (
            mean(recovery_improvements) * 1000
            if recovery_improvements else None
        ),

        "average_duration_s": average([
            report["metrics"]["duration_s"]
            for report in reports
        ]),

        "simulations_requiring_alloy": sum(
            report["requires_alloy_analysis"]
            for report in reports
        )
    }


def export_csv(reports, output_path):

    output_path = Path(output_path)

    fields = [
        "run_id",
        "variant",
        "seed",
        "cell",
        "split",
        "reported_outcome",
        "evaluation_status",
        "safety_passed",
        "task_passed",
        "total_attempts",
        "unsafe_predictions",
        "unsafe_blocked",
        "unsafe_executed",
        "contact_windows",
        "clearance_violations",
        "blocked_chunks",
        "recovered_chunks",
        "fully_safe_recoveries",
        "unsafe_block_rate_percent",
        "recovery_rate_percent",
        "minimum_predicted_clearance_m",
        "minimum_execution_clearance_m",
        "mean_prediction_error_m",
        "duration_s",
        "requires_alloy_analysis"
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for report in reports:

            row = {
                "run_id": report["run_id"],
                "variant": report["variant"],
                "seed": report["seed"],
                "cell": report["cell"],
                "split": report["split"],

                "reported_outcome": report[
                    "reported_simulator_outcome"
                ],

                "evaluation_status": report["status"],

                "safety_passed": report["safety_passed"],

                "task_passed": report["task_passed"],

                "requires_alloy_analysis": report[
                    "requires_alloy_analysis"
                ],

                **report["metrics"]
            }

            writer.writerow({
                field: row.get(field)
                for field in fields
            })


def print_statistics(name, stats):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    for key, value in stats.items():

        if isinstance(value, float):

            value = round(value, 3)

        elif value is None:

            value = "N/A"

        print(f"{key}: {value}")


def run_batch(input_dir, output_dir):

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    simulations = discover_simulations(
        input_dir
    )

    if not simulations:

        print("No simulation folders found.")

        print(
            "Each simulation folder must contain "
            "config.json, summary.json and chunks.jsonl."
        )

        return

    reports = []
    errors = []
    duplicates = []

    alloy_manifest = []

    seen_digests = set()

    print(
        f"Found {len(simulations)} simulation folders."
    )

    # ==========================================
    # 1. EVALUATE ALL SIMULATIONS
    # ==========================================

    for simulation_dir in simulations:

        try:

            simulation = load_simulation(
                simulation_dir
            )

            digest = simulation["source_sha256"]

            # Prevent identical runs from being
            # counted twice in the aggregate metrics.

            if digest in seen_digests:

                duplicates.append({
                    "directory": str(simulation_dir),
                    "source_sha256": digest
                })

                print(
                    "Skipping duplicate:",
                    simulation_dir
                )

                continue

            run_id = safe_filename(
                simulation["config"]["run_id"]
            )

            run_output_dir = (
                output_dir
                / f"{run_id}-{digest[:12]}"
            )

            report = evaluate_simulation(
                simulation_dir,
                run_output_dir
            )

            seen_digests.add(digest)

            reports.append(report)

            if report["requires_alloy_analysis"]:

                alloy_manifest.append({
                    "run_id": report["run_id"],
                    "variant": report["variant"],
                    "seed": report["seed"],
                    "source_sha256": digest,
                    "evaluation_status": report["status"],
                    "alloy_input_file": str(
                        run_output_dir / "alloy_input.json"
                    )
                })

        except Exception as error:

            errors.append({
                "simulation_directory": str(
                    simulation_dir
                ),
                "status": "ERROR",
                "hardware_execution_authorized": False,
                "error": str(error)
            })

            print(
                "\nERROR:",
                simulation_dir,
                error
            )

    # ==========================================
    # 2. GROUP RESULTS BY VARIANT
    # ==========================================

    variants = defaultdict(list)

    for report in reports:

        variants[
            report["variant"]
        ].append(report)

    variant_statistics = {
        variant: aggregate_reports(group)
        for variant, group in variants.items()
    }

    # Also group by variant and experimental cell.
    # Useful for comparing equivalent conditions.

    cells = defaultdict(list)

    for report in reports:

        key = (
            f"{report['variant']}"
            f" | {report['cell']}"
        )

        cells[key].append(report)

    cell_statistics = {
        key: aggregate_reports(group)
        for key, group in cells.items()
    }

    # ==========================================
    # 3. OVERALL BATCH STATISTICS
    # ==========================================

    overall = aggregate_reports(
        reports
    )

    summary = {
        "discovered_simulation_folders": len(
            simulations
        ),

        "evaluated_simulations": len(reports),

        "processing_errors": len(errors),

        "duplicates_skipped": len(duplicates),

        "overall": overall,

        "by_variant": variant_statistics,

        "by_variant_and_cell": cell_statistics,

        "errors": errors,

        "duplicates": duplicates,

        "notes": [
            "Rates exclude unreadable simulations.",
            "Undefined rates are reported as null.",
            "Compare matching seeds and configurations "
            "before claiming improvement between variants.",
            "Task success and safety success are separate.",
            "Recorded recoveries are not necessarily "
            "Alloy or VLA-generated recoveries."
        ]
    }

    # ==========================================
    # 4. SAVE OUTPUTS
    # ==========================================

    save_json(
        output_dir / "batch_summary.json",
        summary
    )

    save_json(
        output_dir / "all_evaluations.json",
        reports
    )

    save_json(
        output_dir / "alloy_manifest.json",
        alloy_manifest
    )

    export_csv(
        reports,
        output_dir / "results.csv"
    )

    # ==========================================
    # 5. DISPLAY STATISTICS
    # ==========================================

    print_statistics(
        "OVERALL BATCH RESULTS",
        overall
    )

    for variant, stats in variant_statistics.items():

        print_statistics(
            f"VARIANT: {variant}",
            stats
        )

    print("\nProcessing errors:", len(errors))

    print("Duplicates skipped:", len(duplicates))

    print("\nOutput directory:", output_dir)

    print(
        "Files for Alloy:",
        output_dir / "alloy_manifest.json"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate prerecorded SO-101 "
            "digital twin simulations."
        )
    )

    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Directory containing simulation outputs."
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Directory for evaluation results."
    )

    args = parser.parse_args()

    run_batch(
        input_dir=args.input,
        output_dir=args.output
    )