import json
import hashlib

from pathlib import Path

from so101.evaluator import evaluate


REQUIRED_FILES = (
    "config.json",
    "summary.json",
    "chunks.jsonl"
)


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

    return path


def reject_nonfinite(value):
    raise ValueError(
        f"Non-finite JSON value: {value}"
    )


def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        ),
        parse_constant=reject_nonfinite
    )


def read_jsonl(path):

    rows = []

    with Path(path).open(
        encoding="utf-8-sig"
    ) as file:

        for line_number, line in enumerate(file, 1):

            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(
                    line,
                    parse_constant=reject_nonfinite
                )

            except ValueError as error:

                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from error

            if not isinstance(row, dict):

                raise ValueError(
                    f"Expected object at {path}:{line_number}"
                )

            rows.append(row)

    return rows


def load_simulation(simulation_dir):

    simulation_dir = Path(simulation_dir)

    for filename in REQUIRED_FILES:

        path = simulation_dir / filename

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing required file: {path}"
            )

    config = read_json(
        simulation_dir / "config.json"
    )

    summary = read_json(
        simulation_dir / "summary.json"
    )

    chunks = read_jsonl(
        simulation_dir / "chunks.jsonl"
    )

    if not isinstance(config, dict):
        raise ValueError("Invalid config.json")

    if not isinstance(summary, dict):
        raise ValueError("Invalid summary.json")

    run_id = config.get("run_id")

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("Missing simulation run ID.")

    # Bind evaluation to the original input files.
    source_hashes = {}

    for filename in REQUIRED_FILES:

        source_hashes[filename] = hashlib.sha256(
            (simulation_dir / filename).read_bytes()
        ).hexdigest()

    digest = hashlib.sha256(
        json.dumps(
            source_hashes,
            sort_keys=True
        ).encode()
    ).hexdigest()

    return {
        "config": config,
        "summary": summary,
        "chunks": chunks,
        "source_sha256": digest,
        "source_file_hashes": source_hashes
    }


def evaluate_simulation(
    simulation_dir,
    output_dir
):

    simulation_dir = Path(simulation_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    simulation = load_simulation(
        simulation_dir
    )

    config = simulation["config"]
    summary = simulation["summary"]
    chunks = simulation["chunks"]

    # ==========================================
    # EVALUATE
    # ==========================================

    report = evaluate(
        config=config,
        summary=summary,
        chunks=chunks
    )

    report["source_sha256"] = simulation[
        "source_sha256"
    ]

    report["source_file_hashes"] = simulation[
        "source_file_hashes"
    ]

    # ==========================================
    # SAVE COMBINED SIMULATION INPUT
    # ==========================================

    save_json(
        output_dir / "simulation.json",
        simulation
    )

    # ==========================================
    # SAVE EVALUATION OUTPUT
    # ==========================================

    save_json(
        output_dir / "evaluation.json",
        report
    )

    # ==========================================
    # SAVE ALLOY INPUT
    # ==========================================

    alloy_input_path = (
        output_dir / "alloy_input.json"
    )

    if report["requires_alloy_analysis"]:

        alloy_input = {
            "schema_version": "1.0",

            "run_id": report["run_id"],
            "variant": report["variant"],
            "seed": report["seed"],
            "cell": report["cell"],

            "source_sha256": simulation[
                "source_sha256"
            ],

            "config": config,

            "simulation_summary": summary,

            "evaluation_status": report["status"],

            "safety_passed": report["safety_passed"],

            "task_passed": report["task_passed"],

            "failed_checks": report["failed_checks"],

            "unknown_checks": report["unknown_checks"],

            "blocking_checks": report["blocking_checks"],

            "metrics": report["metrics"],

            "failure_events": report["failure_events"],

            "recovery_events": report["recovery_events"],

            "chunk_evaluations": report[
                "chunk_evaluations"
            ],

            "original_chunk_telemetry": chunks,

            "limitations": report["limitations"],

            "investigation_questions": [
                "What caused the unsafe predictions?",
                "Why did executed movements violate "
                "the required clearance?",

                "What explains the difference between "
                "predicted and measured clearance?",

                "What caused any reported contact?",

                "Why was the task not completed?",

                "Which rejected chunks were successfully "
                "recovered?",

                "What changes to the robot's approach "
                "or motion could address the failures?",

                "Which conclusions cannot be established "
                "from the available telemetry?"
            ]
        }

        save_json(
            alloy_input_path,
            alloy_input
        )

    else:

        alloy_input_path.unlink(
            missing_ok=True
        )

    # ==========================================
    # CONSOLE OUTPUT
    # ==========================================

    print("\n" + "=" * 60)

    print("RUN:", report["run_id"])
    print("VARIANT:", report["variant"])
    print("SEED:", report["seed"])

    print("-" * 60)

    for name, check in report["checks"].items():

        print(
            f"{check['status']:8} | {name}"
        )

    print("-" * 60)

    print(
        "Simulator outcome:",
        report["reported_simulator_outcome"]
    )

    print(
        "Safety:",
        "PASS" if report["safety_passed"] else "FAIL"
    )

    print(
        "Task:",
        "PASS" if report["task_passed"] else "FAIL"
    )

    print(
        "Overall evaluation:",
        report["status"]
    )

    print(
        "Unsafe predictions:",
        report["metrics"]["unsafe_predictions"]
    )

    print(
        "Unsafe actions blocked:",
        report["metrics"]["unsafe_blocked"]
    )

    print(
        "Unsafe actions executed:",
        report["metrics"]["unsafe_executed"]
    )

    print(
        "Recovered chunks:",
        report["metrics"]["recovered_chunks"]
    )

    print(
        "Contact windows:",
        report["metrics"]["contact_windows"]
    )

    print(
        "Evaluation saved:",
        output_dir / "evaluation.json"
    )

    if report["requires_alloy_analysis"]:

        print(
            "Alloy input saved:",
            alloy_input_path
        )

    print("=" * 60)

    return report