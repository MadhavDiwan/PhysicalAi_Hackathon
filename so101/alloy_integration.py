import json
import hashlib
import math
import re
import time

from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def save_json(path, data):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )

    return path


def load_alloy_input(path):

    path = Path(path)

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    required = {
        "run_id",
        "variant",
        "seed",
        "source_sha256",
        "config",
        "simulation_summary",
        "evaluation_status",
        "metrics",
        "failure_events",
        "recovery_events",
        "original_chunk_telemetry"
    }

    missing = required - data.keys()

    if missing:

        raise ValueError(
            f"Missing evaluation fields: {sorted(missing)}"
        )

    if not data["original_chunk_telemetry"]:

        raise ValueError(
            "No simulation telemetry available."
        )

    return data


def safe_name(value):

    return re.sub(
        r"[^a-zA-Z0-9_.-]",
        "_",
        str(value)
    ).strip(".") or "run"


def input_digest(data):

    raw = json.dumps(
        data,
        sort_keys=True,
        allow_nan=False
    ).encode()

    return hashlib.sha256(raw).hexdigest()


# ==============================================
# STEP 1: CONVERT EVALUATION OUTPUT TO MCAP
# ==============================================

def create_mcap(data, output_path):

    from mcap.writer import Writer

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_path.open("wb") as file:

        writer = Writer(file)
        writer.start()

        schema_id = writer.register_schema(
            name="SO101TwinCheck",
            encoding="jsonschema",
            data=json.dumps({
                "type": "object",
                "additionalProperties": True
            }).encode()
        )

        channels = {}

        topics = [
            "configuration",
            "prediction",
            "execution",
            "action_chunk",
            "failure",
            "recovery",
            "evaluation",
            "summary"
        ]

        for topic in topics:

            channels[topic] = writer.register_channel(
                topic=f"/so101/{topic}",
                message_encoding="json",
                schema_id=schema_id
            )

        base_time = time.time_ns()
        last_time = base_time

        def write_message(topic, payload, sim_time=None):

            nonlocal last_time

            if (
                type(sim_time) in (float, int)
                and math.isfinite(sim_time)
                and sim_time >= 0
            ):

                timestamp = base_time + int(
                    sim_time * 1e9
                )

            else:
                timestamp = last_time + 1

            timestamp = max(
                timestamp,
                last_time + 1
            )

            writer.add_message(
                channel_id=channels[topic],
                log_time=timestamp,
                publish_time=timestamp,
                data=json.dumps(
                    payload,
                    allow_nan=False
                ).encode()
            )

            last_time = timestamp

        # --------------------------------------
        # Experiment configuration
        # --------------------------------------

        write_message(
            "configuration",
            {
                "run_id": data["run_id"],
                "variant": data["variant"],
                "seed": data["seed"],
                "source_sha256": data["source_sha256"],
                "config": data["config"]
            }
        )

        # --------------------------------------
        # Original simulation action chunks
        # --------------------------------------

        for row in data["original_chunk_telemetry"]:

            sim_time = row["t_start"]

            write_message(
                "action_chunk",
                row,
                sim_time
            )

            # Digital twin prediction

            prediction = {
                "chunk_id": row["chunk_id"],
                "attempt": row["attempt"],
                "sim_time_s": sim_time,

                "predicted_clearance_m": row[
                    "twin_min_clearance_m"
                ],

                "required_margin_m": row["margin_m"],

                "predicted_safe": row["twin_pass"],

                "blocked": row["blocked"],
                "executed": row["executed"]
            }

            write_message(
                "prediction",
                prediction,
                sim_time
            )

            # Ground-truth execution measurements.
            # Blocked actions have no execution ground truth.

            if row["executed"]:

                measured = row.get(
                    "real_min_clearance_m"
                )

                predicted = row.get(
                    "twin_min_clearance_m"
                )

                execution = {
                    "chunk_id": row["chunk_id"],
                    "attempt": row["attempt"],
                    "sim_time_s": sim_time,

                    "execution_clearance_m": measured,

                    "required_margin_m": row["margin_m"],

                    "contact_detected": row.get(
                        "real_contact_in_window"
                    )
                }

                if (
                    type(measured) in (int, float)
                    and type(predicted) in (int, float)
                    and math.isfinite(measured)
                    and math.isfinite(predicted)
                ):

                    execution["prediction_error_m"] = abs(
                        predicted - measured
                    )

                    execution["signed_error_m"] = (
                        predicted - measured
                    )

                    execution["clearance_violation"] = (
                        measured < row["margin_m"]
                    )

                write_message(
                    "execution",
                    execution,
                    sim_time
                )

        # --------------------------------------
        # Failed evaluation events
        # --------------------------------------

        for failure in data["failure_events"]:

            write_message(
                "failure",
                failure,
                failure.get("sim_time_s")
            )

        # --------------------------------------
        # Recovery attempts
        # --------------------------------------

        for recovery in data["recovery_events"]:

            write_message(
                "recovery",
                recovery
            )

        # --------------------------------------
        # Complete evaluation report
        # --------------------------------------

        write_message(
            "evaluation",
            {
                "evaluation_status": data[
                    "evaluation_status"
                ],

                "safety_passed": data.get(
                    "safety_passed"
                ),

                "task_passed": data.get(
                    "task_passed"
                ),

                "failed_checks": data.get(
                    "failed_checks", []
                ),

                "unknown_checks": data.get(
                    "unknown_checks", []
                ),

                "blocking_checks": data.get(
                    "blocking_checks", []
                ),

                "metrics": data["metrics"],

                "limitations": data.get(
                    "limitations", []
                )
            }
        )

        write_message(
            "summary",
            data["simulation_summary"]
        )

        writer.finish()

    print("MCAP created:", output_path)

    return output_path


# ==============================================
# STEP 2: UPLOAD MCAP TO ALLOY
# ==============================================

def upload_to_alloy(data, mcap_path, output_dir):

    from alloy import storage

    output_dir = Path(output_dir)

    receipt_path = (
        output_dir / "alloy_upload.json"
    )

    digest = input_digest(data)

    # Do not upload the same evaluation twice.

    if receipt_path.exists():

        previous = json.loads(
            receipt_path.read_text(
                encoding="utf-8"
            )
        )

        if previous.get("input_sha256") == digest:

            print(
                "Already uploaded:",
                data["run_id"]
            )

            return previous

    remote_path = (
        f"preflight/"
        f"{safe_name(data['run_id'])}/"
        f"{digest}"
    )

    print("\nUploading to Alloy:", data["run_id"])

    with storage.connect() as store:

        result = store.upload_file(
            str(mcap_path),
            path=remote_path
        )

    receipt = {
        "run_id": data["run_id"],
        "variant": data["variant"],
        "seed": data["seed"],

        "source_sha256": data["source_sha256"],
        "input_sha256": digest,

        "local_mcap": str(mcap_path),

        "storage_path": remote_path,

        "storage_prefix": getattr(
            result,
            "prefix",
            None
        ),

        "upload_result": str(result),

        "status": "UPLOADED_TO_STORAGE"
    }

    save_json(
        receipt_path,
        receipt
    )

    print("Upload successful.")

    return receipt


# ==============================================
# STEP 3: PREPARE ALLOY INVESTIGATION REQUEST
# ==============================================

def create_investigation_request(data, output_dir):

    output_dir = Path(output_dir)

    prompt = f"""
Investigate the SO-101 robotic arm simulation
recording for run {data['run_id']}.

Experiment variant: {data['variant']}
Seed: {data['seed']}
Overall evaluation: {data['evaluation_status']}

This experiment evaluates a predictive digital
twin safety layer for robotic manipulation.

The recording includes these topics:

/so101/configuration
/so101/prediction
/so101/execution
/so101/action_chunk
/so101/failure
/so101/recovery
/so101/evaluation
/so101/summary

Please investigate:

1. Which action chunks failed and why?

2. Compare predicted clearance against the
   execution-side simulation measurements.

3. Identify false-safe predictions where the
   digital twin predicted safe movement but
   execution violated the required safety margin.

4. Investigate any detected contact or collision.

5. Determine whether unsafe candidate actions
   were blocked or executed.

6. Investigate successful and unsuccessful
   recovery attempts.

7. Explain why the manipulation task did not
   complete, if supported by the evidence.

8. Identify whether command latency, obstacle
   position, movement speed or another recorded
   factor plausibly contributed to the failure.

9. Recommend changes to the robot's approach
   or motion for the next simulation attempt.

IMPORTANT:

- Cite chunk IDs, attempts and recorded times.
- Distinguish measured evidence from hypotheses.
- Do not invent missing telemetry.
- Do not claim blocked movements would certainly
  have collided.
- Execution-side measurements are simulated,
  not physical hardware measurements.
- The simulator's alloy_note field is not
  necessarily a genuine Alloy investigation.
- Do not change or weaken the safety margin.
- Do not treat safety success as task completion.
- If root cause cannot be established, say so.

Return a structured investigation containing:

- Failure summary
- Likely root causes
- Supporting evidence
- Prediction versus execution comparison
- Recovery effectiveness
- Recommended corrective actions
- Limitations
"""

    prompt_path = (
        output_dir / "investigation_prompt.txt"
    )

    prompt_path.write_text(
        prompt.strip(),
        encoding="utf-8"
    )

    return prompt_path


# ==============================================
# STEP 4: PREPARE DIAGNOSIS JSON
# ==============================================

def create_diagnosis_placeholder(data, output_dir):

    output_dir = Path(output_dir)

    path = output_dir / "alloy_diagnosis.json"

    if path.exists():

        existing = json.loads(
            path.read_text(encoding="utf-8")
        )

        if existing.get("input_sha256") == input_digest(data):
            return path

        raise ValueError(
            "Existing diagnosis belongs to different input."
        )

    placeholder = {
        "source": "alloy",

        "run_id": data["run_id"],
        "variant": data["variant"],
        "seed": data["seed"],

        "source_sha256": data["source_sha256"],
        "input_sha256": input_digest(data),

        "status": "AWAITING_ALLOY_DIAGNOSIS",

        "diagnosis": None,

        "evidence": [],

        "recommended_actions": []
    }

    save_json(path, placeholder)

    return path


# ==============================================
# STEP 5: SAVE ACTUAL ALLOY INVESTIGATION
# ==============================================

def save_diagnosis(run_dir, report_file):

    run_dir = Path(run_dir)
    report_file = Path(report_file)

    placeholder_path = (
        run_dir / "alloy_diagnosis.json"
    )

    if not placeholder_path.exists():

        raise FileNotFoundError(
            "Run directory has no diagnosis placeholder."
        )

    data = json.loads(
        placeholder_path.read_text(
            encoding="utf-8"
        )
    )

    raw_report = report_file.read_text(
        encoding="utf-8-sig"
    ).strip()

    if not raw_report:

        raise ValueError(
            "Alloy report is empty."
        )

    # Accept either a saved JSON report or text.

    if report_file.suffix.lower() == ".json":

        report = json.loads(raw_report)

        if not isinstance(report, dict):
            raise ValueError(
                "Expected a JSON report object."
            )

        if (
            report.get("run_id") is not None
            and report["run_id"] != data["run_id"]
        ):
            raise ValueError(
                "Report belongs to a different simulation."
            )

        if (
            report.get("source_sha256") is not None
            and report["source_sha256"]
            != data["source_sha256"]
        ):
            raise ValueError(
                "Report source hash does not match."
            )

        data["diagnosis"] = json.dumps(
            report,
            indent=2
        )

        data["evidence"] = report.get(
            "evidence", []
        )

        data["recommended_actions"] = report.get(
            "recommended_actions", []
        )

    else:

        data["diagnosis"] = raw_report

    data["status"] = "DIAGNOSIS_READY"

    data["report_sha256"] = hashlib.sha256(
        raw_report.encode()
    ).hexdigest()

    data["capture_method"] = "operator_saved_alloy_report"

    save_json(
        placeholder_path,
        data
    )

    print("Alloy diagnosis saved:", placeholder_path)

    return placeholder_path


# ==============================================
# COMPLETE ALLOY PREPARATION FOR ONE RUN
# ==============================================

def process_alloy_input(
    input_path,
    output_root,
    upload=False
):

    data = load_alloy_input(input_path)

    digest = input_digest(data)

    folder_name = (
        safe_name(data["run_id"])
        + "-"
        + digest[:12]
    )

    output_dir = (
        Path(output_root) / folder_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n" + "=" * 60)
    print("ALLOY RUN:", data["run_id"])
    print("VARIANT:", data["variant"])
    print("EVALUATION:", data["evaluation_status"])
    print("=" * 60)

    save_json(
        output_dir / "alloy_input.json",
        data
    )

    mcap_path = create_mcap(
        data,
        output_dir / "simulation.mcap"
    )

    prompt_path = create_investigation_request(
        data,
        output_dir
    )

    diagnosis_path = create_diagnosis_placeholder(
        data,
        output_dir
    )

    receipt = None

    if upload:

        receipt = upload_to_alloy(
            data,
            mcap_path,
            output_dir
        )

    diagnosis = json.loads(
        diagnosis_path.read_text(
            encoding="utf-8"
        )
    )

    return {
        "run_id": data["run_id"],
        "variant": data["variant"],
        "seed": data["seed"],

        "source_sha256": data["source_sha256"],
        "input_sha256": digest,

        "evaluation_status": data["evaluation_status"],

        "mcap_file": str(mcap_path),

        "investigation_prompt": str(prompt_path),

        "diagnosis_file": str(diagnosis_path),

        "output_directory": str(output_dir),

        "uploaded": receipt is not None,

        "storage_path": (
            receipt["storage_path"]
            if receipt is not None else None
        ),

        "diagnosis_ready": (
            diagnosis.get("status")
            == "DIAGNOSIS_READY"
        )
    }