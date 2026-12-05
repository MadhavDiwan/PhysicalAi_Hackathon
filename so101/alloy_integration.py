
import json
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from mcap.writer import Writer

load_dotenv()


def create_mcap(rollout, evaluation, output_path):

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("wb") as file:

        writer = Writer(file)
        writer.start()

        schema_id = writer.register_schema(
            name="RobotTelemetry",
            encoding="jsonschema",
            data=json.dumps({
                "type": "object",
                "additionalProperties": True
            }).encode()
        )

        telemetry_channel = writer.register_channel(
            topic="/so101/telemetry",
            message_encoding="json",
            schema_id=schema_id
        )

        evaluation_channel = writer.register_channel(
            topic="/so101/evaluation",
            message_encoding="json",
            schema_id=schema_id
        )

        last_timestamp = 0

        for row in rollout["telemetry"]:

            timestamp = int(row["sim_time"] * 1e9)
            last_timestamp = max(last_timestamp, timestamp)

            writer.add_message(
                channel_id=telemetry_channel,
                log_time=timestamp,
                publish_time=timestamp,
                data=json.dumps(
                    row, allow_nan=False
                ).encode()
            )

        writer.add_message(
            channel_id=evaluation_channel,
            log_time=last_timestamp + 1,
            publish_time=last_timestamp + 1,
            data=json.dumps(
                evaluation, allow_nan=False
            ).encode()
        )

        writer.finish()

    return output_path


def upload_failure(rollout, evaluation, output_directory):

    from alloy import storage

    output_directory = Path(output_directory)

    mcap_path = create_mcap(
        rollout,
        evaluation,
        output_directory / "failed_run.mcap"
    )

    remote_path = f"preflight/{uuid4().hex}"

    print("\nUploading failed simulation to Alloy...")

    with storage.connect() as store:
        result = store.upload_file(
            str(mcap_path),
            path=remote_path
        )

    receipt = {
        "local_file": str(mcap_path),
        "storage_path": remote_path,
        "upload_result": str(result),
        "rollout_sha256": evaluation["rollout_sha256"]
    }

    receipt_path = output_directory / "alloy_upload.json"

    receipt_path.write_text(
        json.dumps(receipt, indent=2),
        encoding="utf-8"
    )

    print("Alloy upload completed.")
    print("Storage path:", remote_path)

    return receipt


def load_diagnosis(diagnosis_path):

    path = Path(diagnosis_path)

    if not path.exists():
        raise FileNotFoundError(
            "Alloy diagnosis file not found."
        )

    diagnosis = path.read_text(
        encoding="utf-8"
    ).strip()

    if not diagnosis:
        raise ValueError("Alloy diagnosis is empty.")

    return diagnosis
