import argparse
import json

from pathlib import Path

from so101.recovery import (
    generate_recovery,
    save_vla_input,
    save_json
)


def run_batch(input_dir, limit, instruction):

    input_dir = Path(input_dir)

    if not input_dir.is_dir():

        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    receipts = sorted(
        input_dir.rglob("alloy_upload.json")
    )

    if not receipts:

        print("No Alloy uploads found.")

        return

    if limit is not None:
        receipts = receipts[:limit]

    results = []

    errors = []

    print("Recordings to process:", len(receipts))

    for index, receipt_path in enumerate(receipts, 1):

        run_dir = receipt_path.parent

        print("\n" + "=" * 60)

        print(
            f"PROCESSING {index}/{len(receipts)}"
        )

        print("Run folder:", run_dir.name)

        print("=" * 60)

        try:

            correction = generate_recovery(
                run_dir,
                original_instruction=instruction
            )

            vla_path = save_vla_input(
                run_dir,
                correction
            )

            vla_data = json.loads(
                vla_path.read_text(
                    encoding="utf-8"
                )
            )

            results.append({

                "run_id": correction["run_id"],

                "status": "DIAGNOSED",

                "failure_summary": correction[
                    "failure_summary"
                ],

                "revised_instruction": correction[
                    "revised_instruction"
                ],

                "retry_recommended": correction[
                    "retry_recommended"
                ],

                "engineering_review_required": correction[
                    "engineering_review_required"
                ],

                "vla_status": vla_data["status"],

                "correction_file": str(
                    run_dir / "openai_correction.json"
                ),

                "vla_input_file": str(vla_path)
            })

        except Exception as error:

            print("ERROR:", error)

            errors.append({

                "run_directory": str(run_dir),

                "status": "ERROR",

                "error": str(error)
            })

    summary = {

        "recordings_processed": len(receipts),

        "diagnoses_generated": len(results),

        "errors_count": len(errors),

        "vla_retries_ready": sum(
            row["vla_status"]
            == "READY_FOR_NEXT_SIMULATION"
            for row in results
        ),

        "data_source": "alloy_storage",

        "diagnosis_provider": "openai",

        "results": results,

        "errors": errors
    }

    save_json(
        input_dir / "openai_batch_summary.json",
        summary
    )

    print("\n" + "=" * 60)
    print("FINAL RECOVERY SUMMARY")
    print("=" * 60)

    print(
        json.dumps(
            summary,
            indent=2
        )
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="outputs/alloy"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    parser.add_argument(
        "--instruction",
        default=None,
        help="Original task shared by the selected runs"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    run_batch(
        input_dir=args.input,
        limit=args.limit,
        instruction=args.instruction
    )