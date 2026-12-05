import argparse
import json

from pathlib import Path

from so101.alloy_integration import (
    load_alloy_input,
    input_digest,
    process_alloy_input,
    save_diagnosis,
    save_json
)


DEFAULT_INPUT = Path("outputs/evaluation")

DEFAULT_OUTPUT = Path("outputs/alloy")


def discover_alloy_inputs(input_dir):

    input_dir = Path(input_dir)

    if input_dir.is_file():

        return [input_dir]

    if not input_dir.is_dir():

        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    return sorted(
        input_dir.rglob("alloy_input.json")
    )


def run_batch(
    input_dir,
    output_dir,
    upload=False,
    limit=None
):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    input_files = discover_alloy_inputs(
        input_dir
    )

    if not input_files:

        print("No Alloy input files found.")

        print(
            "Run evaluate_batch.py first."
        )

        return

    print("\nFound Alloy inputs:", len(input_files))

    print(
        "Mode:",
        "UPLOAD TO ALLOY" if upload else "PREPARE ONLY"
    )

    results = []
    errors = []
    seen = set()
    duplicate_count = 0

    for input_path in input_files:

        if limit is not None and len(results) >= limit:
            break

        try:

            data = load_alloy_input(
                input_path
            )

            digest = input_digest(data)

            if digest in seen:

                duplicate_count += 1

                print(
                    "Skipping duplicate:",
                    input_path
                )

                continue

            result = process_alloy_input(
                input_path=input_path,
                output_root=output_dir,
                upload=upload
            )

            seen.add(digest)
            results.append(result)

        except Exception as error:

            errors.append({
                "input_file": str(input_path),
                "error": str(error)
            })

            print("\nERROR:", input_path)
            print(error)

    # ==========================================
    # BATCH SUMMARY
    # ==========================================

    summary = {
        "discovered_inputs": len(input_files),

        "processed": len(results),

        "duplicates_skipped": duplicate_count,

        "uploaded": sum(
            row["uploaded"]
            for row in results
        ),

        "diagnoses_ready": sum(
            row["diagnosis_ready"]
            for row in results
        ),

        "diagnoses_pending": sum(
            not row["diagnosis_ready"]
            for row in results
        ),

        "errors": errors,

        "results": results
    }

    save_json(
        output_dir / "alloy_batch_summary.json",
        summary
    )

    # ==========================================
    # FILES READY FOR OPENAI
    # ==========================================

    openai_manifest = []

    for path in sorted(
        output_dir.rglob("alloy_diagnosis.json")
    ):

        try:

            data = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            if (
                data.get("status") == "DIAGNOSIS_READY"
                and isinstance(
                    data.get("diagnosis"),
                    str
                )
                and data["diagnosis"].strip()
            ):

                openai_manifest.append({
                    "run_id": data["run_id"],
                    "variant": data["variant"],
                    "seed": data["seed"],

                    "source_sha256": data[
                        "source_sha256"
                    ],

                    "diagnosis_file": str(path),

                    "evaluation_input_file": str(
                        path.parent
                        / "alloy_input.json"
                    )
                })

        except Exception as error:

            print(
                "Could not read diagnosis:",
                path,
                error
            )

    save_json(
        output_dir / "openai_manifest.json",
        openai_manifest
    )

    print("\n" + "=" * 60)
    print("ALLOY BATCH SUMMARY")
    print("=" * 60)

    print("Inputs discovered:", len(input_files))
    print("Processed:", len(results))
    print("Uploaded:", summary["uploaded"])
    print("Errors:", len(errors))
    print("OpenAI-ready diagnoses:", len(openai_manifest))

    print("\nOutput directory:", output_dir)

    print(
        "Summary:",
        output_dir / "alloy_batch_summary.json"
    )

    print(
        "OpenAI manifest:",
        output_dir / "openai_manifest.json"
    )


def main():

    parser = argparse.ArgumentParser(
        description="PreFlight Alloy investigation pipeline"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True
    )

    # Batch processing command

    batch_parser = subparsers.add_parser(
        "batch"
    )

    batch_parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT)
    )

    batch_parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT)
    )

    batch_parser.add_argument(
        "--upload",
        action="store_true"
    )

    batch_parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    # Save investigation command

    diagnosis_parser = subparsers.add_parser(
        "diagnosis"
    )

    diagnosis_parser.add_argument(
        "--run-dir",
        required=True
    )

    diagnosis_parser.add_argument(
        "--report",
        required=True
    )

    args = parser.parse_args()

    if args.command == "batch":

        if args.limit is not None and args.limit < 1:

            parser.error(
                "--limit must be positive."
            )

        run_batch(
            input_dir=args.input,
            output_dir=args.output,
            upload=args.upload,
            limit=args.limit
        )

    elif args.command == "diagnosis":

        save_diagnosis(
            run_dir=args.run_dir,
            report_file=args.report
        )


if __name__ == "__main__":

    main()