import argparse
import json

from pathlib import Path


def load_vla_instruction(path):

    path = Path(path)

    data = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if data.get("status") != "READY_FOR_NEXT_SIMULATION":

        raise ValueError(
            "VLA retry has not been approved."
        )

    instruction = data.get("instruction")

    if not isinstance(instruction, str):

        raise ValueError(
            "Invalid VLA instruction."
        )

    if not instruction.strip():

        raise ValueError(
            "VLA instruction is empty."
        )

    return instruction


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "path",
        help="Path to generated vla_input.json"
    )

    args = parser.parse_args()

    instruction = load_vla_instruction(
        args.path
    )

    print(instruction)