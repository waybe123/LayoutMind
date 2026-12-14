import argparse
import json
import logging
from .experiment import run


def main():
    parser = argparse.ArgumentParser(prog="layoutmind")
    parser.add_argument("--version", action="version", version="%(prog)s 1.0.0")
    parser.add_argument(
        "command",
        choices=[
            "inspect",
            "ocr",
            "layout",
            "parse",
            "tables",
            "forms",
            "batch",
            "evaluate",
            "benchmark",
        ],
    )
    parser.add_argument("inputs", nargs="*")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)
    print(json.dumps(run(args.command, args.inputs, args.seed), indent=2, default=str))
