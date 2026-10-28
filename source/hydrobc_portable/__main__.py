"""Command-line path preflight, with no scientific or optional dependencies."""

import argparse
import json

from . import resolve_config, write_plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="JSON path configuration.")
    parser.add_argument(
        "--input-root", help="Override input root, relative to the config directory."
    )
    parser.add_argument(
        "--output-root", help="Override output root, relative to the config directory."
    )
    parser.add_argument(
        "--write-plan", metavar="OUTPUT_NAME", help="Write a new named output file."
    )
    args = parser.parse_args()
    try:
        plan = resolve_config(args.config, input_root=args.input_root, output_root=args.output_root)
        if args.write_plan:
            write_plan(plan, args.write_plan)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Path preflight failed: {exc}\n")
    print(json.dumps(plan.as_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
