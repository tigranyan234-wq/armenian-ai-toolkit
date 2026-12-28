import argparse
import json
from pathlib import Path
import sys
from .text import normalize, analyze, to_latin
from .dataset import validate_dataset
from .classifier import TextClassifier


def main(argv=None):
    parser = argparse.ArgumentParser(prog="armenian-ai",
        description="Offline Armenian text and JSONL dataset toolkit")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("analyze", "normalize", "romanize"):
        sub = commands.add_parser(name)
        inp = sub.add_mutually_exclusive_group(required=True)
        inp.add_argument("--text")
        inp.add_argument("--file", type=Path)
    commands.choices["normalize"].add_argument("--lowercase", action="store_true")
    classify = commands.add_parser("classify")
    classify.add_argument("training", type=Path)
    classify.add_argument("--text", required=True)
    data = commands.add_parser("validate")
    data.add_argument("source", type=Path)
    data.add_argument("--output", type=Path)
    data.add_argument("--min-armenian-ratio", type=float, default=0.0)
    data.add_argument("--strict", action="store_true",
                      help="Return status 2 if rows are invalid, duplicated, or filtered")
    args = parser.parse_args(argv)
    try:
        if args.command == "classify":
            model = TextClassifier.from_jsonl(args.training)
            print(json.dumps(model.predict(args.text), ensure_ascii=False, indent=2))
            return 0
        if args.command == "validate":
            report = validate_dataset(args.source, output=args.output,
                min_armenian_ratio=args.min_armenian_ratio)
            print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
            return 2 if args.strict and (report.invalid or report.duplicates or report.low_armenian) else 0
        value = args.text if args.text is not None else args.file.read_text(encoding="utf-8-sig")
        if args.command == "analyze":
            print(json.dumps(analyze(value), ensure_ascii=False, indent=2))
        elif args.command == "normalize":
            print(normalize(value, lowercase=args.lowercase))
        else:
            print(to_latin(value))
        return 0
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
