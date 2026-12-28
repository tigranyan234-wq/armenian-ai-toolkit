"""Streaming JSONL validation and normalized export for instruction datasets."""
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
from .text import normalize, analyze


@dataclass
class DatasetReport:
    rows: int = 0
    valid: int = 0
    invalid: int = 0
    duplicates: int = 0
    low_armenian: int = 0
    exported: int = 0
    issues: list[dict] = field(default_factory=list)
    omitted_issues: int = 0

    def as_dict(self):
        return asdict(self)


def validate_dataset(source: str | Path, *, output: str | Path | None = None,
                     min_armenian_ratio: float = 0.0, max_issues: int = 100) -> DatasetReport:
    """Validate records containing nonempty instruction/output strings.
    Optional input defaults to empty. Extra fields are preserved on export.
    Reject malformed or duplicate rows and optionally filter low Armenian ratio.
    The ratio measures script share across the three text fields, not semantics.
    """
    if not 0 <= min_armenian_ratio <= 1:
        raise ValueError("min_armenian_ratio must be between 0 and 1")
    if max_issues < 0:
        raise ValueError("max_issues must be nonnegative")
    source = Path(source)
    if output is not None and Path(output).resolve() == source.resolve():
        raise ValueError("Output must differ from input")
    report = DatasetReport()
    seen = set()
    def issue(line, reason):
        if len(report.issues) < max_issues:
            report.issues.append({"line": line, "reason": reason})
        else:
            report.omitted_issues += 1
    def reject_constant(token):
        raise ValueError("nonstandard JSON constant: " + token)
    with source.open(encoding="utf-8-sig") as reader:
        writer = Path(output).open("x", encoding="utf-8") if output is not None else None
        try:
            for line_no, line in enumerate(reader, 1):
                if not line.strip():
                    continue
                report.rows += 1
                try:
                    record = json.loads(line, parse_constant=reject_constant)
                except ValueError:
                    issue(line_no, "invalid JSON")
                    report.invalid += 1
                    continue
                if not isinstance(record, dict):
                    issue(line_no, "expected object")
                    report.invalid += 1
                    continue
                required = ("instruction", "output")
                if any(not isinstance(record.get(k), str) or not normalize(record[k]) for k in required):
                    issue(line_no, "instruction and output must be nonempty strings")
                    report.invalid += 1
                    continue
                if not isinstance(record.get("input", ""), str):
                    issue(line_no, "input must be a string")
                    report.invalid += 1
                    continue
                normalized = dict(record)
                for key in ("instruction", "input", "output"):
                    normalized[key] = normalize(record.get(key, ""))
                signature = tuple(normalized[k].casefold() for k in ("instruction", "input", "output"))
                if signature in seen:
                    report.duplicates += 1
                    issue(line_no, "duplicate normalized record")
                    continue
                seen.add(signature)
                report.valid += 1
                ratio = analyze(" ".join(signature))["armenian_ratio"]
                if ratio < min_armenian_ratio:
                    report.low_armenian += 1
                    issue(line_no, "Armenian script ratio below threshold")
                    continue
                if writer is not None:
                    writer.write(json.dumps(normalized, ensure_ascii=False, allow_nan=False) + "\n")
                    report.exported += 1
        finally:
            if writer is not None:
                writer.close()
    return report
