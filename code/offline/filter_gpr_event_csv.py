#!/usr/bin/env python3
"""Repair cumulative motion-mismatch flags in a schema-v5 GPR event CSV.

The acquisition code historically compared a new boundary against the last
*valid* boundary.  Once a boundary was rejected, that could make later rows
look like large motion mismatches even when each adjacent motor step was fine.
This utility recomputes mismatch from adjacent boundaries, preserves every
other quality rejection, and writes a separate cleaned CSV plus an audit JSON.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


COMMAND_FIELDS = ("X1", "Y1", "X2", "Y2")
MEASURED_FIELDS = ("Act_q1", "Act_q2", "Act_q3", "Act_q4")
MISMATCH_PREFIX = "ndi_motion_mismatch:"


def _numbers(row: dict[str, str], fields: tuple[str, ...]) -> list[float]:
    return [float(row[name]) for name in fields]


def _finite(values: list[float]) -> bool:
    return all(math.isfinite(value) for value in values)


def clean_csv(source: Path, destination: Path, audit_path: Path, limit: float) -> dict:
    with source.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    required = {
        "BoundaryIndex",
        "MeasurementValid",
        "InvalidReason",
        "SegmentId",
        "MotionMismatchMaxAbsMm",
        "MotionMismatchLimitMm",
        *COMMAND_FIELDS,
        *MEASURED_FIELDS,
    }
    missing = sorted(required.difference(fieldnames))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not rows:
        raise ValueError("Input CSV has no data rows")

    command = [_numbers(row, COMMAND_FIELDS) for row in rows]
    measured = [_numbers(row, MEASURED_FIELDS) for row in rows]
    adjacent_mismatch = [math.nan] * len(rows)
    for index in range(1, len(rows)):
        values = command[index] + command[index - 1] + measured[index] + measured[index - 1]
        if not _finite(values):
            continue
        commanded_increment = [
            command[index][axis] - command[index - 1][axis] for axis in range(4)
        ]
        realized_increment = [
            measured[index][axis] - measured[index - 1][axis] for axis in range(4)
        ]
        adjacent_mismatch[index] = max(
            abs(realized_increment[axis] - commanded_increment[axis])
            for axis in range(4)
        )

    recovered = 0
    newly_rejected = 0
    true_mismatch_count = 0
    cleaned_valid: list[bool] = []

    for index, row in enumerate(rows):
        original_valid = int(row["MeasurementValid"]) == 1
        original_parts = [
            part.strip() for part in row.get("InvalidReason", "").split("|") if part.strip()
        ]
        other_reasons = [
            part for part in original_parts if not part.startswith(MISMATCH_PREFIX)
        ]
        mismatch = adjacent_mismatch[index]
        true_mismatch = math.isfinite(mismatch) and mismatch > limit
        if true_mismatch:
            true_mismatch_count += 1

        finite_boundary = _finite(command[index] + measured[index])
        reasons = list(other_reasons)
        if not finite_boundary and not reasons:
            reasons.append("nonfinite_pose_or_command")
        if true_mismatch:
            reasons.append(f"{MISMATCH_PREFIX}{mismatch:.6g}mm")

        is_valid = finite_boundary and not reasons
        if not original_valid and is_valid and original_parts:
            recovered += 1
        if original_valid and not is_valid and true_mismatch:
            newly_rejected += 1

        row["MeasurementValid"] = "1" if is_valid else "0"
        row["InvalidReason"] = "" if is_valid else "|".join(reasons)
        row["MotionMismatchMaxAbsMm"] = (
            f"{mismatch:.12g}" if math.isfinite(mismatch) else "nan"
        )
        row["MotionMismatchLimitMm"] = f"{limit:.12g}"
        cleaned_valid.append(is_valid)

    segment_id = 0
    for index, (row, is_valid) in enumerate(zip(rows, cleaned_valid)):
        if not is_valid and (index == 0 or cleaned_valid[index - 1]):
            segment_id += 1
        row["SegmentId"] = str(segment_id)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    report = {
        "source_file": str(source.resolve()),
        "clean_file": str(destination.resolve()),
        "clean_sha256": digest,
        "motion_mismatch_limit_mm": limit,
        "boundary_rows": len(rows),
        "recovered_cumulative_mismatch_boundaries": recovered,
        "newly_rejected_true_mismatch_boundaries": newly_rejected,
        "true_mismatch_transitions": true_mismatch_count,
        "valid_boundaries": sum(cleaned_valid),
        "invalid_boundaries": len(rows) - sum(cleaned_valid),
        "cleaning_rule": (
            "recompute adjacent max(abs(realized_increment-commanded_increment)); "
            "preserve all non-mismatch invalid reasons; rebuild SegmentId"
        ),
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--motion-mismatch-limit", type=float, default=1.0)
    args = parser.parse_args()
    if args.motion_mismatch_limit <= 0:
        raise ValueError("--motion-mismatch-limit must be positive")
    report = clean_csv(
        args.source,
        args.destination,
        args.audit,
        float(args.motion_mismatch_limit),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
