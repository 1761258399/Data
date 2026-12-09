#!/usr/bin/env python3
"""Build an in-training-range sample set from a cleaned GPR test session."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np


def load_trainer(path: Path):
    spec = importlib.util.spec_from_file_location("gpr_trainer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import trainer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--test-csv", type=Path, required=True)
    parser.add_argument("--filtered-csv", type=Path, required=True)
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()

    trainer = load_trainer(args.trainer.resolve())
    settings = dict(
        step_limit=2.0,
        motion_mismatch_limit=1.0,
        ndi_edge_guard=2,
        model_format_version=9,
    )
    train_audit: dict = {}
    test_audit: dict = {}
    train_samples = trainer.build_samples(args.train_csv, audit=train_audit, **settings)
    test_samples = trainer.build_samples(args.test_csv, audit=test_audit, **settings)

    x_train = np.asarray([sample["features"] for sample in train_samples], dtype=float)
    x_test = np.asarray([sample["features"] for sample in test_samples], dtype=float)
    lower = np.min(x_train, axis=0)
    upper = np.max(x_train, axis=0)
    names = list(trainer.feature_names_for_model_format(9))
    inside_matrix = (x_test >= lower - 1e-12) & (x_test <= upper + 1e-12)
    inside = np.all(inside_matrix, axis=1)
    filtered_samples = [
        sample for sample, keep in zip(test_samples, inside.tolist()) if keep
    ]

    args.filtered_csv.parent.mkdir(parents=True, exist_ok=True)
    trainer.write_dataset_csv(filtered_samples, args.filtered_csv)

    args.manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "sample_k",
                "sample_end_k",
                "in_training_feature_range",
                "outside_features",
            ),
        )
        writer.writeheader()
        for sample, flags in zip(test_samples, inside_matrix):
            outside_names = [name for name, flag in zip(names, flags) if not flag]
            writer.writerow(
                {
                    "sample_k": sample["sample_k"],
                    "sample_end_k": sample["sample_end_k"],
                    "in_training_feature_range": int(not outside_names),
                    "outside_features": "|".join(outside_names),
                }
            )

    outside_feature_counts = {
        name: int(np.count_nonzero(~inside_matrix[:, index]))
        for index, name in enumerate(names)
        if np.any(~inside_matrix[:, index])
    }
    position_inside = np.all(inside_matrix[:, :4], axis=1)
    report = {
        "trainer": str(args.trainer.resolve()),
        "training_csv": str(args.train_csv.resolve()),
        "test_csv": str(args.test_csv.resolve()),
        "filter_rule": "all 32 schema-v9 features inside train5_clean per-feature min/max",
        "training_samples": len(train_samples),
        "quality_accepted_test_samples": len(test_samples),
        "in_training_feature_range_samples": int(np.count_nonzero(inside)),
        "outside_training_feature_range_samples": int(np.count_nonzero(~inside)),
        "inside_training_position_range_samples": int(np.count_nonzero(position_inside)),
        "outside_training_position_range_samples": int(np.count_nonzero(~position_inside)),
        "outside_feature_counts": outside_feature_counts,
        "training_current_position_min": lower[:4].tolist(),
        "training_current_position_max": upper[:4].tolist(),
        "test_current_position_min": np.min(x_test[:, :4], axis=0).tolist(),
        "test_current_position_max": np.max(x_test[:, :4], axis=0).tolist(),
        "filtered_dataset": str(args.filtered_csv.resolve()),
        "sample_manifest": str(args.manifest_csv.resolve()),
        "test_data_audit": test_audit,
    }
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
