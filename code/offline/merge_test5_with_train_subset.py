#!/usr/bin/env python3
"""Merge a reproducible subset of train replay samples with test5 and predict."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from predict_gpr_from_saved_model import write_delta_d_csv
from train_gpr_from_pose_data import (
    apply_std_calibration,
    build_samples_from_csvs,
    load_model_artifact,
    make_metric_block,
    predict_with_uncertainty,
)


def sample_key(sample):
    return str(sample.get("session_id", "")), int(sample["sample_k"])


def metric_block(samples, prediction, prediction_std):
    truth = np.asarray(
        [sample["target_delta_d"] for sample in samples], dtype=float
    )
    return make_metric_block(
        truth,
        prediction,
        prediction_std,
        error_thresholds=[0.02, 0.05, 0.1, 0.2],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--test-csv", required=True)
    parser.add_argument("--train-predictions", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--subset-count", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--step-limit", type=float, default=0.5)
    parser.add_argument("--motion-mismatch-limit", type=float, default=0.4)
    parser.add_argument("--outdir", required=True)
    args = parser.parse_args()

    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    train_samples, train_metadata = build_samples_from_csvs(
        [args.train_csv],
        step_limit=args.step_limit,
        motion_mismatch_limit=args.motion_mismatch_limit,
        ndi_edge_guard=2,
        model_format_version=9,
    )
    test_samples, test_metadata = build_samples_from_csvs(
        [args.test_csv],
        step_limit=args.step_limit,
        motion_mismatch_limit=args.motion_mismatch_limit,
        ndi_edge_guard=2,
        model_format_version=9,
    )
    if (
        train_metadata["calibration_version"]
        != test_metadata["calibration_version"]
    ):
        raise ValueError("Train subset and test5 use different calibration versions.")
    if tuple(train_metadata["condition_signature"]) != tuple(
        test_metadata["condition_signature"]
    ):
        raise ValueError("Train subset and test5 use different experiment conditions.")

    train_by_key = {sample_key(sample): sample for sample in train_samples}
    candidate_keys = []
    with Path(args.train_predictions).open(
        "r", encoding="utf-8", newline=""
    ) as stream:
        for row in csv.DictReader(stream):
            candidate_keys.append((str(row["session_id"]), int(row["sample_k"])))
    candidate_keys = list(dict.fromkeys(candidate_keys))
    missing_keys = [key for key in candidate_keys if key not in train_by_key]
    if missing_keys:
        raise ValueError(
            f"{len(missing_keys)} candidate train samples are no longer eligible."
        )
    subset_count = int(args.subset_count)
    if subset_count <= 0 or subset_count > len(candidate_keys):
        raise ValueError(
            f"subset-count must be in 1..{len(candidate_keys)}, got {subset_count}."
        )
    selected_positions = np.sort(
        np.random.default_rng(args.seed).choice(
            len(candidate_keys), size=subset_count, replace=False
        )
    )
    selected_keys = [candidate_keys[index] for index in selected_positions]
    added_train_samples = [train_by_key[key] for key in selected_keys]
    combined_samples = list(test_samples) + added_train_samples

    artifact = load_model_artifact(
        args.model,
        expected_calibration_version=test_metadata["calibration_version"],
        expected_condition_signature=test_metadata["condition_signature"],
    )
    features = np.asarray(
        [sample["features"] for sample in combined_samples], dtype=float
    )
    prediction, prediction_std = predict_with_uncertainty(
        artifact["model"], artifact["scaler"], features
    )
    std_scale = np.maximum(
        np.asarray(artifact.get("std_calibration_scale", np.ones(4)), dtype=float),
        1.0,
    )
    prediction_std = apply_std_calibration(prediction_std, std_scale)

    test_count = len(test_samples)
    test_prediction = prediction[:test_count]
    test_std = prediction_std[:test_count]
    added_prediction = prediction[test_count:]
    added_std = prediction_std[test_count:]

    output_csv = outdir / "test5_plus_train5_random500_predictions.csv"
    write_delta_d_csv(
        combined_samples, prediction, prediction_std, output_csv
    )
    selected_manifest = outdir / "added_train5_random500_manifest.csv"
    with selected_manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["session_id", "sample_k"])
        writer.writerows(selected_keys)

    summary = {
        "warning": (
            "The added train5 rows are training-set replay samples. "
            "Merged metrics are not an independent generalization estimate."
        ),
        "model": str(Path(args.model).resolve()),
        "test_csv": str(Path(args.test_csv).resolve()),
        "train_csv": str(Path(args.train_csv).resolve()),
        "train_candidate_predictions": str(
            Path(args.train_predictions).resolve()
        ),
        "seed": int(args.seed),
        "train_candidate_count": len(candidate_keys),
        "added_train_count": len(added_train_samples),
        "test5_count": len(test_samples),
        "combined_count": len(combined_samples),
        "motion_mismatch_limit_mm": float(args.motion_mismatch_limit),
        "metrics": {
            "test5_independent": metric_block(
                test_samples, test_prediction, test_std
            ),
            "train5_replay_added": metric_block(
                added_train_samples, added_prediction, added_std
            ),
            "combined_mixed": metric_block(
                combined_samples, prediction, prediction_std
            ),
        },
        "prediction_csv": str(output_csv),
        "selected_manifest": str(selected_manifest),
    }
    summary_json = outdir / "merged_prediction_metrics.json"
    summary_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report_lines = [
        "# Test5 + Train5 Random Subset Prediction",
        "",
        f"- Test5 independent samples: {len(test_samples)}",
        f"- Added train5 replay samples: {len(added_train_samples)}",
        f"- Combined samples: {len(combined_samples)}",
        f"- Subset seed: {args.seed}",
        "",
        "| Group | MAE (mm) | RMSE (mm) | R2 |",
        "|---|---:|---:|---:|",
    ]
    for label, block in summary["metrics"].items():
        overall = block["overall"]
        report_lines.append(
            f"| {label} | {overall['mae']:.6f} | "
            f"{overall['rmse']:.6f} | {overall['r2']:.6f} |"
        )
    report_lines.extend([
        "",
        "Warning: combined_mixed includes training-set replay rows and must not "
        "be reported as independent test accuracy.",
    ])
    (outdir / "merged_prediction_report.md").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
