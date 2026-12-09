#!/usr/bin/env python3
"""Summarize all and in-training-range rows from a GPR prediction CSV."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np


def load_trainer(path: Path):
    spec = importlib.util.spec_from_file_location("gpr_trainer_metrics", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import trainer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metric_arrays(rows: list[dict[str, str]]):
    true = np.asarray(
        [[float(row[f"true_delta_d_{axis}"]) for axis in range(1, 5)] for row in rows]
    )
    pred = np.asarray(
        [[float(row[f"pred_delta_d_{axis}"]) for axis in range(1, 5)] for row in rows]
    )
    std = np.asarray(
        [[float(row[f"pred_std_delta_d_{axis}"]) for axis in range(1, 5)] for row in rows]
    )
    return true, pred, std


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--strict-predictions", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    trainer = load_trainer(args.trainer.resolve())
    with args.predictions.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    with args.manifest.open("r", encoding="utf-8", newline="") as stream:
        manifest_rows = list(csv.DictReader(stream))

    allowed = {
        int(row["sample_k"])
        for row in manifest_rows
        if int(row["in_training_feature_range"]) == 1
    }
    manifest_keys = {int(row["sample_k"]) for row in manifest_rows}
    prediction_keys = {int(row["sample_k"]) for row in rows}
    if manifest_keys != prediction_keys:
        raise ValueError(
            "Prediction and range-manifest sample IDs differ: "
            f"manifest_only={sorted(manifest_keys - prediction_keys)[:10]}, "
            f"prediction_only={sorted(prediction_keys - manifest_keys)[:10]}"
        )

    strict_rows = [row for row in rows if int(row["sample_k"]) in allowed]
    outside_rows = [row for row in rows if int(row["sample_k"]) not in allowed]
    args.strict_predictions.parent.mkdir(parents=True, exist_ok=True)
    with args.strict_predictions.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(strict_rows)

    thresholds = [0.02, 0.05, 0.1, 0.2]

    def metrics_for(selected: list[dict[str, str]]):
        true, pred, std = metric_arrays(selected)
        return trainer.make_metric_block(
            true, pred, std, error_thresholds=thresholds
        )

    def baseline_comparison(selected: list[dict[str, str]]):
        true, pred, _ = metric_arrays(selected)
        model_error = true - pred
        baseline_mae_axes = np.mean(np.abs(true), axis=0)
        model_mae_axes = np.mean(np.abs(model_error), axis=0)
        baseline_rmse_axes = np.sqrt(np.mean(true ** 2, axis=0))
        model_rmse_axes = np.sqrt(np.mean(model_error ** 2, axis=0))
        baseline_mae = float(np.mean(np.abs(true)))
        model_mae = float(np.mean(np.abs(model_error)))
        baseline_rmse = float(np.sqrt(np.mean(true ** 2)))
        model_rmse = float(np.sqrt(np.mean(model_error ** 2)))
        return {
            "baseline_definition": "predict delta_d=0 (no learned compensation)",
            "baseline_mae": baseline_mae,
            "model_mae": model_mae,
            "mae_improvement_fraction": (baseline_mae - model_mae) / baseline_mae,
            "baseline_rmse": baseline_rmse,
            "model_rmse": model_rmse,
            "rmse_improvement_fraction": (baseline_rmse - model_rmse) / baseline_rmse,
            "per_axis": [
                {
                    "axis": axis + 1,
                    "baseline_mae": float(baseline_mae_axes[axis]),
                    "model_mae": float(model_mae_axes[axis]),
                    "mae_improvement_fraction": float(
                        (baseline_mae_axes[axis] - model_mae_axes[axis])
                        / baseline_mae_axes[axis]
                    ),
                    "baseline_rmse": float(baseline_rmse_axes[axis]),
                    "model_rmse": float(model_rmse_axes[axis]),
                    "rmse_improvement_fraction": float(
                        (baseline_rmse_axes[axis] - model_rmse_axes[axis])
                        / baseline_rmse_axes[axis]
                    ),
                }
                for axis in range(4)
            ],
        }

    result = {
        "model_target": "delta_d (commanded increment minus realized increment)",
        "source_predictions": str(args.predictions.resolve()),
        "range_manifest": str(args.manifest.resolve()),
        "all_samples": len(rows),
        "strict_in_training_range_samples": len(strict_rows),
        "outside_training_range_samples": len(outside_rows),
        "all_metrics": metrics_for(rows),
        "strict_in_training_range_metrics": metrics_for(strict_rows),
        "outside_training_range_metrics": metrics_for(outside_rows),
        "all_vs_no_compensation": baseline_comparison(rows),
        "strict_in_training_range_vs_no_compensation": baseline_comparison(strict_rows),
        "outside_training_range_vs_no_compensation": baseline_comparison(outside_rows),
        "strict_predictions": str(args.strict_predictions.resolve()),
    }
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    def pct(value: float) -> str:
        return f"{100.0 * value:.2f}%"

    lines = [
        "# Independent test5_clean result",
        "",
        f"- All quality-accepted samples: {len(rows)}",
        f"- Strictly inside all 32 training-feature ranges: {len(strict_rows)}",
        f"- Outside at least one training-feature range: {len(outside_rows)}",
        "",
        "## Overall delta_d metrics",
        "",
        "| Subset | Samples | MAE | RMSE | P90AE | MaxAE | R2 | <=0.02 | <=0.05 | <=0.1 | <=0.2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key, count in (
        ("All", "all_metrics", len(rows)),
        ("Strict in range", "strict_in_training_range_metrics", len(strict_rows)),
        ("Outside range", "outside_training_range_metrics", len(outside_rows)),
    ):
        metric = result[key]["overall"]
        lines.append(
            f"| {label} | {count} | {metric['mae']:.6f} | {metric['rmse']:.6f} | "
            f"{metric['p90ae']:.6f} | {metric['maxae']:.6f} | {metric['r2']:.6f} | "
            f"{pct(metric['within_0.02'])} | {pct(metric['within_0.05'])} | "
            f"{pct(metric['within_0.1'])} | {pct(metric['within_0.2'])} |"
        )
    lines.extend(
        [
            "",
            "## Strict in-range improvement versus no learned compensation",
            "",
            "| Axis | Baseline MAE | Model MAE | MAE improvement | Baseline RMSE | Model RMSE | RMSE improvement |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for metric in result["strict_in_training_range_vs_no_compensation"]["per_axis"]:
        lines.append(
            f"| {metric['axis']} | {metric['baseline_mae']:.6f} | {metric['model_mae']:.6f} | "
            f"{pct(metric['mae_improvement_fraction'])} | {metric['baseline_rmse']:.6f} | "
            f"{metric['model_rmse']:.6f} | {pct(metric['rmse_improvement_fraction'])} |"
        )
    strict_comparison = result["strict_in_training_range_vs_no_compensation"]
    lines.extend(
        [
            "",
            f"Overall strict-range MAE improvement: {pct(strict_comparison['mae_improvement_fraction'])}",
            f"Overall strict-range RMSE improvement: {pct(strict_comparison['rmse_improvement_fraction'])}",
            "",
            "## Strict in-range metrics by axis",
            "",
            "| Axis | MAE | RMSE | P90AE | MaxAE | R2 | <=0.05 | <=0.1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for metric in result["strict_in_training_range_metrics"]["per_axis"]:
        lines.append(
            f"| {metric['axis']} | {metric['mae']:.6f} | {metric['rmse']:.6f} | "
            f"{metric['p90ae']:.6f} | {metric['maxae']:.6f} | {metric['r2']:.6f} | "
            f"{pct(metric['within_0.05'])} | {pct(metric['within_0.1'])} |"
        )
    lines.extend(
        [
            "",
            f"Strict prediction CSV: `{args.strict_predictions.resolve()}`",
            f"Machine-readable summary: `{args.summary.resolve()}`",
            "",
        ]
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
