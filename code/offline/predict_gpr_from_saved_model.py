r"""Load a saved command-event GPR, predict externally, and export results.

Default held-out workflow (PowerShell):
    python .\predict_gpr_from_saved_model.py --model-path .\gpr_training_outputs\gpr_model.pkl

With no ``--csv`` argument, the two smallest CSVs in ``.\gpr_sessions`` are
predicted, while the artifact is checked against the two largest training files.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from train_gpr_from_pose_data import (
    DATA_SCHEMA_VERSION,
    apply_std_calibration,
    build_samples_from_csvs,
    compute_std_calibration_scale,
    feature_names_for_model_format,
    load_model_artifact,
    make_metric_block,
    make_metrics_by_source_file,
    parse_error_thresholds,
    parse_example_selection_mode,
    parse_split_mode,
    parse_span_steps,
    print_data_audit,
    predict_with_uncertainty,
    resolve_csv_paths,
    split_session_files_by_size,
    split_samples_train_val_test,
)


def format_vector(values, precision=6):
    return "[" + ", ".join(f"{value:.{precision}f}" for value in values) + "]"


def write_delta_d_csv(samples, pred_delta_d, pred_std, output_path):
    header = (
        ["session_id", "source_file", "sample_k", "sample_end_k", "span_step", "time_k"]
        + [f"current_actual_q_{i+1}" for i in range(4)]
        + [f"command_increment_{i+1}" for i in range(4)]
        + [f"nominal_next_q_{i+1}" for i in range(4)]
        + [f"true_delta_d_{i+1}" for i in range(4)]
        + [f"pred_delta_d_{i+1}" for i in range(4)]
        + [f"err_delta_d_{i+1}" for i in range(4)]
        + [f"pred_std_delta_d_{i+1}" for i in range(4)]
        + [f"true_realized_increment_{i+1}" for i in range(4)]
        + [f"pred_realized_increment_{i+1}" for i in range(4)]
        + [f"err_realized_increment_{i+1}" for i in range(4)]
        + [f"true_next_q_{i+1}" for i in range(4)]
        + [f"pred_next_q_{i+1}" for i in range(4)]
        + [f"err_next_q_{i+1}" for i in range(4)]
    )
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, sample in enumerate(samples):
            true_delta_d = sample["target_delta_d"]
            pred_d = pred_delta_d[i]
            current_q = sample["q_act_current"]
            command_increment = sample["du_k"]
            nominal_next_q = current_q + command_increment
            true_realized = sample["realized_increment"]
            pred_realized = command_increment - pred_d
            true_next_q = sample["q_act_next"]
            pred_next_q = current_q + pred_realized

            row = [
                sample.get("session_id", ""),
                sample.get("source_file", ""),
                sample["sample_k"],
                sample.get("sample_end_k", sample["sample_k"]),
                sample.get("span_step", 1),
                f'{sample["time_k"]:.6f}',
            ]
            row += [f"{x:.10f}" for x in current_q]
            row += [f"{x:.10f}" for x in command_increment]
            row += [f"{x:.10f}" for x in nominal_next_q]
            row += [f"{x:.10f}" for x in true_delta_d]
            row += [f"{x:.10f}" for x in pred_d]
            row += [f"{x:.10f}" for x in (pred_d - true_delta_d)]
            row += [f"{x:.10f}" for x in pred_std[i]]
            row += [f"{x:.10f}" for x in true_realized]
            row += [f"{x:.10f}" for x in pred_realized]
            row += [f"{x:.10f}" for x in (pred_realized - true_realized)]
            row += [f"{x:.10f}" for x in true_next_q]
            row += [f"{x:.10f}" for x in pred_next_q]
            row += [f"{x:.10f}" for x in (pred_next_q - true_next_q)]
            writer.writerow(row)


def select_prediction_examples(samples, pred_delta_d, limit=0, mode="best", seed=42):
    total = len(samples)
    if limit <= 0 or limit >= total:
        return samples, pred_delta_d

    mode = parse_example_selection_mode(mode)

    scored_indices = []
    for i, sample in enumerate(samples):
        err = pred_delta_d[i] - sample["target_delta_d"]
        score = float(np.linalg.norm(err))
        scored_indices.append((score, i))

    if mode == "best":
        scored_indices.sort(key=lambda item: (item[0], item[1]))
        selected_indices = [index for _, index in scored_indices[:limit]]
    elif mode == "worst":
        scored_indices.sort(key=lambda item: (-item[0], item[1]))
        selected_indices = [index for _, index in scored_indices[:limit]]
    else:
        rng = np.random.default_rng(seed)
        selected_indices = rng.choice(total, size=limit, replace=False).tolist()

    selected_samples = [samples[index] for index in selected_indices]
    selected_pred_delta_d = pred_delta_d[selected_indices]
    return selected_samples, selected_pred_delta_d


def print_prediction_errors(samples, pred_delta_d, limit, selection_mode="best", seed=42):
    selected_samples, selected_pred_delta_d = select_prediction_examples(
        samples,
        pred_delta_d,
        limit=limit,
        mode=selection_mode,
        seed=seed,
    )
    total = len(samples)
    rows_to_print = len(selected_samples)
    print(f"Prediction rows shown: {rows_to_print}/{total} ({selection_mode} overall delta_d error)")

    for i in range(rows_to_print):
        sample = selected_samples[i]
        true_delta_d = sample["target_delta_d"]
        pred_d = selected_pred_delta_d[i]
        err_delta_d = pred_d - true_delta_d
        pred_realized = sample["du_k"] - pred_d
        pred_next_q = sample["q_act_current"] + pred_realized
        err_next_q = pred_next_q - sample["q_act_next"]

        print(
            f"Sample {sample['sample_k']}->{sample.get('sample_end_k', sample['sample_k'])} "
            f"(span={sample.get('span_step', 1)}) @ time {sample['time_k']:.6f}"
        )
        print(f"  true_delta_d: {format_vector(true_delta_d)}")
        print(f"  pred_delta_d: {format_vector(pred_d)}")
        print(f"  err_delta_d:  {format_vector(err_delta_d)}")
        print(f"  true_next_q:  {format_vector(sample['q_act_next'])}")
        print(f"  pred_next_q:  {format_vector(pred_next_q)}")
        print(f"  err_next_q:   {format_vector(err_next_q)}")


def select_prediction_subset(
    samples, max_predict_samples, subset_mode, seed=42
):
    total = len(samples)
    if max_predict_samples <= 0 or max_predict_samples >= total:
        return samples

    subset_mode = str(subset_mode).strip().lower()
    if subset_mode not in {"head", "uniform", "random"}:
        raise ValueError(
            f"Unsupported subset mode: {subset_mode}. "
            "Expected 'head', 'uniform', or 'random'."
        )

    if subset_mode == "head":
        return samples[:max_predict_samples]

    if subset_mode == "random":
        random_indices = np.random.default_rng(int(seed)).choice(
            total, size=max_predict_samples, replace=False
        )
        # Preserve chronological order in the CSV while retaining a genuinely
        # random, deterministic set of sample indices.
        return [samples[index] for index in np.sort(random_indices)]

    sample_indices = np.linspace(0, total - 1, max_predict_samples, dtype=int)
    return [samples[index] for index in sample_indices]


def make_split_metrics(samples, pred_delta_d, error_thresholds=None):
    y_true = np.asarray([s["target_delta_d"] for s in samples], dtype=float)
    true_realized = np.asarray([s["realized_increment"] for s in samples], dtype=float)
    pred_realized = np.asarray([s["du_k"] for s in samples], dtype=float) - pred_delta_d
    true_next_q = np.asarray([s["q_act_next"] for s in samples], dtype=float)
    pred_next_q = np.asarray([s["q_act_current"] for s in samples], dtype=float) + pred_realized
    return {
        "delta_d": make_metric_block(y_true, pred_delta_d, error_thresholds=error_thresholds),
        "realized_increment": make_metric_block(true_realized, pred_realized, error_thresholds=error_thresholds),
        "next_q": make_metric_block(true_next_q, pred_next_q, error_thresholds=error_thresholds),
    }


def print_metric_summary(title, metric_block):
    print(title)
    print(json.dumps(metric_block["overall"], indent=2))


def print_per_axis_metrics(title, metric_block):
    print(title)
    print(json.dumps(metric_block["per_axis"], indent=2))


def write_prediction_report(report_path, summary):
    metrics = summary["test_metrics"]
    delta = metrics["delta_d"]["overall"]
    realized = metrics["realized_increment"]["overall"]
    next_q = metrics["next_q"]["overall"]
    audit = summary["data_audit"]["totals"]
    lines = [
        "# Residual Model Prediction Summary",
        "",
        f"- Model: `{summary['model_path']}`",
        f"- Model family: `{summary.get('model_family', 'gpr')}`",
        f"- Source CSVs: `{summary['source_csv']}`",
        f"- Valid samples: {summary['total_samples']}",
        f"- Exported split / rows: {summary['predict_split']} / {summary['predicted_samples']}",
        f"- Declared invalid boundaries skipped: {audit['declared_invalid_boundaries']}",
        f"- Invalid-adjacent samples skipped: {audit['skipped_invalid_boundary_samples']}",
        f"- Recovery/non-sweep samples skipped: {audit.get('skipped_non_sweep_boundary_samples', 0)}",
        f"- Cross-segment samples skipped: {audit.get('skipped_segment_boundary_samples', 0)}",
        f"- NDI edge-guard samples skipped: {audit.get('skipped_ndi_edge_guard_samples', 0)}",
        f"- Event roles: {audit.get('event_role_counts', {})}",
        f"- Accepted command step bands: {audit.get('command_step_band_counts', {})}",
        f"- Non-finite-command samples skipped: {audit['skipped_nonfinite_command_samples']}",
        f"- Step-limit samples skipped: {audit['skipped_step_limit_samples']}",
        f"- Motion-mismatch samples skipped: {audit.get('skipped_motion_mismatch_samples', 0)}",
        f"- Motion-mismatch limit: {summary.get('motion_mismatch_limit_mm', 0.4):.3f} mm",
        "",
        "## Test Accuracy",
        "",
        "| Target | MAE | RMSE | MaxAE | R2 |",
        "|---|---:|---:|---:|---:|",
        f"| Residual delta_d | {delta['mae']:.6f} | {delta['rmse']:.6f} | {delta['maxae']:.6f} | {delta['r2']:.6f} |",
        f"| Realized increment | {realized['mae']:.6f} | {realized['rmse']:.6f} | {realized['maxae']:.6f} | {realized['r2']:.6f} |",
        f"| Next actual q | {next_q['mae']:.6f} | {next_q['rmse']:.6f} | {next_q['maxae']:.6f} | {next_q['r2']:.6f} |",
        "",
        f"Per-sample predictions: `{summary['output_csv']}`",
        f"Machine-readable metrics: `{summary['summary_json']}`",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description="Predict with a schema-v5 command-event residual artifact."
    )
    parser.add_argument(
        "--csv",
        nargs="+",
        default=None,
        help=(
            "One or more schema-v5 event CSV paths. Separate paths with spaces or commas; "
            "'all' merges every matching file and 'latest' selects only the newest. "
            "If omitted, the two smallest files in --session-dir are tested."
        ),
    )
    parser.add_argument(
        "--session-dir",
        default=str(Path(__file__).resolve().parent / "gpr_sessions"),
        help="Directory used by the automatic size-ranked four-session workflow.",
    )
    parser.add_argument("--test-only", action="store_true",
                        help="Treat every reconstructed record from explicit --csv files as held-out test data.")
    parser.add_argument(
        "--auto-size-split",
        action="store_true",
        help="Expect the model from the largest two files and test the smallest two files.",
    )
    parser.add_argument("--train-session-count", type=int, default=2)
    parser.add_argument("--test-session-count", type=int, default=2)
    parser.add_argument(
        "--outdir",
        default=None,
        help=(
            "Prediction output directory. Without --model-path, this also contains the model "
            "and defaults to ./gpr_training_outputs."
        ),
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Direct path to a saved gpr_model.pkl; easier for external prediction.",
    )
    parser.add_argument("--model-name", default="gpr_model.pkl", help="Saved command-event artifact filename.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Chronological train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Chronological validation split ratio.")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for grouped/random split reproduction; match the training command.",
    )
    parser.add_argument(
        "--split-mode",
        default="chronological",
        help="Dataset split mode: chronological or random.",
    )
    parser.add_argument(
        "--predict-split",
        default="test",
        help="Which split to export sample-level predictions for: test, val, train, or all.",
    )
    parser.add_argument("--step-limit", type=float, default=2.0, help="Reject samples with command increments above this limit.")
    parser.add_argument(
        "--motion-mismatch-limit",
        type=float,
        default=None,
        help=(
            "Maximum actual/command residual in mm. By default this is read "
            "from the model artifact (fallback: 0.4)."
        ),
    )
    parser.add_argument(
        "--ndi-edge-guard",
        type=int,
        default=None,
        help=(
            "NDI invalid-edge exclusion radius. By default this is read from the "
            "model artifact (v9 fallback: 2; v8 fallback: 0)."
        ),
    )
    parser.add_argument(
        "--strict-session-split",
        action="store_true",
        help="Keep complete SessionId groups disjoint when reproducing a split.",
    )
    parser.add_argument(
        "--enable-reversal-filter",
        action="store_true",
        help="Deprecated; runtime-compatible prediction rejects reversal filtering.",
    )
    parser.add_argument(
        "--reversal-eps",
        type=float,
        default=1e-4,
        help="Tolerance retained for matching the training data audit.",
    )
    parser.add_argument(
        "--span-steps",
        default="1",
        help="Must be 1 for the runtime-compatible command-event model.",
    )
    parser.add_argument(
        "--print-limit",
        type=int,
        default=0,
        help="How many per-sample prediction rows to print to the console. Default 0 disables row-by-row output.",
    )
    parser.add_argument(
        "--print-selection",
        default="best",
        help="How to choose printed examples: best, worst, or random.",
    )
    parser.add_argument(
        "--max-predict-samples",
        type=int,
        default=0,
        help="Maximum number of samples to predict. Use 0 to predict all samples in the selected split.",
    )
    parser.add_argument(
        "--predict-subset-mode",
        default="uniform",
        help="How to select a smaller prediction subset: head, uniform, or random.",
    )
    parser.add_argument(
        "--output-name",
        default="gpr_all_delta_d_predictions.csv",
        help="CSV filename for per-sample true/predicted delta_d values.",
    )
    parser.add_argument(
        "--summary-name",
        default="gpr_prediction_metrics.json",
        help="JSON filename for prediction settings, audit counts, and complete test metrics.",
    )
    parser.add_argument(
        "--report-name",
        default="gpr_prediction_report.md",
        help="Markdown filename for the human-readable prediction summary.",
    )
    parser.add_argument(
        "--calibrate-std",
        action="store_true",
        help="Apply post-hoc calibration using the validation split, then report calibrated test coverage metrics.",
    )
    parser.add_argument(
        "--error-threshold",
        type=float,
        default=None,
        help="Single absolute error threshold kept for backward compatibility. Prefer --error-thresholds.",
    )
    parser.add_argument(
        "--error-thresholds",
        default="0.02,0.05,0.1,0.2",
        help="Comma-separated absolute error thresholds used to report the fraction of predictions within tolerance.",
    )
    args = parser.parse_args()
    if args.test_only:
        if not args.csv or args.auto_size_split:
            raise ValueError("--test-only requires --csv and cannot use --auto-size-split.")
        if args.calibrate_std:
            raise ValueError("--test-only cannot calibrate uncertainty on the held-out test data.")
        if str(args.predict_split).strip().lower() not in {"test", "all"}:
            raise ValueError("--test-only exposes only --predict-split test or all.")
    error_thresholds = parse_error_thresholds(args.error_thresholds)
    if args.error_threshold is not None and args.error_threshold not in error_thresholds:
        error_thresholds = sorted(error_thresholds + [args.error_threshold])

    if args.auto_size_split and args.csv:
        raise ValueError("Use either --auto-size-split/--session-dir or --csv, not both.")
    auto_size_split = bool(args.auto_size_split or not args.csv)
    expected_training_paths = []
    ignored_csv_paths = []
    if auto_size_split:
        expected_training_paths, csv_paths, ignored_csv_paths = (
            split_session_files_by_size(
                args.session_dir,
                train_file_count=args.train_session_count,
                test_file_count=args.test_session_count,
            )
        )
        print("Automatic held-out prediction split by CSV file size:")
        for path in expected_training_paths:
            print(f"  MODEL TRAIN SOURCE: {path.name} ({path.stat().st_size} bytes)")
        for path in csv_paths:
            print(f"  TEST: {path.name} ({path.stat().st_size} bytes)")
        for path in ignored_csv_paths:
            print(f"  IGNORED: {path.name} ({path.stat().st_size} bytes)")
    else:
        csv_paths = resolve_csv_paths(args.csv)
    if args.model_path:
        model_path = Path(args.model_path).expanduser().resolve()
        outdir = (
            Path(args.outdir).expanduser().resolve()
            if args.outdir
            else model_path.parent / "prediction_results"
        )
    else:
        outdir = Path(args.outdir or "gpr_training_outputs").expanduser().resolve()
        model_path = outdir / args.model_name
    outdir.mkdir(parents=True, exist_ok=True)
    output_path = outdir / args.output_name
    summary_path = outdir / args.summary_name
    report_path = outdir / args.report_name
    span_steps = parse_span_steps(args.span_steps)
    filter_reversals = args.enable_reversal_filter

    if not model_path.is_file():
        raise FileNotFoundError(f"Saved model artifact not found: {model_path}")

    # Read the artifact contract before constructing features so legacy v8
    # (16 features) and current v9 (32 causal features) remain reproducible.
    artifact = load_model_artifact(model_path)
    model_format_version = int(artifact["format_version"])
    ndi_edge_guard = (
        int(artifact.get("ndi_edge_guard", 2 if model_format_version == 9 else 0))
        if args.ndi_edge_guard is None
        else int(args.ndi_edge_guard)
    )
    if ndi_edge_guard < 0:
        raise ValueError("--ndi-edge-guard must be non-negative.")
    motion_mismatch_limit = (
        float(artifact.get("motion_mismatch_limit_mm", 0.4))
        if args.motion_mismatch_limit is None
        else float(args.motion_mismatch_limit)
    )
    if motion_mismatch_limit < 0.0:
        raise ValueError("--motion-mismatch-limit must be non-negative.")

    samples, source_metadata = build_samples_from_csvs(
        csv_paths,
        step_limit=args.step_limit,
        motion_mismatch_limit=motion_mismatch_limit,
        span_steps=span_steps,
        filter_reversals=filter_reversals,
        reversal_eps=args.reversal_eps,
        allow_mixed_calibration=auto_size_split,
        ndi_edge_guard=ndi_edge_guard,
        model_format_version=model_format_version,
    )
    print_data_audit(source_metadata["data_audit"])
    if len(samples) < 10:
        raise RuntimeError("Not enough valid samples were constructed from the CSV.")
    if (
        args.strict_session_split
        and not auto_size_split
        and not args.test_only
        and len(source_metadata["session_ids"]) < 2
    ):
        raise ValueError(
            "--strict-session-split needs at least two independent SessionId values."
        )
    calibration_version = source_metadata["calibration_version"]

    if args.test_only:
        train_samples = []
        val_samples = []
        test_samples = list(samples)
        split_strategy = "explicit_test_only"
        if set(source_metadata["session_ids"]) & set(artifact.get("source_sessions", [])):
            raise ValueError("Held-out test SessionId overlaps the saved model's training sessions.")
    elif auto_size_split:
        train_samples = []
        val_samples = []
        test_samples = list(samples)
        split_strategy = "two_smallest_files_held_out_test"
        if args.calibrate_std:
            raise ValueError(
                "--calibrate-std requires an explicit validation CSV split. "
                "The automatic workflow keeps both smaller files untouched for testing; "
                "use the calibration already stored in the model artifact."
            )
    else:
        train_samples, val_samples, test_samples = split_samples_train_val_test(
            samples,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            split_mode=args.split_mode,
            seed=args.seed,
            group_by_session=len(source_metadata["session_ids"]) > 1,
            strict_session_split=args.strict_session_split,
        )
        split_strategy = parse_split_mode(args.split_mode)

    predict_split = str(args.predict_split).strip().lower()
    if predict_split not in {"train", "val", "test", "all"}:
        raise ValueError(f"Unsupported predict split: {args.predict_split}. Expected one of ['all', 'test', 'train', 'val'].")

    if auto_size_split and predict_split in {"train", "val"}:
        raise ValueError(
            "Automatic size-ranked prediction exposes only the untouched test files; "
            "use --predict-split test or all."
        )
    if predict_split == "train":
        prediction_pool = train_samples
    elif predict_split == "val":
        prediction_pool = val_samples
    elif predict_split == "test":
        prediction_pool = test_samples
    else:
        prediction_pool = samples

    selected_samples = select_prediction_subset(
        prediction_pool,
        args.max_predict_samples,
        args.predict_subset_mode,
        seed=args.seed,
    )
    if len(selected_samples) != len(prediction_pool):
        print(
            f"Selected {len(selected_samples)} prediction samples from {len(prediction_pool)} {predict_split} samples "
            f"(mode={args.predict_subset_mode})."
        )
    else:
        print(f"Using {len(selected_samples)} {predict_split} samples for prediction.")

    artifact = load_model_artifact(
        model_path,
        expected_calibration_version=(None if auto_size_split else calibration_version),
        expected_condition_signature=source_metadata["condition_signature"],
    )
    if auto_size_split:
        expected_training_names = {path.name for path in expected_training_paths}
        artifact_training_names = {
            Path(name).name for name in artifact.get("training_files", [])
        }
        if artifact_training_names != expected_training_names:
            raise ValueError(
                "The saved model was not trained from the current two largest session files. "
                f"Expected {sorted(expected_training_names)}, artifact contains "
                f"{sorted(artifact_training_names)}. Retrain with train_gpr_from_pose_data.py."
            )
    model = artifact["model"]
    scaler = artifact["scaler"]
    expected_feature_count = len(
        feature_names_for_model_format(artifact["format_version"])
    )
    if int(getattr(scaler, "n_features_in_", -1)) != expected_feature_count:
        raise ValueError(
            "Loaded artifact does not use the required "
            f"{expected_feature_count} features."
        )

    x_val = np.asarray([sample["features"] for sample in val_samples], dtype=float)
    x_test = np.asarray([sample["features"] for sample in test_samples], dtype=float)
    x_selected = np.asarray(
        [sample["features"] for sample in selected_samples], dtype=float
    )
    if val_samples:
        pred_delta_d_val, pred_std_val = predict_with_uncertainty(
            model, scaler, x_val
        )
    else:
        pred_delta_d_val = np.empty((0, 4), dtype=float)
        pred_std_val = np.empty((0, 4), dtype=float)
    pred_delta_d_test, pred_std_test = predict_with_uncertainty(model, scaler, x_test)
    selected_pred_delta_d, selected_pred_std = predict_with_uncertainty(
        model, scaler, x_selected
    )

    artifact_std_scale = np.asarray(
        artifact.get("std_calibration_scale", np.ones(4)), dtype=float
    )
    if artifact_std_scale.shape != (4,) or np.any(~np.isfinite(artifact_std_scale)):
        raise ValueError("Loaded artifact has an invalid std_calibration_scale.")
    std_calibration_scale = np.maximum(artifact_std_scale, 1.0)
    std_calibration_source = "artifact"
    if args.calibrate_std:
        std_calibration_scale = compute_std_calibration_scale(
            np.asarray([s["target_delta_d"] for s in val_samples], dtype=float),
            pred_delta_d_val,
            pred_std_val,
        )
        std_calibration_source = "validation_override"

    effective_pred_std_test = apply_std_calibration(
        pred_std_test, std_calibration_scale
    )
    effective_selected_pred_std = apply_std_calibration(
        selected_pred_std, std_calibration_scale
    )
    raw_test_metric = make_metric_block(
        np.asarray([s["target_delta_d"] for s in test_samples], dtype=float),
        pred_delta_d_test,
        pred_std_test,
        error_thresholds=error_thresholds,
    )
    test_metrics = {
        **make_split_metrics(test_samples, pred_delta_d_test, error_thresholds=error_thresholds),
        "delta_d": make_metric_block(
            np.asarray([s["target_delta_d"] for s in test_samples], dtype=float),
            pred_delta_d_test,
            effective_pred_std_test,
            error_thresholds=error_thresholds,
        ),
    }
    test_metrics_by_file = make_metrics_by_source_file(
        test_samples,
        pred_delta_d_test,
        effective_pred_std_test,
        error_thresholds=error_thresholds,
    )
    selected_metrics = {
        **make_split_metrics(
            selected_samples,
            selected_pred_delta_d,
            error_thresholds=error_thresholds,
        ),
        "delta_d": make_metric_block(
            np.asarray(
                [sample["target_delta_d"] for sample in selected_samples],
                dtype=float,
            ),
            selected_pred_delta_d,
            effective_selected_pred_std,
            error_thresholds=error_thresholds,
        ),
    }

    write_delta_d_csv(
        selected_samples,
        selected_pred_delta_d,
        effective_selected_pred_std,
        output_path,
    )
    print_metric_summary(
        "Selected prediction subset delta d overall metrics:",
        selected_metrics["delta_d"],
    )
    print_per_axis_metrics(
        "Selected prediction subset delta d per-axis metrics:",
        selected_metrics["delta_d"],
    )
    print_metric_summary("Test effective delta d overall metrics:", test_metrics["delta_d"])
    print_per_axis_metrics("Test effective delta d per-axis metrics:", test_metrics["delta_d"])
    for source_file, file_metrics in test_metrics_by_file.items():
        print_metric_summary(
            f"Held-out file {source_file} "
            f"({file_metrics['sample_count']} samples):",
            file_metrics["delta_d"],
        )
        print_per_axis_metrics(
            f"Held-out file {source_file} per-axis metrics:",
            file_metrics["delta_d"],
        )
    if np.any(std_calibration_scale > 1.0):
        print_metric_summary("Test raw delta d overall metrics:", raw_test_metric)
        print_per_axis_metrics("Test raw delta d per-axis metrics:", raw_test_metric)
    if args.print_limit > 0:
        print_prediction_errors(
            selected_samples,
            selected_pred_delta_d,
            limit=args.print_limit,
            selection_mode=args.print_selection,
            seed=args.seed,
        )

    summary = {
        "source_csv": source_metadata["source_files"],
        "source_sessions": source_metadata["session_ids"],
        "auto_size_split": auto_size_split,
        "test_only": bool(args.test_only),
        "expected_training_csv": [str(path) for path in expected_training_paths],
        "test_csv": [str(path) for path in csv_paths],
        "ignored_csv": [str(path) for path in ignored_csv_paths],
        "condition_signature": source_metadata["condition_signature"],
        "model_path": str(model_path),
        "data_schema_version": DATA_SCHEMA_VERSION,
        "model_format_version": artifact["format_version"],
        "model_family": artifact.get("model_family", "gpr"),
        "calibration_version": calibration_version,
        "calibration_versions": source_metadata.get(
            "calibration_versions", [calibration_version]
        ),
        "mixed_calibration": source_metadata.get("mixed_calibration", False),
        "span_steps": span_steps,
        "filter_reversals": filter_reversals,
        "reversal_eps": args.reversal_eps,
        "ndi_edge_guard": ndi_edge_guard,
        "motion_mismatch_limit_mm": motion_mismatch_limit,
        "strict_session_split": bool(args.strict_session_split),
        "total_samples": len(samples),
        "train_samples": len(train_samples),
        "val_samples": len(val_samples),
        "test_samples": len(test_samples),
        "train_ratio": (0.0 if auto_size_split or args.test_only else args.train_ratio),
        "val_ratio": (0.0 if auto_size_split or args.test_only else args.val_ratio),
        "test_ratio": (1.0 if auto_size_split or args.test_only else 1.0 - args.train_ratio - args.val_ratio),
        "seed": args.seed,
        "split_mode": split_strategy,
        "predict_split": predict_split,
        "predicted_samples": len(selected_samples),
        "predict_subset_mode": args.predict_subset_mode,
        "output_csv": str(output_path),
        "summary_json": str(summary_path),
        "report_markdown": str(report_path),
        "data_audit": source_metadata["data_audit"],
        "std_calibration": {
            "enabled": bool(np.any(std_calibration_scale > 1.0)),
            "source": std_calibration_source,
            "split": (
                "val"
                if args.calibrate_std
                else artifact.get("std_calibration_split")
            ),
            "sessions": (
                sorted({
                    str(sample.get("session_id", "")).strip()
                    for sample in val_samples
                    if str(sample.get("session_id", "")).strip()
                })
                if args.calibrate_std
                else list(artifact.get("std_calibration_sessions", []))
            ),
            "scale_factors": np.asarray(std_calibration_scale).tolist(),
        },
        "error_thresholds": error_thresholds,
        "test_metrics": test_metrics,
        "selected_metrics": selected_metrics,
        "test_metrics_by_file": test_metrics_by_file,
        "raw_test_delta_d_metrics": raw_test_metric,
    }
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    write_prediction_report(report_path, summary)
    print(json.dumps(summary, indent=2))
    print(f"Prediction CSV: {output_path}")
    print(f"Metrics JSON: {summary_path}")
    print(f"Readable report: {report_path}")


if __name__ == "__main__":
    main()
