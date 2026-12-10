r"""Train and evaluate the command-event residual GPR outside Slicer.

Default four-session workflow (PowerShell):
    python .\train_gpr_from_pose_data.py --train-model

With no ``--csv`` argument, CSVs in ``.\gpr_sessions`` are ranked by file
size: the two largest form the training pool and the two smallest remain
untouched held-out tests.  Use ``--csv`` to retain the manual workflow.

Rows explicitly marked with ``MeasurementValid=0`` and samples that depend on
non-finite poses, invalid command increments, or an excessive difference between
commanded and realized motion are skipped and audited.  A structurally corrupt
CSV is still rejected instead of being silently accepted.
"""

import argparse
import csv
import glob
import hashlib
import json
import time
import threading
import warnings
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from scipy.optimize import minimize


SCRIPT_DIR = Path(__file__).resolve().parent
AXIS_COUNT = 4
DATA_SCHEMA_VERSION = 5
MODEL_FORMAT_VERSION = 9
SUPPORTED_MODEL_FORMAT_VERSIONS = {8, 9}
SAMPLE_MODE = "command_event_done"
MODEL_TARGET = "direct_command_event_residual"
LEGACY_V8_FEATURE_ORDER = ["q_m_i", "q_m_im1", "candidate_u_i", "u_im1"]
FEATURE_ORDER = [
    "q_m_i",
    "q_m_im1",
    "q_m_im2",
    "candidate_u_i",
    "u_im1",
    "u_im2",
    "tracking_error_i",
    "reversal_i",
]
DEFAULT_MAX_NDI_FRAME_AGE_S = 0.075
DEFAULT_COMMAND_TIMEOUT_S = 30.0
DEFAULT_MIN_REVERSAL_SAMPLES_PER_AXIS = 5
DEFAULT_MOTION_MISMATCH_LIMIT_MM = 0.4
DEFAULT_ESTIMATOR_FAMILY = "hybrid"
GPR_MODEL_FAMILY = "gpr"
HYBRID_MODEL_FAMILY = "axiswise_hybrid_v1"
HYBRID_ZERO_COMMAND_TAPER_MM = 0.05
PORTABLE_SCALER_KIND = "standard_scaler_numpy_v1"
PORTABLE_RIDGE_KIND = "ridge_numpy_v1"
PORTABLE_HIST_KIND = "hist_gradient_boosting_numpy_v1"
EVENT_CSV_FIELDS = {
    "SchemaVersion", "SampleMode", "SessionId", "BoundaryIndex",
    "PreviousCommandId", "MeasurementValid", "InvalidReason",
    "CommandSendWallTime", "CommandSendMonoTime",
    "CommandDoneWallTime", "CommandDoneMonoTime", "SettleEndMonoTime",
    "BoundaryRecordWallTime", "BoundaryRecordMonoTime", "NdiFrameId",
    "NdiDeviceTimestamp", "NdiReceiveWallTime", "NdiReceiveMonoTime",
    "NdiCaptureHostMonoTime", "NdiFrameIdAtDone", "ClockSyncValid",
    "TrackingQuality", "X1", "Y1", "X2", "Y2", "Act_X", "Act_Y",
    "Act_Z", "Act_Qx", "Act_Qy", "Act_Qz", "Act_Qw", "Act_Rx",
    "Act_Ry", "Act_Rz", "Act_q1", "Act_q2", "Act_q3", "Act_q4",
    "SpeedSetting", "AccelerationSetting", "LoadCondition",
    "CalibrationVersion",
}


def build_feature_names(model_format_version=MODEL_FORMAT_VERSION):
    if int(model_format_version) == 8:
        feature_groups = (
            "q_act_current",
            "q_act_prev",
            "du_k",
            "du_prev",
        )
    elif int(model_format_version) == 9:
        feature_groups = (
            "q_act_current",
            "q_act_prev",
            "q_act_prev_prev",
            "du_k",
            "du_prev",
            "du_prev_prev",
            "tracking_error",
            "reversal",
        )
    else:
        raise ValueError(
            f"Unsupported model format v{model_format_version}; expected v8 or v9."
        )
    return [f"{group}_{axis + 1}" for group in feature_groups for axis in range(AXIS_COUNT)]


def feature_order_for_model_format(model_format_version):
    version = int(model_format_version)
    if version == 8:
        return LEGACY_V8_FEATURE_ORDER.copy()
    if version == 9:
        return FEATURE_ORDER.copy()
    raise ValueError(f"Unsupported model format v{version}; expected v8 or v9.")


def feature_names_for_model_format(model_format_version):
    return build_feature_names(model_format_version)


FEATURE_NAMES = build_feature_names()
GPR_OPTIMIZER_MAXITER = 50000


def parse_feature_transform(feature_transform_arg):
    value = str(feature_transform_arg or "raw").strip().lower().replace("-", "_")
    aliases = {
        "raw": "raw",
        "none": "raw",
        "previous_realized": "previous_realized",
        "prev_realized": "previous_realized",
        "realized": "previous_realized",
        "midpoint_realized": "midpoint_realized",
        "mid_realized": "midpoint_realized",
        "previous_realized_command_delta": "previous_realized_command_delta",
        "realized_command_delta": "previous_realized_command_delta",
    }
    if value not in aliases:
        raise ValueError(
            f"Unsupported feature transform: {feature_transform_arg}. "
            "Expected raw, previous_realized, midpoint_realized, or "
            "previous_realized_command_delta."
        )
    return aliases[value]


def parse_axis_feature_transforms(axis_arg, fallback_transform="raw"):
    if axis_arg is None or not str(axis_arg).strip():
        return [parse_feature_transform(fallback_transform)] * AXIS_COUNT
    values = [
        parse_feature_transform(value)
        for value in str(axis_arg).split(",")
        if value.strip()
    ]
    if len(values) != AXIS_COUNT:
        raise ValueError(
            "--axis-feature-transforms requires exactly four comma-separated values."
        )
    return values


def parse_axis_target_outlier_z(axis_arg, fallback_z=0.0):
    if axis_arg is None or not str(axis_arg).strip():
        return [max(float(fallback_z), 0.0)] * AXIS_COUNT
    try:
        values = [float(value.strip()) for value in str(axis_arg).split(",")]
    except ValueError as exc:
        raise ValueError(
            "--axis-target-outlier-z must contain four comma-separated numbers."
        ) from exc
    if len(values) != AXIS_COUNT or any(value < 0.0 for value in values):
        raise ValueError(
            "--axis-target-outlier-z requires exactly four non-negative values."
        )
    return values


def build_feature_scaler(feature_transform):
    """Build a portable raw-input transformer followed by standardization."""
    feature_transform = parse_feature_transform(feature_transform)
    if feature_transform == "raw":
        return StandardScaler()

    # V9 raw columns are [q_i, q_(i-1), q_(i-2), u_i, u_(i-1),
    # u_(i-2), q_command_i-q_i, reversal_i].  Optional transforms replace
    # q_(i-1) with q_i-q_(i-1), and optionally u_(i-1) with u_i-u_(i-1).
    # The older-history, tracking-error, and reversal groups remain intact.
    matrix = np.eye(len(FEATURE_NAMES), dtype=float)
    if feature_transform == "midpoint_realized":
        matrix[:, 0:8] = 0.0
        matrix[0:4, 0:4] = 0.5 * np.eye(4)
        matrix[4:8, 0:4] = 0.5 * np.eye(4)
    else:
        matrix[:, 4:8] = 0.0
    matrix[0:4, 4:8] = np.eye(4)
    matrix[4:8, 4:8] = -np.eye(4)
    if feature_transform == "previous_realized_command_delta":
        matrix[:, 16:20] = 0.0
        matrix[12:16, 16:20] = np.eye(4)
        matrix[16:20, 16:20] = -np.eye(4)
    return Pipeline([
        (
            feature_transform,
            FunctionTransformer(
                np.dot,
                kw_args={"b": matrix},
                validate=True,
            ),
        ),
        ("standardize", StandardScaler()),
    ])


def gpr_optimizer_global(objective, initial_theta, bounds):
    maxiter = max(1, int(GPR_OPTIMIZER_MAXITER))
    result = minimize(
        objective,
        initial_theta,
        bounds=bounds,
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": maxiter,
            "maxfun": max(2 * maxiter, maxiter + 20),
            "ftol": 1e-7,
        },
    )
    return result.x, result.fun


def parse_span_steps(span_steps_arg):
    if isinstance(span_steps_arg, (list, tuple)):
        values = span_steps_arg
    else:
        values = str(span_steps_arg).split(",")

    span_steps = []
    for value in values:
        step = int(str(value).strip())
        if step <= 0:
            raise ValueError(f"Invalid span step: {step}. Span steps must be positive integers.")
        if step not in span_steps:
            span_steps.append(step)

    if not span_steps:
        raise ValueError("At least one span step must be provided.")
    return sorted(span_steps)


def parse_kernel_mode(kernel_mode_arg):
    kernel_mode = str(kernel_mode_arg).strip().lower()
    valid_modes = {"auto", "ard", "shared"}
    if kernel_mode not in valid_modes:
        raise ValueError(f"Invalid kernel mode: {kernel_mode_arg}. Expected one of {sorted(valid_modes)}.")
    return kernel_mode


def parse_estimator_family(estimator_family_arg):
    estimator_family = str(estimator_family_arg).strip().lower()
    aliases = {
        "gpr": GPR_MODEL_FAMILY,
        "gaussian_process": GPR_MODEL_FAMILY,
        "hybrid": HYBRID_MODEL_FAMILY,
        "axiswise_hybrid": HYBRID_MODEL_FAMILY,
        HYBRID_MODEL_FAMILY: HYBRID_MODEL_FAMILY,
    }
    if estimator_family not in aliases:
        raise ValueError(
            f"Invalid estimator family: {estimator_family_arg}. "
            "Expected gpr or hybrid."
        )
    return aliases[estimator_family]


def parse_error_thresholds(error_thresholds_arg):
    if error_thresholds_arg is None:
        return []

    if isinstance(error_thresholds_arg, (list, tuple)):
        values = error_thresholds_arg
    else:
        values = str(error_thresholds_arg).split(",")

    thresholds = []
    for value in values:
        threshold = float(str(value).strip())
        if threshold < 0:
            raise ValueError(f"Invalid error threshold: {threshold}. Thresholds must be non-negative.")
        if threshold not in thresholds:
            thresholds.append(threshold)
    return sorted(thresholds)


def parse_example_selection_mode(selection_mode_arg):
    selection_mode = str(selection_mode_arg).strip().lower()
    valid_modes = {"best", "worst", "random"}
    if selection_mode not in valid_modes:
        raise ValueError(
            f"Invalid example selection mode: {selection_mode_arg}. Expected one of {sorted(valid_modes)}."
        )
    return selection_mode


def parse_split_mode(split_mode_arg):
    split_mode = str(split_mode_arg).strip().lower()
    valid_modes = {"chronological", "random"}
    if split_mode not in valid_modes:
        raise ValueError(f"Invalid split mode: {split_mode_arg}. Expected one of {sorted(valid_modes)}.")
    return split_mode


def parse_subsample_mode(subsample_mode_arg):
    subsample_mode = str(subsample_mode_arg).strip().lower()
    valid_modes = {"diverse", "uniform"}
    if subsample_mode not in valid_modes:
        raise ValueError(
            f"Invalid subsample mode: {subsample_mode_arg}. Expected one of {sorted(valid_modes)}."
        )
    return subsample_mode


def has_direction_reversal(command_window, reversal_eps):
    if len(command_window) < 3:
        return False

    step_increments = np.diff(command_window, axis=0)
    has_positive = np.any(step_increments > reversal_eps, axis=0)
    has_negative = np.any(step_increments < -reversal_eps, axis=0)
    return bool(np.any(has_positive & has_negative))


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def maxae(y_true, y_pred):
    return float(np.max(np.abs(y_true - y_pred)))


def medianae(y_true, y_pred):
    return float(np.median(np.abs(y_true - y_pred)))


def p90ae(y_true, y_pred):
    return float(np.percentile(np.abs(y_true - y_pred), 90))


def normalized_scale(y_true):
    y_true = np.asarray(y_true, dtype=float)
    scale = float(np.max(y_true) - np.min(y_true))
    if scale < 1e-12:
        scale = float(np.std(y_true))
    if scale < 1e-12:
        scale = 1.0
    return scale


def normalized_scales_per_axis(y_true):
    y_true = np.asarray(y_true, dtype=float)
    if y_true.ndim == 1:
        return np.asarray([normalized_scale(y_true)], dtype=float)
    return np.asarray([normalized_scale(y_true[:, axis]) for axis in range(y_true.shape[1])], dtype=float)


def nmae(y_true, y_pred):
    return float(mae(y_true, y_pred) / normalized_scale(y_true))


def nrmse(y_true, y_pred):
    return float(rmse(y_true, y_pred) / normalized_scale(y_true))


def axis_balanced_nmae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    scales = normalized_scales_per_axis(y_true)
    normalized_abs_error = np.abs(y_true - y_pred) / scales
    return float(np.mean(normalized_abs_error))


def axis_balanced_nrmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    scales = normalized_scales_per_axis(y_true)
    normalized_sq_error = ((y_true - y_pred) / scales) ** 2
    return float(np.sqrt(np.mean(normalized_sq_error)))


def r2(y_true, y_pred):
    sse = float(np.sum((y_true - y_pred) ** 2))
    sst = float(np.sum((y_true - np.mean(y_true, axis=0)) ** 2))
    if sst < 1e-12:
        return 1.0
    return 1.0 - sse / sst


def coverage_rate(y_true, y_pred, y_std, sigma_level):
    if y_std is None:
        return None
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_std = np.asarray(y_std, dtype=float)
    within = np.abs(y_true - y_pred) <= sigma_level * y_std
    return float(np.mean(within))


def threshold_hit_rate(y_true, y_pred, threshold):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    threshold = float(threshold)
    if threshold < 0:
        raise ValueError(f"threshold must be non-negative, got {threshold}.")
    within = np.abs(y_true - y_pred) <= threshold
    return float(np.mean(within))


def compute_std_calibration_scale(y_true, y_pred, y_std, min_std=1e-9):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_std = np.asarray(y_std, dtype=float)
    y_std_safe = np.maximum(y_std, min_std)
    normalized_residual = (y_true - y_pred) / y_std_safe
    scale = np.sqrt(np.mean(normalized_residual ** 2, axis=0))
    return np.maximum(scale, 1.0)


def apply_std_calibration(y_std, scale_factors):
    y_std = np.asarray(y_std, dtype=float)
    scale_factors = np.asarray(scale_factors, dtype=float)
    return y_std * scale_factors


def make_metric_block(y_true, y_pred, y_std=None, error_thresholds=None):
    error_thresholds = [] if error_thresholds is None else list(error_thresholds)
    per_axis = []
    for axis in range(y_true.shape[1]):
        axis_std = None if y_std is None else y_std[:, axis]
        metric_row = {
            "axis": axis + 1,
            "mae": mae(y_true[:, axis], y_pred[:, axis]),
            "rmse": rmse(y_true[:, axis], y_pred[:, axis]),
            "maxae": maxae(y_true[:, axis], y_pred[:, axis]),
            "medianae": medianae(y_true[:, axis], y_pred[:, axis]),
            "p90ae": p90ae(y_true[:, axis], y_pred[:, axis]),
            "nmae": nmae(y_true[:, axis], y_pred[:, axis]),
            "nrmse": nrmse(y_true[:, axis], y_pred[:, axis]),
            "r2": r2(y_true[:, axis], y_pred[:, axis]),
        }
        for error_threshold in error_thresholds:
            metric_row[f"within_{float(error_threshold):g}"] = threshold_hit_rate(
                y_true[:, axis],
                y_pred[:, axis],
                error_threshold,
            )
        if axis_std is not None:
            metric_row["coverage_1sigma"] = coverage_rate(y_true[:, axis], y_pred[:, axis], axis_std, 1.0)
            metric_row["coverage_2sigma"] = coverage_rate(y_true[:, axis], y_pred[:, axis], axis_std, 2.0)
        per_axis.append(metric_row)

    overall = {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "maxae": maxae(y_true, y_pred),
        "medianae": medianae(y_true, y_pred),
        "p90ae": p90ae(y_true, y_pred),
        "nmae": nmae(y_true, y_pred),
        "nrmse": nrmse(y_true, y_pred),
        "axis_balanced_nmae": axis_balanced_nmae(y_true, y_pred),
        "axis_balanced_nrmse": axis_balanced_nrmse(y_true, y_pred),
        "r2": r2(y_true, y_pred),
    }
    for error_threshold in error_thresholds:
        overall[f"within_{float(error_threshold):g}"] = threshold_hit_rate(y_true, y_pred, error_threshold)
    if y_std is not None:
        overall["coverage_1sigma"] = coverage_rate(y_true, y_pred, y_std, 1.0)
        overall["coverage_2sigma"] = coverage_rate(y_true, y_pred, y_std, 2.0)

    return {
        "overall": overall,
        "per_axis": per_axis,
    }


def split_samples_train_val_test(
    samples,
    train_ratio,
    val_ratio,
    split_mode="chronological",
    seed=42,
    group_by_session=False,
    strict_session_split=False,
):
    total = len(samples)
    if total < 3:
        raise ValueError("At least 3 samples are required for a train/val/test split.")
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}.")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be between 0 (inclusive) and 1, got {val_ratio}.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError(
            f"train_ratio + val_ratio must be less than 1, got {train_ratio + val_ratio}."
        )

    split_mode = parse_split_mode(split_mode)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))

    if val_ratio == 0.0:
        train_end = max(1, min(total - 1, train_end))
        val_end = train_end
    else:
        train_end = max(1, min(total - 2, train_end))
        val_end = max(train_end + 1, min(total - 1, val_end))

    session_ids = [sample.get("session_id") for sample in samples]
    if group_by_session:
        if any(session_id in (None, "") for session_id in session_ids):
            raise ValueError("Session-grouped splitting requires session_id on every sample.")
        groups = []
        group_lookup = {}
        for sample in samples:
            session_id = sample["session_id"]
            if session_id not in group_lookup:
                group_lookup[session_id] = []
                groups.append(group_lookup[session_id])
            group_lookup[session_id].append(sample)
        if split_mode == "random":
            rng = np.random.default_rng(seed)
            rng.shuffle(groups)
        if len(groups) == 2:
            if strict_session_split:
                if val_ratio > 0.0:
                    raise ValueError(
                        "Strict whole-session train/validation/test splitting needs at "
                        "least three independent sessions when val_ratio > 0. Use "
                        "--val-ratio 0 with two sessions, or collect a third session."
                    )
                return list(groups[0]), [], list(groups[1])
            # Hold out one complete session for the final test set. Split the
            # remaining session internally for train/validation so a two-session
            # experiment remains usable without cross-session leakage.
            train_samples, val_samples, _ = split_samples_train_val_test(
                groups[0],
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                split_mode="chronological",
                seed=seed,
                group_by_session=False,
                strict_session_split=False,
            )
            return train_samples, val_samples, list(groups[1])
        if len(groups) < 2:
            raise ValueError("At least two sessions are required for grouped splitting.")
        if val_ratio == 0.0:
            group_train_end = max(
                1, min(len(groups) - 1, int(len(groups) * train_ratio))
            )
            group_val_end = group_train_end
        else:
            group_train_end = max(
                1, min(len(groups) - 2, int(len(groups) * train_ratio))
            )
            group_val_end = max(
                group_train_end + 1,
                min(len(groups) - 1, int(len(groups) * (train_ratio + val_ratio))),
            )
        train_samples = [sample for group in groups[:group_train_end] for sample in group]
        val_samples = [sample for group in groups[group_train_end:group_val_end] for sample in group]
        test_samples = [sample for group in groups[group_val_end:] for sample in group]
        return train_samples, val_samples, test_samples

    if split_mode == "chronological":
        ordered_samples = list(samples)
    else:
        rng = np.random.default_rng(seed)
        shuffled_indices = rng.permutation(total)
        ordered_samples = [samples[index] for index in shuffled_indices]

    train_samples = ordered_samples[:train_end]
    val_samples = ordered_samples[train_end:val_end]
    test_samples = ordered_samples[val_end:]

    if (
        not train_samples
        or not test_samples
        or (val_ratio > 0.0 and not val_samples)
    ):
        raise ValueError(
            "The requested split produced an empty subset. "
            "Please adjust train_ratio/val_ratio or provide more samples."
        )

    return train_samples, val_samples, test_samples


def build_feature_vector(
    q_act_current,
    q_act_prev,
    du_k,
    du_prev,
    q_act_prev_prev=None,
    du_prev_prev=None,
    tracking_error=None,
    reversal_mask=None,
    model_format_version=MODEL_FORMAT_VERSION,
):
    if int(model_format_version) == 8:
        return np.concatenate([q_act_current, q_act_prev, du_k, du_prev])
    if int(model_format_version) != 9:
        raise ValueError(
            f"Unsupported model format v{model_format_version}; expected v8 or v9."
        )
    if any(
        value is None
        for value in (
            q_act_prev_prev,
            du_prev_prev,
            tracking_error,
            reversal_mask,
        )
    ):
        raise ValueError("Format-v9 samples require two-step history and regime features.")
    return np.concatenate([
        q_act_current,
        q_act_prev,
        q_act_prev_prev,
        du_k,
        du_prev,
        du_prev_prev,
        tracking_error,
        np.asarray(reversal_mask, dtype=float),
    ])


def make_sample(
    sample_k,
    time_k,
    q_act_current,
    q_act_prev,
    q_act_next,
    du_k,
    du_prev,
    realized_increment,
    delta_d,
    q_act_prev_prev=None,
    du_prev_prev=None,
    tracking_error=None,
    reversal_mask=None,
    model_format_version=MODEL_FORMAT_VERSION,
):
    return {
        "sample_k": sample_k,
        "time_k": time_k,
        "span_step": 1,
        "features": build_feature_vector(
            q_act_current,
            q_act_prev,
            du_k,
            du_prev,
            q_act_prev_prev=q_act_prev_prev,
            du_prev_prev=du_prev_prev,
            tracking_error=tracking_error,
            reversal_mask=reversal_mask,
            model_format_version=model_format_version,
        ),
        "target_delta_d": delta_d,
        "q_act_current": q_act_current,
        "q_act_prev": q_act_prev,
        "q_act_next": q_act_next,
        "du_k": du_k,
        "du_prev": du_prev,
        "du_prev_prev": du_prev_prev,
        "tracking_error": tracking_error,
        "reversal_mask": reversal_mask,
        "realized_increment": realized_increment,
    }


def make_multistep_sample(start_idx, end_idx, time_k, span_step, q_act_current, q_act_prev, q_act_next, du_k, du_prev, realized_increment, delta_d):
    sample = make_sample(
        sample_k=start_idx,
        time_k=time_k,
        q_act_current=q_act_current,
        q_act_prev=q_act_prev,
        q_act_next=q_act_next,
        du_k=du_k,
        du_prev=du_prev,
        realized_increment=realized_increment,
        delta_d=delta_d,
        q_act_prev_prev=q_act_prev,
        du_prev_prev=np.zeros(AXIS_COUNT),
        tracking_error=np.zeros(AXIS_COUNT),
        reversal_mask=(du_k * du_prev < 0.0),
    )
    sample["span_step"] = span_step
    sample["sample_end_k"] = end_idx
    return sample


def format_duration(seconds):
    seconds = int(round(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def render_progress_bar(completed, total, width=24):
    if total <= 0:
        return "[" + ("-" * width) + "]"
    filled = int(width * completed / total)
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def estimate_training_progress(completed_axes, total_axes, current_axis_elapsed, completed_axis_durations):
    if total_axes <= 0:
        return 0.0, None

    if completed_axis_durations:
        avg_axis_duration = float(np.mean(completed_axis_durations))
        axis_fraction = min(current_axis_elapsed / max(avg_axis_duration, 1e-9), 0.99)
        overall_fraction = min((completed_axes + axis_fraction) / total_axes, 0.99)
        return overall_fraction * 100.0, axis_fraction * 100.0

    overall_fraction = completed_axes / total_axes
    return overall_fraction * 100.0, None


def fit_estimator_with_heartbeat(
    estimator,
    x_train_scaled,
    y_train_axis,
    axis_label,
    heartbeat_seconds,
    completed_axes,
    total_axes,
    completed_axis_durations,
):
    result = {}
    error = {}

    def run_fit():
        try:
            result["estimator"] = estimator.fit(x_train_scaled, y_train_axis)
        except Exception as exc:
            error["exception"] = exc

    worker = threading.Thread(target=run_fit, daemon=True)
    worker.start()

    axis_start = time.perf_counter()
    next_heartbeat = heartbeat_seconds
    while worker.is_alive():
        worker.join(timeout=heartbeat_seconds)
        if worker.is_alive():
            elapsed = time.perf_counter() - axis_start
            overall_pct, axis_pct = estimate_training_progress(
                completed_axes,
                total_axes,
                elapsed,
                completed_axis_durations,
            )
            if axis_pct is None:
                progress_text = f"overall progress >= {overall_pct:.1f}%"
            else:
                progress_text = f"estimated overall {overall_pct:.1f}%, current axis {axis_pct:.1f}%"
            print(
                f"  {axis_label} still training... elapsed {format_duration(elapsed)} ({progress_text})",
                flush=True,
            )
            next_heartbeat += heartbeat_seconds

    if "exception" in error:
        raise error["exception"]

    return result["estimator"], time.perf_counter() - axis_start


def _validate_event_rows(
    rows,
    fieldnames,
    max_ndi_frame_age_s=DEFAULT_MAX_NDI_FRAME_AGE_S,
    command_timeout_s=DEFAULT_COMMAND_TIMEOUT_S,
):
    missing = EVENT_CSV_FIELDS.difference(fieldnames)
    if missing:
        raise ValueError(f"Schema-v5 event CSV is missing fields: {sorted(missing)}")
    if len(rows) < 4:
        raise ValueError("At least four command-event boundaries are required.")
    if any(int(row["SchemaVersion"]) != DATA_SCHEMA_VERSION for row in rows):
        raise ValueError("Only command-event data schema v5 is accepted.")
    if any(row["SampleMode"] != SAMPLE_MODE for row in rows):
        raise ValueError(f"Every row must use SampleMode={SAMPLE_MODE!r}.")

    session_ids = {str(row.get("SessionId", "")).strip() for row in rows}
    calibration_versions = {str(row.get("CalibrationVersion", "")).strip() for row in rows}
    if "" in session_ids or len(session_ids) != 1:
        raise ValueError("One CSV must contain exactly one non-empty SessionId.")
    if "" in calibration_versions or len(calibration_versions) != 1:
        raise ValueError("One CSV must contain exactly one non-empty CalibrationVersion.")

    def canonical_condition(row):
        def numeric(field):
            value = float(row[field])
            return "nan" if not np.isfinite(value) else f"{value:.9g}"

        return (
            numeric("SpeedSetting"),
            numeric("AccelerationSetting"),
            str(row["LoadCondition"]).strip(),
        )

    condition_signature = canonical_condition(rows[0])
    if any(canonical_condition(row) != condition_signature for row in rows[1:]):
        raise ValueError(
            "Speed, acceleration, and load must be constant within a session."
        )

    boundary_index = np.asarray([int(row["BoundaryIndex"]) for row in rows], dtype=int)
    previous_command_id = np.asarray(
        [int(row["PreviousCommandId"]) for row in rows], dtype=int
    )
    expected_previous = boundary_index - 1
    expected_previous[0] = -1
    if boundary_index[0] != 0 or np.any(np.diff(boundary_index) != 1):
        raise ValueError("BoundaryIndex must start at zero and increase by one.")
    if not np.array_equal(previous_command_id, expected_previous):
        raise ValueError("PreviousCommandId does not match BoundaryIndex.")

    validity_code = np.asarray([int(row["MeasurementValid"]) for row in rows])
    if np.any((validity_code != 0) & (validity_code != 1)):
        raise ValueError("MeasurementValid must be either 0 or 1.")
    row_valid = validity_code.astype(bool)
    invalid_reason = np.asarray(
        [row["InvalidReason"].strip() for row in rows], dtype=object
    )
    if np.any(~row_valid & (invalid_reason == "")):
        raise ValueError("Every invalid boundary must include InvalidReason.")
    # Acquisition-completeness mode may begin before NDI becomes visible.
    # Such a B0 remains an audited invalid row and is excluded below together
    # with every sample whose required history touches it.

    frame_id = np.asarray([int(row["NdiFrameId"]) for row in rows], dtype=int)
    device_time = np.asarray(
        [float(row["NdiDeviceTimestamp"]) for row in rows], dtype=float
    )
    receive_time = np.asarray(
        [float(row["NdiReceiveMonoTime"]) for row in rows], dtype=float
    )
    record_time = np.asarray(
        [float(row["BoundaryRecordMonoTime"]) for row in rows], dtype=float
    )
    send_time = np.asarray(
        [float(row["CommandSendMonoTime"]) for row in rows], dtype=float
    )
    done_time = np.asarray(
        [float(row["CommandDoneMonoTime"]) for row in rows], dtype=float
    )
    settle_end = np.asarray(
        [float(row["SettleEndMonoTime"]) for row in rows], dtype=float
    )
    frame_at_done = np.asarray(
        [int(row["NdiFrameIdAtDone"]) for row in rows], dtype=int
    )

    if np.any(~np.isfinite(record_time)) or np.any(np.diff(record_time) <= 0.0):
        raise ValueError("BoundaryRecordMonoTime must be finite and strictly increasing.")
    if (
        np.isfinite(send_time[0])
        or np.isfinite(done_time[0])
        or np.isfinite(settle_end[0])
        or frame_at_done[0] >= 0
    ):
        raise ValueError("The initial boundary cannot reference a preceding command.")
    if np.any(row_valid & (
        (frame_id < 0)
        | ~np.isfinite(device_time)
        | ~np.isfinite(receive_time)
    )):
        raise ValueError("A valid boundary is missing auditable NDI metadata.")
    frame_age = record_time - receive_time
    if np.any(row_valid & (
        (frame_age < -1e-3) | (frame_age > float(max_ndi_frame_age_s))
    )):
        raise ValueError("A valid NDI frame exceeds the configured freshness limit.")

    valid_indices = np.flatnonzero(row_valid)
    if len(valid_indices) >= 2:
        if np.any(np.diff(frame_id[valid_indices]) <= 0):
            raise ValueError("Valid NDI frame IDs must be strictly increasing.")
        if np.any(np.diff(device_time[valid_indices]) < 0.0):
            raise ValueError("Valid NDI device timestamps must be nondecreasing.")
        if np.any(np.diff(receive_time[valid_indices]) <= 0.0):
            raise ValueError("Valid NDI receive times must be strictly increasing.")

    if np.any(~np.isfinite(send_time[1:])):
        raise ValueError("Every non-initial boundary must reference a command send time.")
    if np.any(row_valid[1:] & ~np.isfinite(done_time[1:])):
        raise ValueError("A valid boundary is missing command completion time.")
    completed = np.isfinite(done_time[1:])
    incomplete_rows = np.flatnonzero(~completed) + 1
    if len(incomplete_rows) and (
        len(incomplete_rows) != 1
        or incomplete_rows[0] != len(rows) - 1
        or row_valid[incomplete_rows[0]]
        or invalid_reason[incomplete_rows[0]] != "command_completion_timeout"
    ):
        raise ValueError("Only a terminal command-completion timeout may lack DONE.")
    if np.any(completed & (done_time[1:] <= send_time[1:])):
        raise ValueError("Command completion must occur after command send.")
    if np.any(completed & ~np.isfinite(settle_end[1:])):
        raise ValueError("Every completed command requires a settling-end time.")
    if np.any(completed & (settle_end[1:] < done_time[1:])):
        raise ValueError("Settling cannot end before command completion.")
    if np.any(completed & (record_time[1:] < done_time[1:])):
        raise ValueError("A boundary cannot be recorded before command completion.")
    if np.any(row_valid[1:] & (receive_time[1:] < settle_end[1:])):
        raise ValueError("A valid NDI frame was received before settling ended.")
    if np.any(row_valid[1:] & (frame_id[1:] <= frame_at_done[1:])):
        raise ValueError("A valid boundary frame is not newer than the DONE frame.")
    duration = done_time[1:] - send_time[1:]
    if np.any(completed & (duration > float(command_timeout_s))):
        raise ValueError("A command duration exceeds the configured timeout.")

    return {
        "row_valid": row_valid,
        "invalid_reason": invalid_reason,
        "record_time": record_time,
        "session_id": next(iter(session_ids)),
        "calibration_version": next(iter(calibration_versions)),
        "condition_signature": condition_signature,
    }


def prepared_sample_fields():
    """Column contract for complete, already validated format-v9 event samples."""
    return (
        ["PreparedSampleSchemaVersion", "ModelFormatVersion", "CalibrationVersion",
         "SpeedSetting", "AccelerationSetting", "LoadCondition", "SourcePoolSize",
         "SourcePoolIndex", "SelectionMode"]
        + ["session_id", "source_file", "sample_k", "sample_end_k", "span_step", "time_k"]
        + [f"feature_{axis + 1}" for axis in range(32)]
        + [f"{group}_{axis + 1}" for group in
           ("q_act_current", "q_act_prev", "du_k", "du_prev", "realized_increment",
            "target_delta_d", "q_act_next") for axis in range(AXIS_COUNT)]
    )


def build_prepared_samples(rows, fieldnames, csv_path, model_format_version=9,
                           reversal_eps=1e-4, audit=None):
    """Read independent event rows without creating windows between selected events."""
    if int(model_format_version) != 9 or list(fieldnames) != prepared_sample_fields():
        raise ValueError("Prepared samples require the ordered 75-column format-v9 schema.")
    if not rows:
        raise ValueError("Prepared event CSV is empty.")
    samples, keys, pool_indices = [], set(), []
    signatures = set()
    for line, row in enumerate(rows, start=2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed prepared event row {line}.")
        if int(row["PreparedSampleSchemaVersion"]) != 1 or int(row["ModelFormatVersion"]) != 9:
            raise ValueError(f"Unsupported prepared/model schema on row {line}.")
        session = row["session_id"].strip()
        source_file = row["source_file"].strip()
        calibration = row["CalibrationVersion"].strip()
        condition = tuple(row[key].strip() for key in
                          ("SpeedSetting", "AccelerationSetting", "LoadCondition"))
        pool_size, pool_index = int(row["SourcePoolSize"]), int(row["SourcePoolIndex"])
        mode = row["SelectionMode"].strip()
        if not all((session, source_file, calibration, *condition)) or mode != "uniform":
            raise ValueError(f"Missing identity/condition or unsupported selection on row {line}.")
        if not 0 <= pool_index < pool_size:
            raise ValueError(f"Invalid source-pool index on row {line}.")
        signatures.add((session, calibration, condition, pool_size, mode))
        pool_indices.append(pool_index)
        start, end, span = (int(row[key]) for key in ("sample_k", "sample_end_k", "span_step"))
        key = (session, start, end)
        if start < 2 or end != start + 1 or span != 1 or key in keys:
            raise ValueError(f"Invalid or duplicate single-event identity on row {line}.")
        keys.add(key)
        features = np.asarray([float(row[f"feature_{axis + 1}"]) for axis in range(32)])
        vectors = {group: np.asarray([float(row[f"{group}_{axis + 1}"])
                                     for axis in range(AXIS_COUNT)])
                   for group in ("q_act_current", "q_act_prev", "du_k", "du_prev",
                                 "realized_increment", "target_delta_d", "q_act_next")}
        time_k = float(row["time_k"])
        if not np.isfinite(np.concatenate([features, *vectors.values(), [time_k]])).all():
            raise ValueError(f"Nonfinite prepared features/labels on row {line}.")
        for group, offset in (("q_act_current", 0), ("q_act_prev", 4),
                              ("du_k", 12), ("du_prev", 16)):
            if not np.array_equal(features[offset:offset + 4], vectors[group]):
                raise ValueError(f"Prepared feature order differs from {group} on row {line}.")
        realized = vectors["q_act_next"] - vectors["q_act_current"]
        if (not np.allclose(vectors["realized_increment"], realized, rtol=1e-12, atol=1e-12)
                or not np.allclose(vectors["target_delta_d"], vectors["du_k"] - realized,
                                   rtol=1e-12, atol=1e-12)):
            raise ValueError(f"Prepared displacement/label identity fails on row {line}.")
        reversal = ((np.abs(vectors["du_k"]) > reversal_eps)
                    & (np.abs(vectors["du_prev"]) > reversal_eps)
                    & (vectors["du_k"] * vectors["du_prev"] < 0.0)).astype(float)
        if not np.array_equal(features[28:32], reversal):
            raise ValueError(f"Prepared reversal features disagree on row {line}.")
        sample = dict(sample_k=start, sample_end_k=end, span_step=span, time_k=time_k,
                      session_id=session, source_file=source_file, features=features,
                      calibration_version=calibration, condition_signature=condition,
                      q_act_prev_prev=features[8:12].copy(), du_prev_prev=features[20:24].copy(),
                      tracking_error=features[24:28].copy(), reversal_mask=features[28:32].copy(),
                      source_pool_size=pool_size, source_pool_index=pool_index, selection_mode=mode,
                      **vectors)
        samples.append(sample)
    if len(signatures) != 1:
        raise ValueError("A prepared CSV must contain one session/calibration/condition/selection.")
    session, calibration, condition, pool_size, mode = next(iter(signatures))
    if len(samples) > pool_size or not np.array_equal(
            pool_indices, np.linspace(0, pool_size - 1, len(samples), dtype=int)):
        raise ValueError("Prepared rows do not match the declared ordered uniform source-pool selection.")
    magnitudes = np.max(np.abs(np.asarray([sample["du_k"] for sample in samples])), axis=1)
    session_audit = dict(source_file=Path(csv_path).name, source_path=str(Path(csv_path).resolve()),
                         session_id=session, calibration_version=calibration,
                         condition_signature=list(condition), input_format="prepared_event_v1",
                         boundary_rows=0, prepared_event_rows=len(samples), candidate_samples=len(samples),
                         accepted_samples=len(samples), model_format_version=9,
                         source_pool_size=pool_size, source_pool_indices=pool_indices,
                         selection_mode=mode, event_role_counts={"prepared_event": len(samples)},
                         command_step_band_counts={
                             "small_le_0.6mm": int(np.count_nonzero(magnitudes <= 0.6)),
                             "medium_0.6_to_1.2mm": int(np.count_nonzero((magnitudes > 0.6) & (magnitudes <= 1.2))),
                             "large_gt_1.2mm": int(np.count_nonzero(magnitudes > 1.2))})
    if audit is not None:
        audit.clear()
        audit.update(session_audit)
    return samples


def build_samples(
    csv_path,
    step_limit=2.0,
    motion_mismatch_limit=DEFAULT_MOTION_MISMATCH_LIMIT_MM,
    span_steps=None,
    filter_reversals=False,
    reversal_eps=1e-4,
    ndi_edge_guard=2,
    model_format_version=MODEL_FORMAT_VERSION,
    audit=None,
):
    span_steps = [1] if span_steps is None else parse_span_steps(span_steps)
    if span_steps != [1]:
        raise ValueError("Schema-v5 command-event models only support --span-steps 1.")
    if filter_reversals:
        raise ValueError(
            "Reversal filtering is incompatible with the runtime model; "
            "reversals must remain in the training data."
        )

    csv_path = Path(csv_path)
    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        if "PreparedSampleSchemaVersion" in (reader.fieldnames or []):
            return build_prepared_samples(rows, reader.fieldnames, csv_path,
                                          model_format_version, reversal_eps, audit)
        metadata = _validate_event_rows(rows, set(reader.fieldnames or []))

    model_format_version = int(model_format_version)
    feature_order_for_model_format(model_format_version)
    ndi_edge_guard = max(int(ndi_edge_guard), 0)
    motion_mismatch_limit = max(float(motion_mismatch_limit), 0.0)

    q_m = np.asarray([
        [float(row[f"Act_q{axis + 1}"]) for axis in range(AXIS_COUNT)]
        for row in rows
    ], dtype=float)
    q_c = np.asarray([
        [float(row[name]) for name in ("X1", "Y1", "X2", "Y2")]
        for row in rows
    ], dtype=float)
    declared_valid = metadata["row_valid"].copy()
    finite_pose = np.all(np.isfinite(q_m), axis=1) & np.all(np.isfinite(q_c), axis=1)
    row_valid = declared_valid & finite_pose
    event_role = np.asarray([
        str(row.get("EventRole", "sweep") or "sweep").strip().lower()
        for row in rows
    ], dtype=object)
    try:
        segment_id = np.asarray([
            int(row.get("SegmentId", 0) or 0) for row in rows
        ], dtype=int)
    except ValueError as exc:
        raise ValueError("SegmentId must be an integer when present.") from exc
    trainable_row = row_valid & (event_role == "sweep")
    guarded_row_valid = trainable_row.copy()
    if ndi_edge_guard > 0:
        for invalid_index in np.flatnonzero(~trainable_row):
            start = max(0, int(invalid_index) - ndi_edge_guard)
            stop = min(
                len(guarded_row_valid), int(invalid_index) + ndi_edge_guard + 1
            )
            guarded_row_valid[start:stop] = False

    command = q_c[1:] - q_c[:-1]
    finite_command = np.all(np.isfinite(command), axis=1)
    within_step_limit = np.ones(len(command), dtype=bool)
    if step_limit > 0 and len(command):
        finite_rows = np.flatnonzero(finite_command)
        within_step_limit[finite_rows] = (
            np.max(np.abs(command[finite_rows]), axis=1) <= float(step_limit)
        )
    command_valid = finite_command & within_step_limit
    realized = q_m[1:] - q_m[:-1]
    residual = command - realized
    finite_realized = np.all(np.isfinite(realized), axis=1)
    finite_motion_pair = finite_command & finite_realized
    motion_mismatch = np.full(len(command), np.nan, dtype=float)
    motion_mismatch[finite_motion_pair] = np.max(
        np.abs(realized[finite_motion_pair] - command[finite_motion_pair]),
        axis=1,
    )
    within_motion_mismatch = finite_motion_pair.copy()
    if motion_mismatch_limit > 0.0:
        within_motion_mismatch[finite_motion_pair] = (
            motion_mismatch[finite_motion_pair] <= motion_mismatch_limit
        )

    samples = []
    skipped_invalid_boundary = 0
    skipped_non_sweep_boundary = 0
    skipped_segment_boundary = 0
    skipped_ndi_edge_guard = 0
    skipped_nonfinite_command = 0
    skipped_step_limit = 0
    skipped_motion_mismatch = 0
    history_depth = 1 if model_format_version == 8 else 2
    for index in range(history_depth, len(rows) - 1):
        boundary_slice = slice(index - history_depth, index + 2)
        if not np.all(row_valid[boundary_slice]):
            skipped_invalid_boundary += 1
            continue
        if not np.all(event_role[boundary_slice] == "sweep"):
            skipped_non_sweep_boundary += 1
            continue
        if np.unique(segment_id[boundary_slice]).size != 1:
            skipped_segment_boundary += 1
            continue
        if not np.all(guarded_row_valid[boundary_slice]):
            skipped_ndi_edge_guard += 1
            continue
        command_indices = range(index - history_depth, index + 1)
        if not all(finite_command[item] for item in command_indices):
            skipped_nonfinite_command += 1
            continue
        if not all(within_step_limit[item] for item in command_indices):
            skipped_step_limit += 1
            continue
        if (
            motion_mismatch_limit > 0.0
            and not all(within_motion_mismatch[item] for item in command_indices)
        ):
            skipped_motion_mismatch += 1
            continue
        reversal_mask = (
            (np.abs(command[index]) > float(reversal_eps))
            & (np.abs(command[index - 1]) > float(reversal_eps))
            & (command[index] * command[index - 1] < 0.0)
        )
        sample = make_sample(
            sample_k=int(rows[index]["BoundaryIndex"]),
            time_k=metadata["record_time"][index],
            q_act_current=q_m[index],
            q_act_prev=q_m[index - 1],
            q_act_next=q_m[index + 1],
            du_k=command[index],
            du_prev=command[index - 1],
            realized_increment=realized[index],
            delta_d=residual[index],
            q_act_prev_prev=(q_m[index - 2] if model_format_version == 9 else None),
            du_prev_prev=(command[index - 2] if model_format_version == 9 else None),
            tracking_error=(q_c[index] - q_m[index] if model_format_version == 9 else None),
            reversal_mask=(reversal_mask if model_format_version == 9 else None),
            model_format_version=model_format_version,
        )
        sample["sample_end_k"] = int(rows[index + 1]["BoundaryIndex"])
        sample["session_id"] = metadata["session_id"]
        sample["calibration_version"] = metadata["calibration_version"]
        sample["condition_signature"] = metadata["condition_signature"]
        sample["source_file"] = csv_path.name
        samples.append(sample)

    reason_counts = {}
    for reason in metadata["invalid_reason"][~declared_valid]:
        key = str(reason).strip() or "unspecified"
        reason_counts[key] = reason_counts.get(key, 0) + 1
    accepted_step_magnitude = np.asarray([
        float(np.max(np.abs(sample["du_k"]))) for sample in samples
    ], dtype=float)
    finite_motion_mismatch = motion_mismatch[np.isfinite(motion_mismatch)]
    mismatch_exceeding = (
        finite_motion_mismatch > motion_mismatch_limit
        if motion_mismatch_limit > 0.0
        else np.zeros(len(finite_motion_mismatch), dtype=bool)
    )
    step_band_counts = {
        "small_le_0.6mm": int(np.count_nonzero(accepted_step_magnitude <= 0.6)),
        "medium_0.6_to_1.2mm": int(np.count_nonzero(
            (accepted_step_magnitude > 0.6) & (accepted_step_magnitude <= 1.2)
        )),
        "large_gt_1.2mm": int(np.count_nonzero(accepted_step_magnitude > 1.2)),
    }
    session_audit = {
        "source_file": csv_path.name,
        "source_path": str(csv_path.resolve()),
        "session_id": metadata["session_id"],
        "calibration_version": metadata["calibration_version"],
        "condition_signature": list(metadata["condition_signature"]),
        "boundary_rows": len(rows),
        "declared_invalid_boundaries": int(np.count_nonzero(~declared_valid)),
        "invalid_reason_counts": reason_counts,
        "nonfinite_pose_boundaries": int(np.count_nonzero(~finite_pose)),
        "effective_invalid_boundaries": int(np.count_nonzero(~row_valid)),
        "non_sweep_boundaries": int(np.count_nonzero(event_role != "sweep")),
        "segment_count": int(np.unique(segment_id).size),
        "event_role_counts": {
            str(role): int(np.count_nonzero(event_role == role))
            for role in np.unique(event_role)
        },
        "command_step_band_counts": step_band_counts,
        "model_format_version": model_format_version,
        "ndi_edge_guard": ndi_edge_guard,
        "motion_mismatch_limit_mm": motion_mismatch_limit,
        "finite_motion_transitions": int(len(finite_motion_mismatch)),
        "motion_mismatch_exceeding_transitions": int(np.count_nonzero(
            mismatch_exceeding
        )),
        "motion_mismatch_max_abs_mm": (
            float(np.max(finite_motion_mismatch))
            if len(finite_motion_mismatch) else None
        ),
        "motion_mismatch_p95_mm": (
            float(np.percentile(finite_motion_mismatch, 95.0))
            if len(finite_motion_mismatch) else None
        ),
        "candidate_samples": max(0, len(rows) - history_depth - 1),
        "skipped_invalid_boundary_samples": skipped_invalid_boundary,
        "skipped_non_sweep_boundary_samples": skipped_non_sweep_boundary,
        "skipped_segment_boundary_samples": skipped_segment_boundary,
        "skipped_ndi_edge_guard_samples": skipped_ndi_edge_guard,
        "skipped_nonfinite_command_samples": skipped_nonfinite_command,
        "skipped_step_limit_samples": skipped_step_limit,
        "skipped_motion_mismatch_samples": skipped_motion_mismatch,
        "accepted_samples": len(samples),
    }
    if audit is not None:
        audit.clear()
        audit.update(session_audit)
    return samples


def summarize_data_audits(session_audits):
    """Aggregate per-session skip statistics into a JSON-serializable summary."""
    numeric_fields = (
        "boundary_rows",
        "prepared_event_rows",
        "declared_invalid_boundaries",
        "nonfinite_pose_boundaries",
        "effective_invalid_boundaries",
        "non_sweep_boundaries",
        "candidate_samples",
        "skipped_invalid_boundary_samples",
        "skipped_non_sweep_boundary_samples",
        "skipped_segment_boundary_samples",
        "skipped_ndi_edge_guard_samples",
        "skipped_nonfinite_command_samples",
        "skipped_step_limit_samples",
        "skipped_motion_mismatch_samples",
        "finite_motion_transitions",
        "motion_mismatch_exceeding_transitions",
        "accepted_samples",
    )
    totals = {field: 0 for field in numeric_fields}
    reason_counts = {}
    role_counts = {}
    step_band_counts = {}
    for item in session_audits:
        for field in numeric_fields:
            totals[field] += int(item.get(field, 0))
        for reason, count in item.get("invalid_reason_counts", {}).items():
            reason_counts[reason] = reason_counts.get(reason, 0) + int(count)
        for role, count in item.get("event_role_counts", {}).items():
            role_counts[role] = role_counts.get(role, 0) + int(count)
        for band, count in item.get("command_step_band_counts", {}).items():
            step_band_counts[band] = step_band_counts.get(band, 0) + int(count)
    totals["invalid_reason_counts"] = reason_counts
    totals["event_role_counts"] = role_counts
    totals["command_step_band_counts"] = step_band_counts
    totals["sessions_read"] = len(session_audits)
    totals["sessions_without_samples"] = sum(
        int(item.get("accepted_samples", 0) == 0) for item in session_audits
    )
    return {"totals": totals, "sessions": list(session_audits)}


def print_data_audit(data_audit):
    totals = data_audit["totals"]
    skipped = (
        totals["skipped_invalid_boundary_samples"]
        + totals["skipped_non_sweep_boundary_samples"]
        + totals["skipped_segment_boundary_samples"]
        + totals["skipped_ndi_edge_guard_samples"]
        + totals["skipped_nonfinite_command_samples"]
        + totals["skipped_step_limit_samples"]
        + totals["skipped_motion_mismatch_samples"]
    )
    print("Input data audit:")
    if totals.get("prepared_event_rows", 0):
        print(f"  prepared event rows: {totals['prepared_event_rows']}")
    print(
        f"  boundaries: {totals['boundary_rows']}; "
        f"declared invalid: {totals['declared_invalid_boundaries']}; "
        f"non-finite pose: {totals['nonfinite_pose_boundaries']}"
    )
    print(
        f"  candidate / accepted / skipped samples: "
        f"{totals['candidate_samples']} / {totals['accepted_samples']} / {skipped}"
    )
    print(
        "  skipped near NDI invalid edges: "
        f"{totals['skipped_ndi_edge_guard_samples']}"
    )
    print(
        "  motion-mismatch transitions / skipped dependent samples: "
        f"{totals['motion_mismatch_exceeding_transitions']} / "
        f"{totals['skipped_motion_mismatch_samples']}"
    )
    print(
        "  non-sweep boundaries / role counts: "
        f"{totals['non_sweep_boundaries']} / {totals['event_role_counts']}"
    )
    print(f"  accepted command step bands: {totals['command_step_band_counts']}")
    print(f"  invalid reasons: {totals['invalid_reason_counts']}")


def build_samples_from_csvs(
    csv_paths,
    step_limit=2.0,
    motion_mismatch_limit=DEFAULT_MOTION_MISMATCH_LIMIT_MM,
    span_steps=None,
    filter_reversals=False,
    reversal_eps=1e-4,
    allow_mixed_calibration=False,
    ndi_edge_guard=2,
    model_format_version=MODEL_FORMAT_VERSION,
):
    """Merge multiple same-condition schema-v5 sessions into one dataset."""
    resolved_paths = [Path(path).resolve() for path in csv_paths]
    if not resolved_paths:
        raise ValueError("At least one schema-v5 event CSV is required.")
    if len(set(resolved_paths)) != len(resolved_paths):
        raise ValueError("The same input CSV was provided more than once.")

    merged = []
    seen_sessions = set()
    calibration_versions = set()
    condition_signatures = set()
    source_files = []
    session_audits = []
    for csv_path in resolved_paths:
        session_audit = {}
        session_samples = build_samples(
            csv_path,
            step_limit=step_limit,
            motion_mismatch_limit=motion_mismatch_limit,
            span_steps=span_steps,
            filter_reversals=filter_reversals,
            reversal_eps=reversal_eps,
            ndi_edge_guard=ndi_edge_guard,
            model_format_version=model_format_version,
            audit=session_audit,
        )
        session_audits.append(session_audit)
        session_id = session_audit["session_id"]
        if session_id in seen_sessions:
            raise ValueError("Each input CSV must contain one unique SessionId.")
        seen_sessions.add(session_id)
        calibration_versions.add(session_audit["calibration_version"])
        condition_signatures.add(tuple(session_audit["condition_signature"]))
        source_files.append(csv_path.name)
        merged.extend(session_samples)

    if not merged:
        raise ValueError(
            "No valid command-event samples remained after invalid-data filtering. "
            "Check MeasurementValid, pose values, and --step-limit."
        )
    calibration_versions = sorted(calibration_versions)
    if len(calibration_versions) != 1 and not allow_mixed_calibration:
        raise ValueError(
            "Cannot merge sessions with different calibration versions. "
            "Use the automatic four-session workflow only for an explicit "
            "cross-calibration generalization test."
        )
    if len(condition_signatures) != 1:
        raise ValueError(
            "Cannot merge sessions with different speed, acceleration, or load conditions."
        )
    data_audit = summarize_data_audits(session_audits)
    if len(calibration_versions) == 1:
        calibration_version = calibration_versions[0]
    else:
        digest_payload = "\n".join(calibration_versions).encode("utf-8")
        calibration_version = (
            "mixed:" + hashlib.sha256(digest_payload).hexdigest()[:16]
        )
    return merged, {
        "session_ids": sorted(seen_sessions),
        "source_files": source_files,
        "calibration_version": calibration_version,
        "calibration_versions": calibration_versions,
        "mixed_calibration": len(calibration_versions) > 1,
        "condition_signature": next(iter(condition_signatures)),
        "data_audit": data_audit,
    }


def reversal_sample_counts(samples, reversal_eps=1e-4):
    counts = np.zeros(AXIS_COUNT, dtype=int)
    for sample in samples:
        current = np.asarray(sample["du_k"], dtype=float)
        previous = np.asarray(sample["du_prev"], dtype=float)
        counts += (
            (np.abs(current) > reversal_eps)
            & (np.abs(previous) > reversal_eps)
            & (current * previous < 0.0)
        ).astype(int)
    return counts


def resolve_csv_path(csv_arg):
    if csv_arg is None or str(csv_arg).strip().lower() in {"", "latest"}:
        matches = []
        for base_dir in (Path.cwd(), SCRIPT_DIR, SCRIPT_DIR.parent):
            try:
                matches.extend(base_dir.glob("gpr_pose_data_event_v5_*.csv"))
            except OSError:
                continue
        matches = [path.resolve() for path in matches if path.is_file()]
        if matches:
            return max(matches, key=lambda path: path.stat().st_mtime)
        raise FileNotFoundError(
            "No gpr_pose_data_event_v5_*.csv file was found. Pass one with --csv."
        )

    candidate = Path(csv_arg).expanduser()
    if candidate.is_absolute() and candidate.is_file():
        return candidate.resolve()

    search_candidates = []
    for base_dir in (Path.cwd(), SCRIPT_DIR, SCRIPT_DIR.parent):
        resolved = (base_dir / candidate).resolve()
        if resolved not in search_candidates:
            search_candidates.append(resolved)

    for resolved in search_candidates:
        if resolved.is_file():
            return resolved

    exact_name_matches = []
    for base_dir in (Path.cwd(), SCRIPT_DIR, SCRIPT_DIR.parent):
        try:
            for match in base_dir.rglob(candidate.name):
                if match.is_file():
                    resolved = match.resolve()
                    if resolved not in exact_name_matches:
                        exact_name_matches.append(resolved)
        except OSError:
            continue

    if exact_name_matches:
        return exact_name_matches[0]

    checked = "\n".join(f"  - {path}" for path in search_candidates)
    raise FileNotFoundError(
        f"Input CSV not found: {csv_arg}\n"
        f"Checked these paths:\n{checked}\n"
        "Pass the correct file with --csv <gpr_pose_data_event_v5_...csv>."
    )


def resolve_csv_paths(csv_args):
    """Resolve one or more v5 event CSVs, supporting comma-separated input."""
    if isinstance(csv_args, (list, tuple)):
        raw_values = []
        for value in csv_args:
            raw_values.extend(str(value).split(","))
    else:
        raw_values = str(csv_args).split(",")
    raw_values = [value.strip() for value in raw_values if value.strip()]
    if not raw_values:
        raw_values = ["latest"]

    if len(raw_values) == 1 and raw_values[0].lower() == "latest":
        return [resolve_csv_path("latest")]
    if len(raw_values) == 1 and raw_values[0].lower() == "all":
        matches = []
        for base_dir in (Path.cwd(), SCRIPT_DIR, SCRIPT_DIR.parent):
            try:
                matches.extend(base_dir.glob("gpr_pose_data_event_v5_*.csv"))
            except OSError:
                continue
        matches = sorted({path.resolve() for path in matches if path.is_file()})
        if not matches:
            raise FileNotFoundError(
                "No gpr_pose_data_event_v5_*.csv files were found. Pass paths with --csv."
            )
        return matches

    resolved = []
    for value in raw_values:
        if any(char in value for char in "*?["):
            wildcard_matches = [
                Path(match).resolve()
                for match in glob.glob(value)
                if Path(match).is_file()
            ]
            if not wildcard_matches:
                raise FileNotFoundError(f"Input CSV pattern matched no files: {value}")
            for path in sorted(wildcard_matches):
                if path not in resolved:
                    resolved.append(path)
            continue
        path = resolve_csv_path(value)
        if path not in resolved:
            resolved.append(path)
    return resolved


def resolve_session_directory(session_dir_arg=None):
    """Resolve the directory that contains independent GPR session CSVs."""
    candidate = Path(session_dir_arg or (SCRIPT_DIR / "gpr_sessions")).expanduser()
    if not candidate.is_absolute():
        candidate = (SCRIPT_DIR / candidate).resolve()
    else:
        candidate = candidate.resolve()
    if not candidate.is_dir():
        raise FileNotFoundError(f"GPR session directory not found: {candidate}")
    return candidate


def split_session_files_by_size(
    session_dir_arg=None,
    train_file_count=2,
    test_file_count=2,
):
    """Use the largest CSVs for fitting and the smallest CSVs for held-out tests."""
    session_dir = resolve_session_directory(session_dir_arg)
    train_file_count = int(train_file_count)
    test_file_count = int(test_file_count)
    if train_file_count <= 0 or test_file_count <= 0:
        raise ValueError("train_file_count and test_file_count must both be positive.")

    paths = sorted(
        (
            path.resolve()
            for path in session_dir.glob("*.csv")
            if path.is_file()
        ),
        key=lambda path: (-path.stat().st_size, path.name.lower()),
    )
    required = train_file_count + test_file_count
    if len(paths) < required:
        raise ValueError(
            f"Need at least {required} session CSVs in {session_dir}, found {len(paths)}."
        )

    train_paths = paths[:train_file_count]
    remaining = paths[train_file_count:]
    test_paths = sorted(
        remaining,
        key=lambda path: (path.stat().st_size, path.name.lower()),
    )[:test_file_count]
    selected = set(train_paths + test_paths)
    ignored_paths = [path for path in paths if path not in selected]
    return train_paths, test_paths, ignored_paths


def split_training_validation_samples(
    samples,
    val_ratio=0.15,
    split_mode="random",
    seed=42,
):
    """Reserve validation only inside the designated training-session pool."""
    total = len(samples)
    if total < 2:
        raise ValueError("At least two training-pool samples are required.")
    if not (0.0 < float(val_ratio) < 1.0):
        raise ValueError(f"val_ratio must be between 0 and 1, got {val_ratio}.")
    split_mode = parse_split_mode(split_mode)
    if split_mode == "random":
        rng = np.random.default_rng(seed)
        order = rng.permutation(total)
    else:
        order = np.arange(total, dtype=int)
    val_count = max(1, min(total - 1, int(round(total * float(val_ratio)))))
    train_indices = order[:-val_count]
    val_indices = order[-val_count:]
    return (
        [samples[index] for index in train_indices],
        [samples[index] for index in val_indices],
    )


def combine_source_metadata(*metadata_blocks):
    """Combine already validated train/test metadata without hiding calibration changes."""
    blocks = [block for block in metadata_blocks if block]
    if not blocks:
        raise ValueError("No source metadata blocks were provided.")
    conditions = {tuple(block["condition_signature"]) for block in blocks}
    if len(conditions) != 1:
        raise ValueError(
            "Training and test sessions have different speed, acceleration, or load conditions."
        )
    calibration_versions = sorted({
        version
        for block in blocks
        for version in block.get(
            "calibration_versions", [block["calibration_version"]]
        )
    })
    if len(calibration_versions) == 1:
        calibration_version = calibration_versions[0]
    else:
        digest_payload = "\n".join(calibration_versions).encode("utf-8")
        calibration_version = (
            "mixed:" + hashlib.sha256(digest_payload).hexdigest()[:16]
        )
    session_audits = [
        audit
        for block in blocks
        for audit in block["data_audit"]["sessions"]
    ]
    return {
        "session_ids": sorted({
            session
            for block in blocks
            for session in block["session_ids"]
        }),
        "source_files": [
            source_file
            for block in blocks
            for source_file in block["source_files"]
        ],
        "calibration_version": calibration_version,
        "calibration_versions": calibration_versions,
        "mixed_calibration": len(calibration_versions) > 1,
        "condition_signature": next(iter(conditions)),
        "data_audit": summarize_data_audits(session_audits),
    }


def make_metrics_by_source_file(
    samples,
    pred_delta_d,
    pred_std=None,
    error_thresholds=None,
):
    """Return independent delta-d accuracy metrics for each held-out CSV."""
    pred_delta_d = np.asarray(pred_delta_d, dtype=float)
    pred_std_array = None if pred_std is None else np.asarray(pred_std, dtype=float)
    groups = {}
    for index, sample in enumerate(samples):
        source_file = str(sample.get("source_file", "unknown"))
        groups.setdefault(source_file, []).append(index)
    result = {}
    for source_file, indices in sorted(groups.items()):
        y_true = np.asarray(
            [samples[index]["target_delta_d"] for index in indices],
            dtype=float,
        )
        y_pred = pred_delta_d[indices]
        y_std = None if pred_std_array is None else pred_std_array[indices]
        result[source_file] = {
            "sample_count": len(indices),
            "delta_d": make_metric_block(
                y_true,
                y_pred,
                y_std,
                error_thresholds=error_thresholds,
            ),
        }
    return result


def write_dataset_csv(samples, path):
    feature_count = len(samples[0]["features"]) if samples else len(FEATURE_NAMES)
    header = (
        ["session_id", "source_file", "sample_k", "sample_end_k", "span_step", "time_k"]
        + [f"feature_{i+1}" for i in range(feature_count)]
        + [f"q_act_current_{i+1}" for i in range(AXIS_COUNT)]
        + [f"q_act_prev_{i+1}" for i in range(AXIS_COUNT)]
        + [f"du_k_{i+1}" for i in range(AXIS_COUNT)]
        + [f"du_prev_{i+1}" for i in range(AXIS_COUNT)]
        + [f"realized_increment_{i+1}" for i in range(AXIS_COUNT)]
        + [f"target_delta_d_{i+1}" for i in range(AXIS_COUNT)]
        + [f"q_act_next_{i+1}" for i in range(AXIS_COUNT)]
    )
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for sample in samples:
            row = [
                sample.get("session_id", ""),
                sample.get("source_file", ""),
                sample["sample_k"],
                sample.get("sample_end_k", sample["sample_k"]),
                sample.get("span_step", 1),
                f'{sample["time_k"]:.6f}',
            ]
            row += [f"{x:.10f}" for x in sample["features"]]
            row += [f"{x:.10f}" for x in sample["q_act_current"]]
            row += [f"{x:.10f}" for x in sample["q_act_prev"]]
            row += [f"{x:.10f}" for x in sample["du_k"]]
            row += [f"{x:.10f}" for x in sample["du_prev"]]
            row += [f"{x:.10f}" for x in sample["realized_increment"]]
            row += [f"{x:.10f}" for x in sample["target_delta_d"]]
            row += [f"{x:.10f}" for x in sample["q_act_next"]]
            writer.writerow(row)


def build_sklearn_gpr(
    seed, n_features, n_restarts, kernel_mode, initial_kernel=None
):
    kernel_mode = parse_kernel_mode(kernel_mode)
    if initial_kernel is not None:
        kernel = clone(initial_kernel)
    else:
        if kernel_mode == "ard":
            length_scale = np.ones(n_features)
        else:
            length_scale = 1.0
        kernel = (
            ConstantKernel(1.0, constant_value_bounds=(1e-3, 1e3))
            * Matern(
                length_scale=length_scale,
                length_scale_bounds=(1e-2, 1e3),
                nu=1.5,
            )
            + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e1))
        )
    base_model = GaussianProcessRegressor(
        kernel=kernel,
        n_restarts_optimizer=n_restarts,
        normalize_y=True,
        optimizer=gpr_optimizer_global,
        random_state=seed,
    )
    return base_model


def select_training_subset_indices(x_train, max_train_samples, seed, subsample_mode):
    total = len(x_train)
    if max_train_samples <= 0 or total <= max_train_samples:
        return np.arange(total, dtype=int)

    subsample_mode = parse_subsample_mode(subsample_mode)
    if subsample_mode == "uniform":
        return np.linspace(0, total - 1, max_train_samples, dtype=int)

    # Prioritize coverage of the motion space using current pose and current command increment.
    coverage_features = x_train[:, np.r_[0:AXIS_COUNT, 2 * AXIS_COUNT:3 * AXIS_COUNT]]
    coverage_mean = np.mean(coverage_features, axis=0)
    coverage_std = np.std(coverage_features, axis=0)
    coverage_std = np.where(coverage_std < 1e-12, 1.0, coverage_std)
    coverage_features = (coverage_features - coverage_mean) / coverage_std

    rng = np.random.default_rng(seed)
    selected_indices = np.empty(max_train_samples, dtype=int)
    first_index = int(rng.integers(total))
    selected_indices[0] = first_index

    diff = coverage_features - coverage_features[first_index]
    min_dist_sq = np.sum(diff * diff, axis=1)
    min_dist_sq[first_index] = -1.0

    for i in range(1, max_train_samples):
        next_index = int(np.argmax(min_dist_sq))
        selected_indices[i] = next_index
        diff = coverage_features - coverage_features[next_index]
        dist_sq = np.sum(diff * diff, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, dist_sq)
        min_dist_sq[selected_indices[: i + 1]] = -1.0

    return np.sort(selected_indices)


def train_gpr_model(
    x_train,
    y_train,
    seed,
    n_restarts,
    heartbeat_seconds,
    kernel_mode,
    max_train_samples,
    subsample_mode,
    feature_transform="raw",
    target_outlier_z=0.0,
    axis_feature_transforms=None,
    axis_target_outlier_z=None,
    initial_kernels=None,
    freeze_initial_kernels=False,
):
    kernel_mode = parse_kernel_mode(kernel_mode)
    x_train_used = x_train
    y_train_used = y_train

    if max_train_samples > 0 and len(x_train) > max_train_samples:
        sample_indices = select_training_subset_indices(
            x_train,
            max_train_samples=max_train_samples,
            seed=seed,
            subsample_mode=subsample_mode,
        )
        x_train_used = x_train[sample_indices]
        y_train_used = y_train[sample_indices]
        print(
            f"Subsampled training set from {len(x_train)} to {len(x_train_used)} samples "
            f"using {parse_subsample_mode(subsample_mode)} coverage sampling to limit GPR memory usage.",
            flush=True,
        )

    effective_kernel_mode = kernel_mode
    if kernel_mode == "auto":
        effective_kernel_mode = "shared" if len(x_train_used) > 2000 else "ard"

    feature_transform = parse_feature_transform(feature_transform)
    target_outlier_z = max(float(target_outlier_z), 0.0)
    total_outputs = y_train_used.shape[1]
    if total_outputs != AXIS_COUNT:
        raise ValueError(f"Expected {AXIS_COUNT} output axes, found {total_outputs}.")
    use_axis_preprocessing = axis_feature_transforms is not None
    if use_axis_preprocessing:
        axis_feature_transforms = [
            parse_feature_transform(value) for value in axis_feature_transforms
        ]
        if len(axis_feature_transforms) != total_outputs:
            raise ValueError("One feature transform is required for each output axis.")
    else:
        axis_feature_transforms = [feature_transform] * total_outputs
    if axis_target_outlier_z is None:
        axis_target_outlier_z = [target_outlier_z] * total_outputs
    else:
        axis_target_outlier_z = [max(float(value), 0.0) for value in axis_target_outlier_z]
        if len(axis_target_outlier_z) != total_outputs:
            raise ValueError("One target outlier threshold is required for each output axis.")
    if initial_kernels is not None and len(initial_kernels) != y_train_used.shape[1]:
        raise ValueError("Warm-start model must contain one kernel per output axis.")
    if freeze_initial_kernels and initial_kernels is None:
        raise ValueError("Freezing kernels requires warm-start initial kernels.")

    if use_axis_preprocessing:
        # Keep a fitted raw scaler in the artifact for the format-v8 compatibility
        # contract. Runtime prediction uses the per-axis scalers below.
        scaler = StandardScaler().fit(x_train_used)
        axis_scalers = []
        axis_x_train_scaled = []
        for transform_name in axis_feature_transforms:
            axis_scaler = build_feature_scaler(transform_name)
            axis_x_train_scaled.append(axis_scaler.fit_transform(x_train_used))
            axis_scalers.append(axis_scaler)
        x_train_scaled = None
    else:
        scaler = build_feature_scaler(feature_transform)
        x_train_scaled = scaler.fit_transform(x_train_used)
        axis_scalers = None
        axis_x_train_scaled = None
    estimators = []
    axis_fit_sample_counts = []
    completed_axis_durations = []
    training_start = time.perf_counter()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        print(
            f"Training GPR models for {total_outputs} output axes "
            f"with {x_train_used.shape[0]} samples and {x_train_used.shape[1]} features "
            f"(n_restarts={n_restarts}, kernel_mode={effective_kernel_mode}, "
            f"axis_feature_transforms={axis_feature_transforms}, "
            f"axis_target_outlier_z={axis_target_outlier_z})..."
        )
        for output_axis in range(total_outputs):
            overall_pct = 100.0 * output_axis / max(total_outputs, 1)
            bar = render_progress_bar(output_axis, total_outputs)
            axis_label = f"axis {output_axis + 1}/{total_outputs}"
            print(
                f"{bar} {axis_label} starting "
                f"({overall_pct:.1f}%) "
                f"(elapsed {format_duration(time.perf_counter() - training_start)})",
                flush=True,
            )
            axis_mask = np.ones(len(y_train_used), dtype=bool)
            output_outlier_z = axis_target_outlier_z[output_axis]
            if output_outlier_z > 0.0:
                target_axis = y_train_used[:, output_axis]
                target_median = float(np.median(target_axis))
                target_mad = float(np.median(np.abs(target_axis - target_median)))
                robust_scale = max(1.4826 * target_mad, 1e-12)
                robust_z = np.abs(target_axis - target_median) / robust_scale
                axis_mask = robust_z <= output_outlier_z
                if np.count_nonzero(axis_mask) < 10:
                    raise RuntimeError(
                        f"Robust target filter left too few samples on axis {output_axis + 1}."
                    )
                removed = int(len(axis_mask) - np.count_nonzero(axis_mask))
                print(
                    f"  {axis_label}: robust target filter retained "
                    f"{np.count_nonzero(axis_mask)}/{len(axis_mask)} samples "
                    f"(removed {removed})",
                    flush=True,
                )
            initial_kernel = (
                None if initial_kernels is None else initial_kernels[output_axis]
            )
            estimator = build_sklearn_gpr(
                seed,
                x_train_used.shape[1],
                n_restarts,
                effective_kernel_mode,
                initial_kernel=initial_kernel,
            )
            if freeze_initial_kernels:
                estimator.optimizer = None
                estimator.n_restarts_optimizer = 0
            estimator, axis_elapsed = fit_estimator_with_heartbeat(
                estimator,
                (
                    x_train_scaled[axis_mask]
                    if axis_x_train_scaled is None
                    else axis_x_train_scaled[output_axis][axis_mask]
                ),
                y_train_used[axis_mask, output_axis],
                axis_label=axis_label,
                heartbeat_seconds=heartbeat_seconds,
                completed_axes=output_axis,
                total_axes=total_outputs,
                completed_axis_durations=completed_axis_durations,
            )
            # Prediction does not use the optimizer. Removing the callable
            # keeps the artifact loadable in Slicer without importing this script.
            estimator.optimizer = None
            estimators.append(estimator)
            axis_fit_sample_counts.append(int(np.count_nonzero(axis_mask)))
            completed_axis_durations.append(axis_elapsed)
            total_elapsed = time.perf_counter() - training_start
            overall_pct = 100.0 * (output_axis + 1) / max(total_outputs, 1)
            bar = render_progress_bar(output_axis + 1, total_outputs)
            print(
                f"{bar} {axis_label} finished "
                f"({overall_pct:.1f}%) "
                f"in {format_duration(axis_elapsed)} "
                f"(total {format_duration(total_elapsed)})",
                flush=True,
            )

    model_attributes = {"estimators_": estimators}
    if axis_scalers is not None:
        model_attributes.update(
            axis_scalers_=axis_scalers,
            axis_feature_transforms_=list(axis_feature_transforms),
            axis_target_outlier_z_=list(axis_target_outlier_z),
        )
    return SimpleNamespace(**model_attributes), scaler, axis_fit_sample_counts


def _build_hybrid_axis_estimator(output_axis, seed):
    """Build the validated low-variance estimator used for one residual axis.

    Independent test5 evaluation showed that a regularized linear model is
    materially more stable for X1, while histogram gradient boosting captures
    the nonlinear Y1/X2/Y2 residuals without the 32-dimensional exact-GP
    overfit seen on X2.  The fitted estimators are exported to NumPy-only
    inference records before saving so different sklearn versions can load the
    same artifact in external Python and Slicer.
    """
    if int(output_axis) == 0:
        return RidgeCV(alphas=np.logspace(-4, 4, 25))
    return HistGradientBoostingRegressor(
        max_iter=350,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        l2_regularization=0.5,
        random_state=int(seed) + int(output_axis),
    )


def _portable_standard_scaler(scaler):
    """Export StandardScaler state without pickling an sklearn class."""
    return SimpleNamespace(
        portable_kind_=PORTABLE_SCALER_KIND,
        mean_=np.asarray(scaler.mean_, dtype=float).copy(),
        scale_=np.asarray(scaler.scale_, dtype=float).copy(),
        n_features_in_=int(scaler.n_features_in_),
    )


def _transform_with_scaler(scaler, values):
    values = np.asarray(values, dtype=float)
    if getattr(scaler, "portable_kind_", "") == PORTABLE_SCALER_KIND:
        mean = np.asarray(scaler.mean_, dtype=float)
        scale = np.asarray(scaler.scale_, dtype=float)
        if mean.shape != (values.shape[1],) or scale.shape != mean.shape:
            raise ValueError("Portable scaler dimensions do not match the query.")
        return (values - mean) / scale
    return scaler.transform(values)


def _portable_hybrid_estimator(estimator):
    """Convert a fitted Ridge/HistGBR into a NumPy-only prediction record."""
    if hasattr(estimator, "coef_"):
        return SimpleNamespace(
            portable_kind_=PORTABLE_RIDGE_KIND,
            estimator_name_=type(estimator).__name__,
            coef_=np.asarray(estimator.coef_, dtype=float).copy(),
            intercept_=float(np.asarray(estimator.intercept_).reshape(())),
            selected_alpha_=float(getattr(estimator, "alpha_", np.nan)),
        )
    predictors = getattr(estimator, "_predictors", None)
    if predictors is None:
        raise TypeError(
            f"Cannot export unsupported hybrid estimator {type(estimator).__name__}."
        )
    trees = []
    for stage in predictors:
        if len(stage) != 1:
            raise ValueError("Only scalar HistGradientBoosting stages are supported.")
        nodes = np.asarray(stage[0].nodes).copy()
        required_fields = {
            "value", "feature_idx", "num_threshold", "missing_go_to_left",
            "left", "right", "is_leaf",
        }
        if not required_fields.issubset(set(nodes.dtype.names or ())):
            raise ValueError("HistGradientBoosting tree node layout is unsupported.")
        trees.append(nodes)
    node_counts = np.asarray([len(nodes) for nodes in trees], dtype=np.int64)
    tree_offsets = np.concatenate((
        np.zeros(1, dtype=np.int64), np.cumsum(node_counts[:-1])
    ))
    return SimpleNamespace(
        portable_kind_=PORTABLE_HIST_KIND,
        estimator_name_=type(estimator).__name__,
        baseline_=float(np.asarray(estimator._baseline_prediction).reshape(-1)[0]),
        nodes_=np.concatenate(trees),
        tree_offsets_=tree_offsets,
        fitted_iterations_=int(len(trees)),
        learning_rate_=float(estimator.learning_rate),
        max_leaf_nodes_=int(estimator.max_leaf_nodes),
    )


def _predict_portable_estimator(estimator, values):
    """Predict from a NumPy-only Ridge or HistGBR record."""
    values = np.asarray(values, dtype=float)
    portable_kind = str(getattr(estimator, "portable_kind_", ""))
    if portable_kind == PORTABLE_RIDGE_KIND:
        return values @ np.asarray(estimator.coef_, dtype=float) + float(
            estimator.intercept_
        )
    if portable_kind != PORTABLE_HIST_KIND:
        return estimator.predict(values)

    nodes = estimator.nodes_
    tree_offsets = np.asarray(estimator.tree_offsets_, dtype=np.int64)
    node_index = np.broadcast_to(
        tree_offsets, (values.shape[0], len(tree_offsets))
    ).copy()
    sample_index = np.arange(values.shape[0], dtype=np.int64)[:, None]
    while True:
        is_leaf = nodes["is_leaf"][node_index].astype(bool)
        if np.all(is_leaf):
            break
        active = ~is_leaf
        feature_index = nodes["feature_idx"][node_index].astype(np.int64)
        feature_value = values[sample_index, feature_index]
        go_left = np.where(
            np.isnan(feature_value),
            nodes["missing_go_to_left"][node_index].astype(bool),
            feature_value <= nodes["num_threshold"][node_index],
        )
        next_index = tree_offsets[None, :] + np.where(
            go_left, nodes["left"][node_index], nodes["right"][node_index]
        ).astype(np.int64)
        node_index[active] = next_index[active]
    return float(estimator.baseline_) + np.sum(
        nodes["value"][node_index], axis=1
    )


def train_axiswise_hybrid_model(
    x_train,
    y_train,
    seed=42,
    cv_folds=5,
    zero_command_taper_mm=HYBRID_ZERO_COMMAND_TAPER_MM,
):
    """Fit the axiswise hybrid and estimate deployable uncertainty by blocked CV."""
    x_train = np.asarray(x_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    if x_train.ndim != 2 or y_train.ndim != 2:
        raise ValueError("Hybrid training expects two-dimensional feature and target arrays.")
    if len(x_train) != len(y_train) or y_train.shape[1] != AXIS_COUNT:
        raise ValueError("Hybrid training requires aligned samples with four targets.")
    if len(x_train) < 20:
        raise ValueError("Hybrid training requires at least 20 samples.")

    cv_folds = max(2, min(int(cv_folds), len(x_train) // 10))
    splitter = KFold(n_splits=cv_folds, shuffle=False)
    oof_prediction = np.full_like(y_train, np.nan, dtype=float)
    cv_started = time.perf_counter()
    print(
        f"Estimating hybrid uncertainty with {cv_folds}-fold blocked CV...",
        flush=True,
    )
    for fold_index, (fit_index, heldout_index) in enumerate(splitter.split(x_train), 1):
        fold_scaler = StandardScaler().fit(x_train[fit_index])
        x_fit_scaled = fold_scaler.transform(x_train[fit_index])
        x_heldout_scaled = fold_scaler.transform(x_train[heldout_index])
        for output_axis in range(AXIS_COUNT):
            estimator = _build_hybrid_axis_estimator(output_axis, seed + fold_index * 17)
            estimator.fit(x_fit_scaled, y_train[fit_index, output_axis])
            oof_prediction[heldout_index, output_axis] = estimator.predict(
                x_heldout_scaled
            )
        print(
            f"  hybrid CV fold {fold_index}/{cv_folds} finished "
            f"(elapsed {format_duration(time.perf_counter() - cv_started)})",
            flush=True,
        )
    if not np.all(np.isfinite(oof_prediction)):
        raise RuntimeError("Hybrid blocked-CV prediction contains non-finite values.")
    predictive_std = np.maximum(
        np.sqrt(np.mean((oof_prediction - y_train) ** 2, axis=0)),
        1e-4,
    )

    scaler = StandardScaler().fit(x_train)
    x_train_scaled = scaler.transform(x_train)
    estimators = []
    training_started = time.perf_counter()
    for output_axis in range(AXIS_COUNT):
        estimator = _build_hybrid_axis_estimator(output_axis, seed)
        estimator.fit(x_train_scaled, y_train[:, output_axis])
        estimators.append(estimator)
        print(
            f"  hybrid axis {output_axis + 1}/{AXIS_COUNT} fitted "
            f"(elapsed {format_duration(time.perf_counter() - training_started)})",
            flush=True,
        )

    estimator_names = [type(estimator).__name__ for estimator in estimators]
    portable_estimators = [
        _portable_hybrid_estimator(estimator) for estimator in estimators
    ]
    model = SimpleNamespace(
        estimators_=portable_estimators,
        model_family_=HYBRID_MODEL_FAMILY,
        portable_inference_format_="numpy_only_v1",
        predictive_std_=predictive_std,
        predictive_std_source_="blocked_cv_rmse",
        hybrid_cv_folds_=int(cv_folds),
        zero_command_taper_mm_=float(max(zero_command_taper_mm, 0.0)),
        axis_estimator_names_=estimator_names,
    )
    return model, _portable_standard_scaler(scaler), [len(x_train)] * AXIS_COUNT


def predict_with_uncertainty(model, scaler, x_query):
    axis_scalers = getattr(model, "axis_scalers_", None)
    if axis_scalers is not None and len(axis_scalers) != len(model.estimators_):
        raise ValueError("Model axis scaler count does not match output estimator count.")
    x_query_scaled = (
        None if axis_scalers is not None
        else _transform_with_scaler(scaler, x_query)
    )
    n_samples = x_query.shape[0]
    n_outputs = len(model.estimators_)

    pred_mean = np.zeros((n_samples, n_outputs), dtype=float)
    pred_std = np.zeros((n_samples, n_outputs), dtype=float)

    model_family = str(
        getattr(model, "model_family_", GPR_MODEL_FAMILY)
    ).strip().lower()
    hybrid_std = np.asarray(
        getattr(model, "predictive_std_", np.full(n_outputs, np.nan)),
        dtype=float,
    )
    if model_family == HYBRID_MODEL_FAMILY and (
        hybrid_std.shape != (n_outputs,)
        or np.any(~np.isfinite(hybrid_std))
        or np.any(hybrid_std <= 0.0)
    ):
        raise ValueError("Hybrid model is missing four positive predictive std values.")

    for output_axis, estimator in enumerate(model.estimators_):
        axis_query = (
            x_query_scaled
            if axis_scalers is None
            else axis_scalers[output_axis].transform(x_query)
        )
        if model_family == HYBRID_MODEL_FAMILY:
            pred_mean[:, output_axis] = _predict_portable_estimator(
                estimator, axis_query
            )
            pred_std[:, output_axis] = hybrid_std[output_axis]
        else:
            mean_axis, std_axis = estimator.predict(axis_query, return_std=True)
            pred_mean[:, output_axis] = mean_axis
            pred_std[:, output_axis] = std_axis

    if model_family == HYBRID_MODEL_FAMILY:
        taper_mm = float(max(
            getattr(model, "zero_command_taper_mm_", HYBRID_ZERO_COMMAND_TAPER_MM),
            0.0,
        ))
        if taper_mm > 0.0:
            candidate_start = 8 if x_query.shape[1] == 16 else 12
            command_norm = np.linalg.norm(
                x_query[:, candidate_start:candidate_start + AXIS_COUNT],
                axis=1,
            )
            taper = np.clip(command_norm / taper_mm, 0.0, 1.0)
            pred_mean *= taper[:, None]

    return pred_mean, pred_std


def extract_model_parameters(model, scaler):
    model_params = []
    model_family = str(
        getattr(model, "model_family_", GPR_MODEL_FAMILY)
    ).strip().lower()
    for output_axis, estimator in enumerate(model.estimators_):
        if model_family == HYBRID_MODEL_FAMILY:
            parameters = {
                "output_axis": output_axis + 1,
                "estimator": str(getattr(
                    estimator, "estimator_name_", type(estimator).__name__
                )),
                "portable_kind": str(getattr(
                    estimator, "portable_kind_", "sklearn_native"
                )),
                "predictive_std": float(model.predictive_std_[output_axis]),
                "predictive_std_source": str(model.predictive_std_source_),
            }
            if hasattr(estimator, "selected_alpha_"):
                parameters["selected_alpha"] = float(estimator.selected_alpha_)
                parameters["coefficient_norm"] = float(
                    np.linalg.norm(estimator.coef_)
                )
            if hasattr(estimator, "fitted_iterations_"):
                parameters["fitted_iterations"] = int(
                    estimator.fitted_iterations_
                )
                parameters["learning_rate"] = float(estimator.learning_rate_)
                parameters["max_leaf_nodes"] = int(estimator.max_leaf_nodes_)
            model_params.append(parameters)
        else:
            model_params.append(
                {
                    "output_axis": output_axis + 1,
                    "estimator": type(estimator).__name__,
                    "kernel": str(estimator.kernel_),
                    "log_marginal_likelihood": float(
                        estimator.log_marginal_likelihood_value_
                    ),
                }
            )

    if isinstance(scaler, Pipeline):
        standardizer = scaler.named_steps["standardize"]
        feature_transform = "previous_realized"
        feature_names = (
            [f"q_act_current_{axis + 1}" for axis in range(AXIS_COUNT)]
            + [f"realized_prev_{axis + 1}" for axis in range(AXIS_COUNT)]
            + [f"du_k_{axis + 1}" for axis in range(AXIS_COUNT)]
            + [f"du_prev_{axis + 1}" for axis in range(AXIS_COUNT)]
        )
    else:
        standardizer = scaler
        feature_transform = "raw"
        feature_names = FEATURE_NAMES
    scaler_info = {
        "feature_mean": standardizer.mean_.tolist(),
        "feature_scale": standardizer.scale_.tolist(),
        "feature_names": feature_names,
        "feature_transform": feature_transform,
    }
    axis_scalers = getattr(model, "axis_scalers_", None)
    if axis_scalers is not None:
        axis_transforms = list(
            getattr(model, "axis_feature_transforms_", ["raw"] * len(axis_scalers))
        )
        scaler_info["axis_preprocessing"] = []
        for output_axis, (axis_scaler, transform_name) in enumerate(
            zip(axis_scalers, axis_transforms)
        ):
            axis_standardizer = (
                axis_scaler.named_steps["standardize"]
                if isinstance(axis_scaler, Pipeline)
                else axis_scaler
            )
            scaler_info["axis_preprocessing"].append(
                {
                    "output_axis": output_axis + 1,
                    "feature_transform": transform_name,
                    "feature_mean": axis_standardizer.mean_.tolist(),
                    "feature_scale": axis_standardizer.scale_.tolist(),
                }
            )
    return model_params, scaler_info


def write_prediction_csv(test_samples, pred_delta_d, pred_std, output_path):
    header = (
        ["session_id", "source_file", "sample_k", "sample_end_k", "span_step", "time_k"]
        + [f"true_delta_d_{i+1}" for i in range(4)]
        + [f"pred_delta_d_{i+1}" for i in range(4)]
        + [f"pred_std_delta_d_{i+1}" for i in range(4)]
        + [f"err_delta_d_{i+1}" for i in range(4)]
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
        for i, sample in enumerate(test_samples):
            true_d = sample["target_delta_d"]
            true_realized = sample["realized_increment"]
            pred_d = pred_delta_d[i]
            pred_realized = sample["du_k"] - pred_d
            err_realized = pred_realized - true_realized
            pred_next_q = sample["q_act_current"] + pred_realized
            err_next_q = pred_next_q - sample["q_act_next"]

            row = [
                sample.get("session_id", ""),
                sample.get("source_file", ""),
                sample["sample_k"],
                sample.get("sample_end_k", sample["sample_k"]),
                sample.get("span_step", 1),
                f'{sample["time_k"]:.6f}',
            ]
            row += [f"{x:.10f}" for x in true_d]
            row += [f"{x:.10f}" for x in pred_d]
            row += [f"{x:.10f}" for x in pred_std[i]]
            row += [f"{x:.10f}" for x in (pred_d - true_d)]
            row += [f"{x:.10f}" for x in true_realized]
            row += [f"{x:.10f}" for x in pred_realized]
            row += [f"{x:.10f}" for x in err_realized]
            row += [f"{x:.10f}" for x in sample["q_act_next"]]
            row += [f"{x:.10f}" for x in pred_next_q]
            row += [f"{x:.10f}" for x in err_next_q]
            writer.writerow(row)


def make_model_artifact(
    model,
    scaler,
    training_file,
    calibration_version,
    reversal_counts,
    min_reversal_samples_per_axis=DEFAULT_MIN_REVERSAL_SAMPLES_PER_AXIS,
    source_sessions=None,
    condition_signature=None,
    calibration_versions=None,
):
    if isinstance(training_file, (list, tuple)):
        training_files = [Path(path).name for path in training_file]
    else:
        training_files = [Path(training_file).name]
    model_family = str(
        getattr(model, "model_family_", GPR_MODEL_FAMILY)
    ).strip().lower()
    return {
        "format_version": MODEL_FORMAT_VERSION,
        "target": MODEL_TARGET,
        "sample_mode": SAMPLE_MODE,
        "data_schema_version": DATA_SCHEMA_VERSION,
        "feature_order": FEATURE_ORDER.copy(),
        "model": model,
        "scaler": scaler,
        "model_family": model_family,
        "portable_inference_format": str(
            getattr(model, "portable_inference_format_", "")
        ),
        "predictive_std_source": str(
            getattr(model, "predictive_std_source_", "native_gpr")
        ),
        "zero_command_taper_mm": float(
            getattr(model, "zero_command_taper_mm_", 0.0)
        ),
        "reversal_sample_counts": np.asarray(reversal_counts, dtype=int).tolist(),
        "min_reversal_samples_per_axis": int(min_reversal_samples_per_axis),
        "training_file": training_files[0] if len(training_files) == 1 else training_files,
        "training_files": training_files,
        "source_sessions": list(source_sessions or []),
        "condition_signature": list(condition_signature or []),
        "calibration_version": str(calibration_version),
        "calibration_versions": list(
            calibration_versions or [str(calibration_version)]
        ),
        "std_calibration_scale": np.ones(AXIS_COUNT, dtype=float).tolist(),
        "std_calibration_sessions": [],
        "std_calibration_split": None,
    }


def load_model_artifact(
    model_path,
    expected_calibration_version=None,
    expected_condition_signature=None,
):
    artifact = joblib.load(model_path)
    artifact_version = (
        int(artifact.get("format_version", -1))
        if isinstance(artifact, dict)
        else -1
    )
    if artifact_version not in SUPPORTED_MODEL_FORMAT_VERSIONS:
        raise ValueError(
            f"Unsupported model artifact in {model_path}; expected command-event "
            "format v8 or v9."
        )
    expected = {
        "target": MODEL_TARGET,
        "sample_mode": SAMPLE_MODE,
        "data_schema_version": DATA_SCHEMA_VERSION,
        "feature_order": feature_order_for_model_format(artifact_version),
    }
    for key, expected_value in expected.items():
        if artifact.get(key) != expected_value:
            raise ValueError(
                f"Model artifact {key}={artifact.get(key)!r}, expected {expected_value!r}."
            )
    if expected_calibration_version is not None and (
        artifact.get("calibration_version") != str(expected_calibration_version)
    ):
        raise ValueError(
            "Model calibration version does not match the schema-v5 input session."
        )
    artifact_condition_signature = artifact.get("condition_signature")
    if not isinstance(artifact_condition_signature, (list, tuple)) or len(artifact_condition_signature) != 3:
        raise ValueError("Model artifact is missing its speed/acceleration/load condition signature.")
    if expected_condition_signature is not None and tuple(artifact_condition_signature) != tuple(
        expected_condition_signature
    ):
        raise ValueError(
            "Model speed, acceleration, or load condition does not match the input sessions."
        )

    reversal_counts = np.asarray(
        artifact.get("reversal_sample_counts", []), dtype=int
    )
    minimum = int(
        artifact.get(
            "min_reversal_samples_per_axis",
            DEFAULT_MIN_REVERSAL_SAMPLES_PER_AXIS,
        )
    )
    if reversal_counts.shape != (AXIS_COUNT,) or np.any(reversal_counts < minimum):
        raise ValueError("Model artifact does not contain sufficient per-axis reversals.")

    model = artifact.get("model")
    scaler = artifact.get("scaler")
    model_family = parse_estimator_family(
        artifact.get("model_family", GPR_MODEL_FAMILY)
    )
    expected_feature_count = len(feature_names_for_model_format(artifact_version))
    if int(getattr(scaler, "n_features_in_", -1)) != expected_feature_count:
        raise ValueError(
            "Model artifact scaler does not use the required "
            f"{expected_feature_count} features for format v{artifact_version}."
        )
    if len(getattr(model, "estimators_", [])) != AXIS_COUNT:
        raise ValueError("Model artifact must contain four output estimators.")
    if model_family == HYBRID_MODEL_FAMILY:
        if getattr(scaler, "portable_kind_", "") != PORTABLE_SCALER_KIND:
            raise ValueError(
                "Hybrid model artifact must use the NumPy-only portable scaler."
            )
        portable_kinds = {
            str(getattr(estimator, "portable_kind_", ""))
            for estimator in model.estimators_
        }
        if not portable_kinds.issubset({PORTABLE_RIDGE_KIND, PORTABLE_HIST_KIND}):
            raise ValueError(
                "Hybrid model artifact contains a non-portable estimator."
            )
        predictive_std = np.asarray(
            getattr(model, "predictive_std_", []), dtype=float
        )
        if (
            predictive_std.shape != (AXIS_COUNT,)
            or np.any(~np.isfinite(predictive_std))
            or np.any(predictive_std <= 0.0)
        ):
            raise ValueError(
                "Hybrid model artifact must contain four positive predictive std values."
            )
    return artifact


def load_model_bundle(
    model_path,
    expected_calibration_version=None,
    expected_condition_signature=None,
):
    artifact = load_model_artifact(
        model_path,
        expected_calibration_version=expected_calibration_version,
        expected_condition_signature=expected_condition_signature,
    )
    return artifact["model"], artifact["scaler"]


def persist_std_calibration(
    model_path,
    scale_factors,
    calibration_sessions,
    calibration_split="validation",
    expected_calibration_version=None,
    expected_condition_signature=None,
):
    """Persist calibrated predictive-standard-deviation scales in format v8."""
    artifact = load_model_artifact(
        model_path,
        expected_calibration_version=expected_calibration_version,
        expected_condition_signature=expected_condition_signature,
    )
    scale = np.asarray(scale_factors, dtype=float)
    if scale.shape != (AXIS_COUNT,) or np.any(~np.isfinite(scale)):
        raise ValueError("std calibration scale must contain four finite values.")
    sessions = sorted({
        str(session).strip()
        for session in calibration_sessions
        if str(session).strip()
    })
    artifact["std_calibration_scale"] = np.maximum(scale, 1.0).tolist()
    artifact["std_calibration_sessions"] = sessions
    artifact["std_calibration_split"] = str(calibration_split)
    artifact["std_calibration_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    joblib.dump(artifact, model_path)
    return artifact


def format_vector(values, precision=6):
    return "[" + ", ".join(f"{value:.{precision}f}" for value in values) + "]"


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


def print_prediction_rows(test_samples, pred_delta_d, limit=0, selection_mode="best", seed=42):
    selected_samples, selected_pred_delta_d = select_prediction_examples(
        test_samples,
        pred_delta_d,
        limit=limit,
        mode=selection_mode,
        seed=seed,
    )
    total = len(test_samples)
    rows_to_print = len(selected_samples)
    print(f"Prediction rows shown: {rows_to_print}/{total} ({selection_mode} overall delta_d error)")
    for i in range(rows_to_print):
        sample = selected_samples[i]
        pred_d = selected_pred_delta_d[i]
        true_delta_d = sample["target_delta_d"]
        true_realized = sample["realized_increment"]
        pred_realized = sample["du_k"] - pred_d
        true_next_q = sample["q_act_next"]
        pred_next_q = sample["q_act_current"] + pred_realized

        print(f"Sample {sample['sample_k']} @ time {sample['time_k']:.6f}")
        print(f"  span_step:         {sample.get('span_step', 1)}")
        print(f"  true_delta_d:      {format_vector(true_delta_d)}")
        print(f"  pred_delta_d:      {format_vector(pred_d)}")
        print(f"  true_realized_inc: {format_vector(true_realized)}")
        print(f"  pred_realized_inc: {format_vector(pred_realized)}")
        print(f"  true_next_q:       {format_vector(true_next_q)}")
        print(f"  pred_next_q:       {format_vector(pred_next_q)}")


def save_report(
    report_path,
    metadata,
    model_params,
    metric_delta_d,
    metric_realized,
    metric_next_q,
    pkl_path,
    calibrated_metric_delta_d=None,
):
    lines = [
        "# Residual Model Training and Test Summary",
        "",
        f"- Source data: `{metadata['source_csv']}`",
        f"- Source sessions: `{metadata.get('source_sessions', [])}`",
        f"- Condition signature (speed, acceleration, load): `{metadata.get('condition_signature', [])}`",
        f"- Raw pose rows: {metadata['raw_rows']}",
        f"- Valid time-series samples: {metadata['valid_samples']}",
        f"- Declared invalid boundaries skipped: {metadata.get('data_audit', {}).get('totals', {}).get('declared_invalid_boundaries', 0)}",
        f"- Samples skipped because an adjacent boundary was invalid: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_invalid_boundary_samples', 0)}",
        f"- Samples skipped because a recovery/non-sweep boundary was present: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_non_sweep_boundary_samples', 0)}",
        f"- Samples skipped across recovery segment boundaries: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_segment_boundary_samples', 0)}",
        f"- Samples skipped by the NDI edge guard: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_ndi_edge_guard_samples', 0)}",
        f"- Samples skipped because of non-finite commands: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_nonfinite_command_samples', 0)}",
        f"- Samples skipped by command step limit: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_step_limit_samples', 0)}",
        f"- Samples skipped by actual/command motion mismatch: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_motion_mismatch_samples', 0)}",
        f"- Train / val / test split: {metadata['train_size']} / {metadata['val_size']} / {metadata['test_size']}",
        f"- Split ratio (train / val / test): {metadata['train_ratio']:.2f} / {metadata['val_ratio']:.2f} / {metadata['test_ratio']:.2f}",
        f"- Split strategy: {metadata['split_strategy']}",
        f"- Saved model artifact: `{pkl_path}`",
        "",
        f"- Model family: `{metadata.get('model_family', GPR_MODEL_FAMILY)}`",
        "",
        "## Trained Axis Estimators",
        "",
    ]
    for item in model_params:
        if "kernel" in item:
            lines.append(
                f"- Output {item['output_axis']}: estimator={item['estimator']}, "
                f"kernel={item['kernel']}, "
                f"log_marginal_likelihood={item['log_marginal_likelihood']:.6f}"
            )
        else:
            details = [
                f"estimator={item['estimator']}",
                f"predictive_std={item['predictive_std']:.6f}",
            ]
            if "selected_alpha" in item:
                details.append(f"selected_alpha={item['selected_alpha']:.6g}")
            if "fitted_iterations" in item:
                details.append(f"iterations={item['fitted_iterations']}")
            lines.append(
                f"- Output {item['output_axis']}: " + ", ".join(details)
            )
    lines += [
        "",
        "## Test Metrics: Delta d",
        "",
        f"- Overall MAE: {metric_delta_d['overall']['mae']:.6f}",
        f"- Overall RMSE: {metric_delta_d['overall']['rmse']:.6f}",
        f"- Overall MaxAE: {metric_delta_d['overall']['maxae']:.6f}",
        f"- Overall MedianAE: {metric_delta_d['overall']['medianae']:.6f}",
        f"- Overall P90AE: {metric_delta_d['overall']['p90ae']:.6f}",
        f"- Overall NMAE: {metric_delta_d['overall']['nmae']:.6f}",
        f"- Overall NRMSE: {metric_delta_d['overall']['nrmse']:.6f}",
        f"- Overall R2: {metric_delta_d['overall']['r2']:.6f}",
        f"- Overall Coverage@1sigma: {metric_delta_d['overall']['coverage_1sigma']:.6f}",
        f"- Overall Coverage@2sigma: {metric_delta_d['overall']['coverage_2sigma']:.6f}",
        "",
    ]
    if calibrated_metric_delta_d is not None:
        lines += [
            "## Test Metrics: Calibrated Delta d",
            "",
            f"- Overall MAE: {calibrated_metric_delta_d['overall']['mae']:.6f}",
            f"- Overall RMSE: {calibrated_metric_delta_d['overall']['rmse']:.6f}",
            f"- Overall MaxAE: {calibrated_metric_delta_d['overall']['maxae']:.6f}",
            f"- Overall MedianAE: {calibrated_metric_delta_d['overall']['medianae']:.6f}",
            f"- Overall P90AE: {calibrated_metric_delta_d['overall']['p90ae']:.6f}",
            f"- Overall NMAE: {calibrated_metric_delta_d['overall']['nmae']:.6f}",
            f"- Overall NRMSE: {calibrated_metric_delta_d['overall']['nrmse']:.6f}",
            f"- Overall R2: {calibrated_metric_delta_d['overall']['r2']:.6f}",
            f"- Overall Coverage@1sigma: {calibrated_metric_delta_d['overall']['coverage_1sigma']:.6f}",
            f"- Overall Coverage@2sigma: {calibrated_metric_delta_d['overall']['coverage_2sigma']:.6f}",
            "",
        ]
    lines += [
        "## Test Metrics: Realized Increment",
        "",
        f"- Overall MAE: {metric_realized['overall']['mae']:.6f}",
        f"- Overall RMSE: {metric_realized['overall']['rmse']:.6f}",
        f"- Overall MaxAE: {metric_realized['overall']['maxae']:.6f}",
        f"- Overall MedianAE: {metric_realized['overall']['medianae']:.6f}",
        f"- Overall P90AE: {metric_realized['overall']['p90ae']:.6f}",
        f"- Overall NMAE: {metric_realized['overall']['nmae']:.6f}",
        f"- Overall NRMSE: {metric_realized['overall']['nrmse']:.6f}",
        f"- Overall R2: {metric_realized['overall']['r2']:.6f}",
        "",
        "## Test Metrics: Next Actual q",
        "",
        f"- Overall MAE: {metric_next_q['overall']['mae']:.6f}",
        f"- Overall RMSE: {metric_next_q['overall']['rmse']:.6f}",
        f"- Overall MaxAE: {metric_next_q['overall']['maxae']:.6f}",
        f"- Overall MedianAE: {metric_next_q['overall']['medianae']:.6f}",
        f"- Overall P90AE: {metric_next_q['overall']['p90ae']:.6f}",
        f"- Overall NMAE: {metric_next_q['overall']['nmae']:.6f}",
        f"- Overall NRMSE: {metric_next_q['overall']['nrmse']:.6f}",
        f"- Overall R2: {metric_next_q['overall']['r2']:.6f}",
        "",
        "Prediction details are saved in `gpr_test_predictions.csv`.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def save_full_file_training_report(report_path, metadata, model_params, pkl_path):
    """Write a report for a model fitted with every valid input sample."""
    lines = [
        "# Residual Model Full-File Training Summary",
        "",
        f"- Source data: `{metadata['source_csv']}`",
        f"- Source sessions: `{metadata.get('source_sessions', [])}`",
        f"- Condition signature (speed, acceleration, load): `{metadata.get('condition_signature', [])}`",
        f"- Raw pose rows: {metadata['raw_rows']}",
        f"- Valid time-series samples: {metadata['valid_samples']}",
        f"- Samples fitted by the model: {metadata['train_size']}",
        f"- Declared invalid boundaries skipped: {metadata.get('data_audit', {}).get('totals', {}).get('declared_invalid_boundaries', 0)}",
        f"- Samples skipped because an adjacent boundary was invalid: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_invalid_boundary_samples', 0)}",
        f"- Samples skipped because a recovery/non-sweep boundary was present: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_non_sweep_boundary_samples', 0)}",
        f"- Samples skipped across recovery segment boundaries: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_segment_boundary_samples', 0)}",
        f"- Samples skipped by the NDI edge guard: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_ndi_edge_guard_samples', 0)}",
        f"- Samples skipped because of non-finite commands: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_nonfinite_command_samples', 0)}",
        f"- Samples skipped by command step limit: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_step_limit_samples', 0)}",
        f"- Samples skipped by actual/command motion mismatch: {metadata.get('data_audit', {}).get('totals', {}).get('skipped_motion_mismatch_samples', 0)}",
        "- Split strategy: full-file fit; no validation or held-out test split",
        "- Holdout metrics: not produced because every valid sample was used for fitting",
        f"- Saved model artifact: `{pkl_path}`",
        "",
        f"- Model family: `{metadata.get('model_family', GPR_MODEL_FAMILY)}`",
        "",
        "## Trained Axis Estimators",
        "",
    ]
    for item in model_params:
        if "kernel" in item:
            lines.append(
                f"- Output {item['output_axis']}: estimator={item['estimator']}, "
                f"kernel={item['kernel']}, "
                f"log_marginal_likelihood={item['log_marginal_likelihood']:.6f}"
            )
        else:
            details = [
                f"estimator={item['estimator']}",
                f"predictive_std={item['predictive_std']:.6f}",
            ]
            if "selected_alpha" in item:
                details.append(f"selected_alpha={item['selected_alpha']:.6g}")
            if "fitted_iterations" in item:
                details.append(f"iterations={item['fitted_iterations']}")
            lines.append(
                f"- Output {item['output_axis']}: " + ", ".join(details)
            )
    report_path.write_text("\n".join(lines), encoding="utf-8")


def print_metric_summary(title, metric_block):
    overall = metric_block["overall"]
    print(title)
    print(json.dumps(overall, indent=2))


def print_per_axis_metrics(title, metric_block):
    print(title)
    print(json.dumps(metric_block["per_axis"], indent=2))


def main():
    global GPR_OPTIMIZER_MAXITER
    parser = argparse.ArgumentParser(
        description="Train and evaluate the schema-v5 command-event residual model."
    )
    parser.add_argument(
        "--csv",
        nargs="+",
        default=None,
        help=(
            "One or more schema-v5 event CSV paths. Separate paths with spaces or commas; "
            "'all' merges every matching file and 'latest' selects only the newest. "
            "If omitted, the automatic size-ranked four-session workflow is used."
        ),
    )
    parser.add_argument(
        "--session-dir",
        default=str(SCRIPT_DIR / "gpr_sessions"),
        help="Directory used by the automatic size-ranked session workflow.",
    )
    parser.add_argument("--train-csv", nargs="+", default=None,
                        help="Explicit training CSV(s), paired with --test-csv; no size ranking.")
    parser.add_argument("--test-csv", nargs="+", default=None,
                        help="Untouched held-out CSV(s), paired with --train-csv.")
    parser.add_argument(
        "--auto-size-split",
        action="store_true",
        help="Use the largest two session CSVs for training and the smallest two for testing.",
    )
    parser.add_argument("--train-session-count", type=int, default=2)
    parser.add_argument("--test-session-count", type=int, default=2)
    parser.add_argument("--outdir", default="gpr_training_outputs", help="Output directory.")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Chronological train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Chronological validation split ratio.")
    parser.add_argument(
        "--split-mode",
        default="random",
        help="Internal training/validation split mode: chronological or random.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for GPR restarts.")
    parser.add_argument("--step-limit", type=float, default=2.0, help="Reject samples with command increments above this limit.")
    parser.add_argument(
        "--motion-mismatch-limit",
        type=float,
        default=DEFAULT_MOTION_MISMATCH_LIMIT_MM,
        help=(
            "Reject a sample when any required transition has "
            "max(abs(realized_increment - commanded_increment)) above this "
            "limit in mm. Default 0.4; use 0 to disable."
        ),
    )
    parser.add_argument(
        "--ndi-edge-guard",
        type=int,
        default=2,
        help=(
            "Exclude this many additional boundaries on both sides of every "
            "invalid/non-finite NDI boundary. Default 2."
        ),
    )
    parser.add_argument(
        "--strict-session-split",
        action="store_true",
        help=(
            "Require train/validation/test subsets to contain complete, disjoint "
            "sessions. With validation enabled, at least three sessions are required."
        ),
    )
    parser.add_argument(
        "--enable-reversal-filter",
        action="store_true",
        help="Deprecated; runtime-compatible training rejects reversal filtering.",
    )
    parser.add_argument(
        "--reversal-eps",
        type=float,
        default=1e-4,
        help="Tolerance used to audit per-axis reversal coverage.",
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
        help="How many test prediction rows to print to the console. Default 0 disables row-by-row output.",
    )
    parser.add_argument(
        "--print-selection",
        default="best",
        help="How to choose printed examples: best, worst, or random.",
    )
    parser.add_argument(
        "--train-model",
        action="store_true",
        help="Retrain the GPR model before prediction. By default the script loads an existing saved model.",
    )
    parser.add_argument(
        "--estimator-family",
        default=DEFAULT_ESTIMATOR_FAMILY,
        help=(
            "Residual estimator: hybrid (recommended: Ridge for X1 and "
            "HistGradientBoosting for Y1/X2/Y2) or gpr (legacy exact GP)."
        ),
    )
    parser.add_argument(
        "--hybrid-cv-folds",
        type=int,
        default=5,
        help=(
            "Number of blocked folds used to estimate hybrid predictive "
            "uncertainty. Default 5."
        ),
    )
    parser.add_argument(
        "--fit-all",
        action="store_true",
        help=(
            "Fit the model with every valid sample from --csv. No train/validation/test "
            "split, uncertainty calibration, or held-out metrics are produced."
        ),
    )
    parser.add_argument(
        "--gpr-restarts",
        type=int,
        default=2,
        help="Number of optimizer restarts for each GPR output axis. Lower this to train faster.",
    )
    parser.add_argument(
        "--optimizer-maxiter",
        type=int,
        default=500,
        help=(
            "Maximum L-BFGS iterations per optimizer run. The previous 50000 "
            "limit can take hours on large exact-GP datasets."
        ),
    )
    parser.add_argument(
        "--kernel-mode",
        default="auto",
        help="Kernel length-scale mode: auto, ard, or shared. Use shared for large multi-span datasets.",
    )
    parser.add_argument(
        "--feature-transform",
        default="raw",
        help=(
            "Input transform before standardization: raw or previous_realized. "
            "previous_realized replaces q_(i-1) with q_i-q_(i-1) while preserving "
            "the same 16-dimensional runtime input interface."
        ),
    )
    parser.add_argument(
        "--axis-feature-transforms",
        default=None,
        help=(
            "Optional four comma-separated transforms, one per output axis. "
            "Overrides --feature-transform. Choices: raw, previous_realized, "
            "midpoint_realized, previous_realized_command_delta."
        ),
    )
    parser.add_argument(
        "--target-outlier-z",
        type=float,
        default=0.0,
        help=(
            "Per-axis robust MAD z threshold for excluding extreme target jumps during "
            "fitting. Use 0 to disable; 10 removes only severe NDI-like jumps."
        ),
    )
    parser.add_argument(
        "--axis-target-outlier-z",
        default=None,
        help=(
            "Optional four comma-separated non-negative robust MAD z thresholds, "
            "one per output axis. Overrides --target-outlier-z. Use 0 to disable "
            "filtering for an individual axis."
        ),
    )
    parser.add_argument(
        "--warm-start-model",
        default=None,
        help=(
            "Optional compatible gpr_model.pkl whose fitted per-axis kernels are used "
            "as the initial optimizer kernels before random restarts."
        ),
    )
    parser.add_argument(
        "--freeze-warm-kernel",
        action="store_true",
        help=(
            "Reuse --warm-start-model fitted kernels without hyperparameter "
            "optimization. Useful for a fast, deterministic refit after a feature "
            "transform or robust target cleanup."
        ),
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=6000,
        help="Maximum fitted samples after coverage-aware downsampling; default 6000.",
    )
    parser.add_argument(
        "--subsample-mode",
        default="diverse",
        help="Training downsampling mode when max-train-samples is active: diverse or uniform.",
    )
    parser.add_argument(
        "--heartbeat-seconds",
        type=float,
        default=15.0,
        help="How often to print training heartbeat updates while one output axis is fitting.",
    )
    parser.add_argument(
        "--model-name",
        default="gpr_model.pkl",
        help="Saved runtime-compatible command-event artifact filename.",
    )
    parser.add_argument(
        "--calibrate-std",
        action="store_true",
        help="Use the validation split to calibrate pred_std, then report calibrated test metrics.",
    )
    parser.add_argument(
        "--error-threshold",
        type=float,
        default=None,
        help="Single absolute error threshold kept for backward compatibility. Prefer --error-thresholds.",
    )
    parser.add_argument(
        "--error-thresholds",
        default="0.1,0.2,0.3",
        help="Comma-separated absolute error thresholds used to report the fraction of predictions within tolerance.",
    )
    args = parser.parse_args()
    explicit_file_split = bool(args.train_csv or args.test_csv)
    if explicit_file_split:
        if not args.train_csv or not args.test_csv:
            raise ValueError("Provide both --train-csv and --test-csv.")
        if args.csv or args.auto_size_split or args.fit_all:
            raise ValueError("Explicit --train-csv/--test-csv cannot use --csv, --auto-size-split or --fit-all.")
    estimator_family = parse_estimator_family(args.estimator_family)
    if args.optimizer_maxiter <= 0:
        raise ValueError("--optimizer-maxiter must be a positive integer.")
    if args.ndi_edge_guard < 0:
        raise ValueError("--ndi-edge-guard must be non-negative.")
    if args.motion_mismatch_limit < 0.0:
        raise ValueError("--motion-mismatch-limit must be non-negative.")
    if args.hybrid_cv_folds < 2:
        raise ValueError("--hybrid-cv-folds must be at least 2.")
    feature_transform = parse_feature_transform(args.feature_transform)
    axis_feature_transforms = (
        None
        if args.axis_feature_transforms is None
        else parse_axis_feature_transforms(
            args.axis_feature_transforms,
            fallback_transform=feature_transform,
        )
    )
    if args.target_outlier_z < 0.0:
        raise ValueError("--target-outlier-z must be non-negative.")
    axis_target_outlier_z = (
        None
        if args.axis_target_outlier_z is None
        else parse_axis_target_outlier_z(
            args.axis_target_outlier_z,
            fallback_z=args.target_outlier_z,
        )
    )
    if args.freeze_warm_kernel and not args.warm_start_model:
        raise ValueError("--freeze-warm-kernel requires --warm-start-model.")
    if args.warm_start_model and estimator_family != GPR_MODEL_FAMILY:
        raise ValueError("--warm-start-model is supported only by --estimator-family gpr.")
    if args.fit_all and not args.csv:
        raise ValueError("--fit-all requires one or more explicit --csv files.")
    if args.fit_all and args.auto_size_split:
        raise ValueError("--fit-all cannot be combined with --auto-size-split.")
    if args.fit_all and args.calibrate_std:
        raise ValueError("--fit-all cannot use --calibrate-std because there is no validation split.")
    if args.fit_all and not args.train_model:
        raise ValueError("--fit-all requires --train-model.")
    GPR_OPTIMIZER_MAXITER = int(args.optimizer_maxiter)
    error_thresholds = parse_error_thresholds(args.error_thresholds)
    if args.error_threshold is not None and args.error_threshold not in error_thresholds:
        error_thresholds = sorted(error_thresholds + [args.error_threshold])

    if args.auto_size_split and args.csv:
        raise ValueError("Use either --auto-size-split/--session-dir or --csv, not both.")
    auto_size_split = bool(not explicit_file_split and (args.auto_size_split or not args.csv))
    train_csv_paths = []
    test_csv_paths = []
    ignored_csv_paths = []
    if explicit_file_split:
        train_csv_paths = resolve_csv_paths(args.train_csv)
        test_csv_paths = resolve_csv_paths(args.test_csv)
        if set(train_csv_paths) & set(test_csv_paths):
            raise ValueError("Explicit training and test files must be disjoint.")
        csv_paths = train_csv_paths + test_csv_paths
    elif auto_size_split:
        train_csv_paths, test_csv_paths, ignored_csv_paths = (
            split_session_files_by_size(
                args.session_dir,
                train_file_count=args.train_session_count,
                test_file_count=args.test_session_count,
            )
        )
        csv_paths = train_csv_paths + test_csv_paths
        print("Automatic session split by CSV file size:")
        for label, paths in (("TRAIN", train_csv_paths), ("TEST", test_csv_paths)):
            for path in paths:
                print(f"  {label}: {path.name} ({path.stat().st_size} bytes)")
        for path in ignored_csv_paths:
            print(f"  IGNORED: {path.name} ({path.stat().st_size} bytes)")
    else:
        csv_paths = resolve_csv_paths(args.csv)
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    model_path = outdir / args.model_name
    span_steps = parse_span_steps(args.span_steps)
    filter_reversals = args.enable_reversal_filter

    if auto_size_split or explicit_file_split:
        training_pool, training_source_metadata = build_samples_from_csvs(
            train_csv_paths,
            step_limit=args.step_limit,
            motion_mismatch_limit=args.motion_mismatch_limit,
            span_steps=span_steps,
            filter_reversals=filter_reversals,
            reversal_eps=args.reversal_eps,
            allow_mixed_calibration=True,
            ndi_edge_guard=args.ndi_edge_guard,
            model_format_version=MODEL_FORMAT_VERSION,
        )
        test_samples, test_source_metadata = build_samples_from_csvs(
            test_csv_paths,
            step_limit=args.step_limit,
            motion_mismatch_limit=args.motion_mismatch_limit,
            span_steps=span_steps,
            filter_reversals=filter_reversals,
            reversal_eps=args.reversal_eps,
            allow_mixed_calibration=True,
            ndi_edge_guard=args.ndi_edge_guard,
            model_format_version=MODEL_FORMAT_VERSION,
        )
        source_metadata = combine_source_metadata(
            training_source_metadata, test_source_metadata
        )
        if set(training_source_metadata["session_ids"]) & set(test_source_metadata["session_ids"]):
            raise ValueError("Training and held-out test SessionId values must be disjoint.")
        if args.calibrate_std:
            train_samples, val_samples = split_training_validation_samples(
                training_pool,
                val_ratio=args.val_ratio,
                split_mode=args.split_mode,
                seed=args.seed,
            )
        else:
            train_samples = list(training_pool)
            val_samples = []
        samples = list(training_pool) + list(test_samples)
        split_strategy = ("explicit_file_split" if explicit_file_split
                          else "largest_files_train_smallest_files_test")
    else:
        samples, source_metadata = build_samples_from_csvs(
            csv_paths,
            step_limit=args.step_limit,
            motion_mismatch_limit=args.motion_mismatch_limit,
            span_steps=span_steps,
            filter_reversals=filter_reversals,
            reversal_eps=args.reversal_eps,
            ndi_edge_guard=args.ndi_edge_guard,
            model_format_version=MODEL_FORMAT_VERSION,
        )
        training_source_metadata = source_metadata
        if (
            args.strict_session_split
            and not args.fit_all
            and len(source_metadata["session_ids"]) < 2
        ):
            raise ValueError(
                "--strict-session-split needs at least two independent SessionId "
                "values; a single CSV/session cannot provide an independent test set."
            )
        if args.fit_all:
            train_samples = list(samples)
            val_samples = []
            test_samples = []
            split_strategy = "full_file_fit_no_holdout"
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
    print_data_audit(source_metadata["data_audit"])
    if len(samples) < 10:
        raise RuntimeError("Not enough valid samples were constructed from the CSV.")
    calibration_version = training_source_metadata["calibration_version"]
    if source_metadata.get("mixed_calibration"):
        print(
            "WARNING: selected sessions contain different CalibrationVersion values: "
            f"{source_metadata['calibration_versions']}. "
            "This is a cross-calibration generalization experiment; the saved artifact "
            "is tagged as mixed and is not directly runtime-deployable under a single "
            "strict calibration signature."
        )

    write_dataset_csv(samples, outdir / "gpr_dataset_full.csv")
    write_dataset_csv(train_samples, outdir / "gpr_train_dataset.csv")
    write_dataset_csv(val_samples, outdir / "gpr_val_dataset.csv")
    write_dataset_csv(test_samples, outdir / "gpr_test_dataset.csv")

    x_train = np.asarray([s["features"] for s in train_samples], dtype=float)
    x_val = np.asarray([s["features"] for s in val_samples], dtype=float)
    x_test = np.asarray([s["features"] for s in test_samples], dtype=float)
    y_train = np.asarray([s["target_delta_d"] for s in train_samples], dtype=float)
    y_val = np.asarray([s["target_delta_d"] for s in val_samples], dtype=float)
    y_test = np.asarray([s["target_delta_d"] for s in test_samples], dtype=float)

    effective_max_train_samples = 0 if args.fit_all or explicit_file_split else args.max_train_samples
    fit_indices = select_training_subset_indices(
        x_train,
        max_train_samples=effective_max_train_samples,
        seed=args.seed,
        subsample_mode=args.subsample_mode,
    )
    x_train_fit = x_train[fit_indices]
    y_train_fit = y_train[fit_indices]
    fit_train_samples = [train_samples[index] for index in fit_indices]
    fit_training_files = sorted({
        str(sample.get("source_file", "")).strip()
        for sample in fit_train_samples
        if str(sample.get("source_file", "")).strip()
    })
    fit_training_sessions = sorted({
        str(sample.get("session_id", "")).strip()
        for sample in fit_train_samples
        if str(sample.get("session_id", "")).strip()
    })
    validation_sessions = sorted({
        str(sample.get("session_id", "")).strip()
        for sample in val_samples
        if str(sample.get("session_id", "")).strip()
    })
    test_sessions = sorted({
        str(sample.get("session_id", "")).strip()
        for sample in test_samples
        if str(sample.get("session_id", "")).strip()
    })
    reversal_counts = reversal_sample_counts(fit_train_samples, args.reversal_eps)
    raw_train_count = len(train_samples)
    effective_train_count = len(fit_train_samples)
    subsample_triggered = effective_train_count != raw_train_count

    print("Training split summary:")
    print(f"  total valid samples: {len(samples)}")
    if args.fit_all:
        print("  split strategy: full-file fit; every valid sample is used for fitting")
        print("  validation/test split: disabled")
    elif explicit_file_split:
        print("  split strategy: explicitly assigned training and untouched held-out test files")
        print("  all supplied training events are used; validation is enabled only with --calibrate-std")
    elif auto_size_split:
        print(
            "  split strategy: two largest files = training pool; "
            "two smallest files = untouched held-out test"
        )
        if args.calibrate_std:
            print(
                f"  training-pool validation: {parse_split_mode(args.split_mode)} "
                f"with val_ratio={args.val_ratio:.2f}"
            )
        else:
            print("  all valid samples from both large files are used for fitting")
    else:
        print(
            f"  split mode: {parse_split_mode(args.split_mode)} "
            f"(train/val/test = {args.train_ratio:.2f}/{args.val_ratio:.2f}/"
            f"{1.0 - args.train_ratio - args.val_ratio:.2f})"
        )
    print(f"  train / val / test counts: {len(train_samples)} / {len(val_samples)} / {len(test_samples)}")
    print(f"  max_train_samples: {effective_max_train_samples} (0 means all)")
    print(f"  subsample mode: {parse_subsample_mode(args.subsample_mode)}")
    print(f"  subsample triggered: {'yes' if subsample_triggered else 'no'}")
    print(f"  effective training samples used for fitting: {effective_train_count}")
    print(f"  estimator family: {estimator_family}")

    if args.train_model:
        if np.any(reversal_counts < DEFAULT_MIN_REVERSAL_SAMPLES_PER_AXIS):
            raise RuntimeError(
                "Insufficient per-axis reversal coverage in the fitted subset: "
                f"counts={reversal_counts.tolist()}, "
                f"required={DEFAULT_MIN_REVERSAL_SAMPLES_PER_AXIS}."
            )
        initial_kernels = None
        warm_start_path = None
        if args.warm_start_model:
            warm_start_path = Path(args.warm_start_model).expanduser().resolve()
            warm_artifact = load_model_artifact(
                warm_start_path,
                expected_calibration_version=calibration_version,
                expected_condition_signature=training_source_metadata["condition_signature"],
            )
            if int(warm_artifact["format_version"]) != MODEL_FORMAT_VERSION:
                raise ValueError(
                    "A format-v8 model cannot warm-start the 32-feature format-v9 "
                    "kernel. Train v9 once without --warm-start-model."
                )
            initial_kernels = [
                clone(estimator.kernel_)
                for estimator in warm_artifact["model"].estimators_
            ]
            print(f"Warm-starting optimizer kernels from: {warm_start_path}")
        if estimator_family == HYBRID_MODEL_FAMILY:
            if axis_feature_transforms is not None:
                raise ValueError(
                    "The hybrid estimator uses one shared raw 32-feature contract; "
                    "do not pass --axis-feature-transforms."
                )
            if feature_transform != "raw":
                raise ValueError(
                    "The validated hybrid estimator requires --feature-transform raw."
                )
            model, scaler, axis_fit_sample_counts = train_axiswise_hybrid_model(
                x_train_fit,
                y_train_fit,
                seed=args.seed,
                cv_folds=args.hybrid_cv_folds,
            )
        else:
            model, scaler, axis_fit_sample_counts = train_gpr_model(
                x_train_fit,
                y_train_fit,
                seed=args.seed,
                n_restarts=args.gpr_restarts,
                heartbeat_seconds=args.heartbeat_seconds,
                kernel_mode=args.kernel_mode,
                max_train_samples=0,
                subsample_mode=args.subsample_mode,
                feature_transform=feature_transform,
                target_outlier_z=args.target_outlier_z,
                axis_feature_transforms=axis_feature_transforms,
                axis_target_outlier_z=axis_target_outlier_z,
                initial_kernels=initial_kernels,
                freeze_initial_kernels=args.freeze_warm_kernel,
            )
        artifact = make_model_artifact(
            model=model,
            scaler=scaler,
            training_file=fit_training_files,
            calibration_version=calibration_version,
            reversal_counts=reversal_counts,
            source_sessions=fit_training_sessions,
            condition_signature=training_source_metadata["condition_signature"],
            calibration_versions=training_source_metadata["calibration_versions"],
        )
        artifact["feature_transform"] = feature_transform
        artifact["target_outlier_z"] = float(args.target_outlier_z)
        artifact["axis_feature_transforms"] = list(
            getattr(
                model,
                "axis_feature_transforms_",
                [feature_transform] * AXIS_COUNT,
            )
        )
        artifact["axis_target_outlier_z"] = list(
            getattr(
                model,
                "axis_target_outlier_z_",
                [float(args.target_outlier_z)] * AXIS_COUNT,
            )
        )
        artifact["axis_fit_sample_counts"] = axis_fit_sample_counts
        artifact["warm_start_model"] = (
            None if warm_start_path is None else str(warm_start_path)
        )
        artifact["warm_start_kernel_frozen"] = bool(args.freeze_warm_kernel)
        artifact["ndi_edge_guard"] = int(args.ndi_edge_guard)
        artifact["motion_mismatch_limit_mm"] = float(
            args.motion_mismatch_limit
        )
        artifact["strict_session_split"] = bool(args.strict_session_split)
        artifact["estimator_family"] = estimator_family
        artifact["hybrid_cv_folds"] = (
            int(args.hybrid_cv_folds)
            if estimator_family == HYBRID_MODEL_FAMILY
            else None
        )
        joblib.dump(artifact, model_path)
        print(f"Trained and saved model artifact: {model_path}")
    else:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Saved model artifact not found: {model_path}\n"
                "Run once with --train-model to create it."
            )
        model, scaler = load_model_bundle(
            model_path,
            expected_calibration_version=calibration_version,
            expected_condition_signature=training_source_metadata["condition_signature"],
        )
        if hasattr(scaler, "n_features_in_") and scaler.n_features_in_ != x_test.shape[1]:
            raise ValueError(
                f"Loaded model expects {scaler.n_features_in_} input features, "
                f"but the current dataset has {x_test.shape[1]}.\n"
                "Run once with --train-model to rebuild the model for the current span-step configuration."
            )
        print(f"Loaded existing model artifact: {model_path}")

    active_model_family = str(
        getattr(model, "model_family_", GPR_MODEL_FAMILY)
    ).strip().lower()

    if args.fit_all:
        model_params, scaler_info = extract_model_parameters(model, scaler)
        raw_rows = source_metadata["data_audit"]["totals"]["boundary_rows"]
        metadata = {
            "source_csv": source_metadata["source_files"],
            "source_sessions": source_metadata["session_ids"],
            "auto_size_split": False,
            "explicit_file_split": False,
            "full_file_fit": True,
            "training_csv": [str(path) for path in csv_paths],
            "test_csv": [],
            "ignored_csv": [],
            "fit_training_files": fit_training_files,
            "fit_training_sessions": fit_training_sessions,
            "validation_sessions": [],
            "test_sessions": [],
            "raw_rows": raw_rows,
            "prepared_event_rows": source_metadata["data_audit"]["totals"].get("prepared_event_rows", 0),
            "valid_samples": len(samples),
            "data_audit": source_metadata["data_audit"],
            "train_size": len(train_samples),
            "val_size": 0,
            "test_size": 0,
            "train_ratio": 1.0,
            "val_ratio": 0.0,
            "test_ratio": 0.0,
            "split_strategy": split_strategy,
            "training_validation_split_mode": None,
            "seed": args.seed,
            "step_limit": args.step_limit,
            "ndi_edge_guard": int(args.ndi_edge_guard),
            "motion_mismatch_limit_mm": float(args.motion_mismatch_limit),
            "strict_session_split": bool(args.strict_session_split),
            "data_schema_version": DATA_SCHEMA_VERSION,
            "sample_mode": SAMPLE_MODE,
            "model_format_version": MODEL_FORMAT_VERSION,
            "model_family": active_model_family,
            "predictive_std_source": str(
                getattr(model, "predictive_std_source_", "native_gpr")
            ),
            "calibration_version": calibration_version,
            "calibration_versions": source_metadata["calibration_versions"],
            "mixed_calibration": source_metadata["mixed_calibration"],
            "condition_signature": source_metadata["condition_signature"],
            "reversal_sample_counts": reversal_counts.tolist(),
            "span_steps": span_steps,
            "filter_reversals": filter_reversals,
            "reversal_eps": args.reversal_eps,
            "model_bundle_path": str(model_path),
            "subsample_mode": parse_subsample_mode(args.subsample_mode),
            "max_train_samples": 0,
            "feature_transform": feature_transform,
            "target_outlier_z": float(args.target_outlier_z),
            "axis_feature_transforms": list(
                getattr(
                    model,
                    "axis_feature_transforms_",
                    [feature_transform] * AXIS_COUNT,
                )
            ),
            "axis_target_outlier_z": list(
                getattr(
                    model,
                    "axis_target_outlier_z_",
                    [float(args.target_outlier_z)] * AXIS_COUNT,
                )
            ),
            "axis_fit_sample_counts": axis_fit_sample_counts,
            "warm_start_model": (
                None if warm_start_path is None else str(warm_start_path)
            ),
            "warm_start_kernel_frozen": bool(args.freeze_warm_kernel),
            "error_thresholds": error_thresholds,
            "std_calibration_enabled": False,
            "std_calibration_split": None,
            "std_calibration_scale": None,
        }
        with (outdir / "gpr_metrics.json").open("w", encoding="utf-8") as stream:
            json.dump(
                {
                    "metadata": metadata,
                    "scaler": scaler_info,
                    "model_parameters": model_params,
                    "test_metrics_delta_d": None,
                    "test_metrics_realized_increment": None,
                    "test_metrics_next_q": None,
                    "test_metrics_by_file": {},
                },
                stream,
                indent=2,
            )
        with (outdir / "gpr_model_parameters.json").open("w", encoding="utf-8") as stream:
            json.dump(
                {"scaler": scaler_info, "model_parameters": model_params},
                stream,
                indent=2,
            )
        save_full_file_training_report(
            outdir / "gpr_report.md",
            metadata,
            model_params,
            model_path.name,
        )
        print(f"Source CSVs: {', '.join(str(path) for path in csv_paths)}")
        print(f"Valid samples fitted: {len(fit_train_samples)}")
        print("Validation/test metrics: disabled in --fit-all mode")
        print(f"Model artifact: {model_path}")
        print(f"Outputs saved to: {outdir}")
        return

    if val_samples:
        pred_delta_d_val, pred_std_val = predict_with_uncertainty(
            model, scaler, x_val
        )
    else:
        pred_delta_d_val = np.empty((0, AXIS_COUNT), dtype=float)
        pred_std_val = np.empty((0, AXIS_COUNT), dtype=float)
    pred_delta_d, pred_std = predict_with_uncertainty(model, scaler, x_test)

    calibrated_pred_std = None
    calibrated_metric_delta_d = None
    std_calibration_scale = None
    if args.calibrate_std:
        std_calibration_scale = compute_std_calibration_scale(y_val, pred_delta_d_val, pred_std_val)
        calibrated_pred_std = apply_std_calibration(pred_std, std_calibration_scale)
        calibrated_metric_delta_d = make_metric_block(
            y_test,
            pred_delta_d,
            calibrated_pred_std,
            error_thresholds=error_thresholds,
        )
        calibration_sessions = sorted({
            str(sample.get("session_id", "")).strip()
            for sample in val_samples
            if str(sample.get("session_id", "")).strip()
        })
        persist_std_calibration(
            model_path,
            std_calibration_scale,
            calibration_sessions,
            calibration_split="validation",
            expected_calibration_version=calibration_version,
            expected_condition_signature=training_source_metadata["condition_signature"],
        )
        print(
            "Persisted validation std calibration in model artifact: "
            f"scale={np.asarray(std_calibration_scale).tolist()}"
        )

    true_realized = np.asarray([s["realized_increment"] for s in test_samples], dtype=float)
    pred_realized = np.asarray([s["du_k"] for s in test_samples], dtype=float) - pred_delta_d
    true_next_q = np.asarray([s["q_act_next"] for s in test_samples], dtype=float)
    pred_next_q = np.asarray([s["q_act_current"] for s in test_samples], dtype=float) + pred_realized

    metric_delta_d = make_metric_block(y_test, pred_delta_d, pred_std, error_thresholds=error_thresholds)
    metric_realized = make_metric_block(
        true_realized,
        pred_realized,
        error_thresholds=error_thresholds,
    )
    metric_next_q = make_metric_block(true_next_q, pred_next_q, error_thresholds=error_thresholds)
    test_metrics_by_file = make_metrics_by_source_file(
        test_samples,
        pred_delta_d,
        pred_std,
        error_thresholds=error_thresholds,
    )

    total_split_samples = max(
        len(train_samples) + len(val_samples) + len(test_samples), 1
    )
    effective_train_ratio = len(train_samples) / total_split_samples
    effective_val_ratio = len(val_samples) / total_split_samples
    effective_test_ratio = len(test_samples) / total_split_samples

    model_params, scaler_info = extract_model_parameters(model, scaler)

    metrics = {
        "metadata": {
            "source_csv": source_metadata["source_files"],
            "source_sessions": source_metadata["session_ids"],
            "auto_size_split": auto_size_split,
            "explicit_file_split": explicit_file_split,
            "training_csv": [str(path) for path in train_csv_paths],
            "test_csv": [str(path) for path in test_csv_paths],
            "ignored_csv": [str(path) for path in ignored_csv_paths],
            "fit_training_files": fit_training_files,
            "fit_training_sessions": fit_training_sessions,
            "validation_sessions": validation_sessions,
            "test_sessions": test_sessions,
            "raw_rows": source_metadata["data_audit"]["totals"]["boundary_rows"],
            "prepared_event_rows": source_metadata["data_audit"]["totals"].get("prepared_event_rows", 0),
            "valid_samples": len(samples),
            "data_audit": source_metadata["data_audit"],
            "train_size": len(train_samples),
            "val_size": len(val_samples),
            "test_size": len(test_samples),
            "train_ratio": effective_train_ratio,
            "val_ratio": effective_val_ratio,
            "test_ratio": effective_test_ratio,
            "split_strategy": split_strategy,
            "training_validation_split_mode": (parse_split_mode(args.split_mode)
                                               if not explicit_file_split or args.calibrate_std else None),
            "seed": args.seed,
            "step_limit": args.step_limit,
            "ndi_edge_guard": int(args.ndi_edge_guard),
            "motion_mismatch_limit_mm": float(args.motion_mismatch_limit),
            "strict_session_split": bool(args.strict_session_split),
            "data_schema_version": DATA_SCHEMA_VERSION,
            "sample_mode": SAMPLE_MODE,
            "model_format_version": MODEL_FORMAT_VERSION,
            "model_family": active_model_family,
            "predictive_std_source": str(
                getattr(model, "predictive_std_source_", "native_gpr")
            ),
            "calibration_version": calibration_version,
            "calibration_versions": source_metadata["calibration_versions"],
            "mixed_calibration": source_metadata["mixed_calibration"],
            "condition_signature": source_metadata["condition_signature"],
            "reversal_sample_counts": reversal_counts.tolist(),
            "span_steps": span_steps,
            "filter_reversals": filter_reversals,
            "reversal_eps": args.reversal_eps,
            "model_bundle_path": str(model_path),
            "subsample_mode": parse_subsample_mode(args.subsample_mode),
            "error_thresholds": error_thresholds,
            "std_calibration_enabled": bool(args.calibrate_std),
            "std_calibration_split": "val" if args.calibrate_std else None,
            "std_calibration_scale": None if std_calibration_scale is None else np.asarray(std_calibration_scale).tolist(),
        },
        "scaler": scaler_info,
        "model_parameters": model_params,
        "test_metrics_delta_d": metric_delta_d,
        "test_metrics_realized_increment": metric_realized,
        "test_metrics_next_q": metric_next_q,
        "test_metrics_by_file": test_metrics_by_file,
    }
    if calibrated_metric_delta_d is not None:
        metrics["test_metrics_calibrated_delta_d"] = calibrated_metric_delta_d

    with (outdir / "gpr_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with (outdir / "gpr_model_parameters.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "scaler": scaler_info,
                "model_parameters": model_params,
            },
            f,
            indent=2,
        )

    write_prediction_csv(test_samples, pred_delta_d, pred_std, outdir / "gpr_test_predictions.csv")
    save_report(
        outdir / "gpr_report.md",
        metrics["metadata"],
        model_params,
        metric_delta_d,
        metric_realized,
        metric_next_q,
        model_path.name,
        calibrated_metric_delta_d=calibrated_metric_delta_d,
    )

    print(f"Source CSVs: {', '.join(str(path) for path in csv_paths)}")
    print(f"Span steps: {span_steps}")
    print(f"Reversal filter: {filter_reversals} (eps={args.reversal_eps})")
    print(f"Valid samples: {len(samples)}")
    print(f"Train / val / test: {len(train_samples)} / {len(val_samples)} / {len(test_samples)}")
    print(f"Model artifact: {model_path}")
    print_metric_summary("Test delta d overall metrics:", metric_delta_d)
    print_per_axis_metrics("Test delta d per-axis metrics:", metric_delta_d)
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
    if calibrated_metric_delta_d is not None:
        print_metric_summary("Test calibrated delta d overall metrics:", calibrated_metric_delta_d)
        print_per_axis_metrics("Test calibrated delta d per-axis metrics:", calibrated_metric_delta_d)
    if args.print_limit > 0:
        print_prediction_rows(
            test_samples,
            pred_delta_d,
            limit=args.print_limit,
            selection_mode=args.print_selection,
            seed=args.seed,
        )
    print(f"Outputs saved to: {outdir}")


if __name__ == "__main__":
    main()
