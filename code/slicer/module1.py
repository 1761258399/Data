# Slicer discovers every .py in this directory as a separate loadable module.
# Keep helpers below module1Lib while preserving their import/pickle names.
import os
import sys

_module1_lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'module1Lib')
if _module1_lib not in sys.path:
    sys.path.insert(0, _module1_lib)

from module1_experiment_ui import ExperimentToolsMixin
from module1_paper_runtime import PaperRuntimeMixin, calibration_partition
from module1_study import validate_reference_model, release_sources
from module1_experiments import atomic_json, condition_key, sha256_file, validate_axis_component_strength_bundle
from module1_learning import (EventLearning, PhysicalEventMemory, TaskActiveEventSampler, p2_move_duration, p2_causal_features, p2_physical_basis, p2_fit_physical_mean, p2_physical_mean, gpr_optimizer_global, P2_MEMORY_VERSION, P2_DEFAULT_RADII_MM, P2_FEATURE_COUNT, P2_FEATURE_ORDER)
import logging
import csv
import hashlib
import glob
import time
import threading
import queue
from module1_transactions import CommandPlan, CommandLedger, SerialTransport
import vtk
import numpy as np
import math
import qt
import ctk
import json
import scipy
import slicer
import joblib
import shutil
from module1_runtime import RunLifecycle, FinalSampler, AttemptJournal, PoseBoundaryCollector
from slicer.ScriptedLoadableModule import *
from slicer.util import VTKObservationMixin
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler
from scipy.optimize import least_squares, minimize_scalar
from scipy.spatial.transform import Rotation as R
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize
import warnings
from dataclasses import replace
from collections import deque
from module1_control import ControlProfile
from sklearn.exceptions import ConvergenceWarning
from scipy.linalg import solve_continuous_are
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel, Matern
from module1_calibration import (GeometryConfig, matrix_array, validate_rigid,
    platform_pose, base_frame_from_pose, solve_calibration, refine_position_calibration,
    register_points, calibration_document, parse_calibration_document,
    atomic_save_calibration, jacobian_diagnostics, numerical_jacobian, closure_metrics,
    parse_fixed_tool_reference, calibration_ready)
# --- 依赖库检查 ---
try:
    import sklearn

    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("警告: 未找到sklearn库")

try:
    import serial
    import serial.tools.list_ports

    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False
    print("警告: 未找到pyserial库，串口功能将不可用")

try:
    import cv2

    if hasattr(cv2, 'calibrateRobotWorldHandEye'):
        CV2_AVAILABLE = True
    else:
        CV2_AVAILABLE = False
        print("警告: 找到了cv2库, 但缺少 'calibrateRobotWorldHandEye' (contrib 功能)。")
except ImportError:
    CV2_AVAILABLE = False
    print("提示: OpenCV 未安装；全位姿标定使用随包 SciPy 求解器。")

try:
    from sksurgerynditracker.nditracker import NDITracker

    NDI_AVAILABLE = True
except ImportError:
    NDI_AVAILABLE = False
    print("警告: 未找到sksurgerynditracker库，NDI跟踪功能将不可用")

geometry_config = GeometryConfig()
# Compatibility alias: only dedicated calibration commits update these together.
dz = geometry_config.dz_mm



def calculateT_CD(x1, y1, x2, y2):
    """Rotation using the same frozen geometry as calibration, IK and features."""
    result = platform_pose([x1, y1, x2, y2], geometry_config)
    result[:3, 3] = 0.
    return result


def calculateT_CD_opt(x1, y1, x2, y2, dz_val):
    """Dedicated optimization evaluates a candidate without changing runtime geometry."""
    candidate = geometry_config.calibrated(dz_val, 'optimization_candidate')
    result = platform_pose([x1, y1, x2, y2], candidate)
    result[:3, 3] = 0.
    return result


def forward_kinematics_opt(axis_state, base_to_tip_calibration, dz_val):
    """
    [新增] 专门用于优化的正运动学函数
    """
    x1, y1, x2, y2 = axis_state

    T_CD = calculateT_CD_opt(x1, y1, x2, y2, dz_val)

    translation1 = np.eye(4)
    translation1[:3, 3] = [x2, y2, 0]

    # 从标定矩阵获取 Tool (注意：这里直接使用矩阵，不做偏移假设，与 forward_kinematics 保持逻辑对齐)
    # 在原始 FK 中： translation2_platform_to_tip = base_to_tip (translation part)
    # 并且不减去 [0,0,30]

    tool_matrix_vtk = base_to_tip_calibration
    T_Platform_to_Tip = np.eye(4)
    for r in range(4):
        for c in range(4):
            T_Platform_to_Tip[r, c] = tool_matrix_vtk.GetElement(r, c)

    composite_matrix_base = translation1 @ T_CD @ T_Platform_to_Tip

    return composite_matrix_base[:3, 3]  # 返回 Base 下的位置


def IK(P, n):
    """
    根据目标点P和方向n，计算逆运动学解 (x1, y1, x2, y2)
    """
    n = np.array(n)
    P = np.array(P)

    norm_n = np.linalg.norm(n)
    if norm_n < 1e-9:
        print("错误: IK方向向量为零向量")
        return 0, 0, 0, 0
    n_norm = n / norm_n

    if abs(n_norm[2]) < 1e-6:
        print("错误: IK方向向量的z分量过小，无法求解")
        return 0, 0, 0, 0

    q = -P[2] / n_norm[2]
    p = (-dz - P[2]) / n_norm[2]

    x1 = P[0] + n_norm[0] * p
    y1 = P[1] + n_norm[1] * p
    x2 = P[0] + n_norm[0] * q
    y2 = P[1] + n_norm[1] * q

    return x1, y1, x2, y2


def IK_checked(P, n):
    """Return a finite IK solution or raise instead of using a zero sentinel."""
    P = np.asarray(P, dtype=float).reshape(3)
    n = np.asarray(n, dtype=float).reshape(3)
    if not np.all(np.isfinite(P)) or not np.all(np.isfinite(n)):
        raise ValueError("IK input contains a non-finite value")
    norm_n = float(np.linalg.norm(n))
    if norm_n < 1e-9:
        raise ValueError("IK direction vector is zero")
    if abs(float(n[2]) / norm_n) < 1e-6:
        raise ValueError("IK direction is parallel to the mechanism plane")
    solution = np.asarray(IK(P, n), dtype=float)
    if solution.shape != (4,) or not np.all(np.isfinite(solution)):
        raise ValueError("IK did not return a finite four-axis solution")
    return solution


# ===========================================================================
# GPR sweep trajectory (v3): uniform-marginal "seesaw" lattice carrier.
#
# v2 used one sine per axis with slow phase modulation.  That carrier is an
# arcsine distribution: it spends most of its time near +-limit and leaves the
# middle of the workspace coarse, and with only 4000 commands it reached about
# 64% of the aligned 5-mm 4-D cells.
#
# v3 uses a piecewise-linear carrier whose position density over [-limit, limit]
# is exactly uniform.  The two halves of the range are crossed at two different
# speeds and the fast/slow pairing is mirrored between the rising and the
# falling branch, which keeps the density uniform while producing a spread of
# per-command increments instead of a single value.  The four axes run at
# mutually incommensurate rates chosen per session, so the joint
# (X1, Y1, X2, Y2) flow fills the whole 4-D box - including every combination of
# "upper stage towards +X/-Y while lower stage goes towards -X/+Y" - instead of
# collapsing onto a low-dimensional curve.
#
# Properties enforced by construction:
#   * |target| <= position_limit on every axis (the wave is bounded by 1);
#   * the evaluated design is rejected unless every commanded |dq| stays inside
#     the increment limit, so the dispatch clamp remains a safety net that is
#     not expected to trigger;
#   * fast_fraction = 0.25 on all axes reduces the carrier to the symmetric
#     triangle wave, i.e. the shape with the lowest possible peak slope and
#     therefore the best workspace coverage per command.
# ===========================================================================

GPR_SWEEP_V3_GENERATOR = 'uniform_seesaw_lattice_v6'
GPR_SWEEP_V3_PHASE_QUANTISATION = 1024
GPR_SWEEP_V3_MIN_STAGE_RATE_GAP_HZ = 0.020
GPR_SWEEP_V3_FILL_FRACTION = 0.10
GPR_SWEEP_V3_FILL_DITHER = 2
# v5 = v4 plus hard post-refinement rate-gap validation and true set-union
# coverage in the ramp/steady coarse screen.  The version bump keeps sessions
# produced by the earlier scoring behavior distinguishable in recorded data.


def gpr_sweep_v3_slope_peak(fast_fraction):
    """Peak |dx/du| of the carrier over one cycle (u in turns, x in half-ranges)."""
    p = float(np.clip(fast_fraction, 0.05, 0.25))
    return 1.0 / p


def gpr_sweep_v3_rate_cap_hz(
    fast_fraction, increment_limit_mm, position_limit_mm, virtual_dt_s
):
    """Axis rate (cycles/s) whose fastest segment stays inside the step limit."""
    slope = gpr_sweep_v3_slope_peak(fast_fraction)
    return float(
        increment_limit_mm
        / (float(position_limit_mm) * slope * float(virtual_dt_s))
    )


def gpr_sweep_v3_stage_rate_gap_is_valid(
    axis_rate_hz, min_stage_rate_gap_hz=GPR_SWEEP_V3_MIN_STAGE_RATE_GAP_HZ
):
    """Return whether both X/Y stage pairs meet the minimum rate separation."""
    rates = np.asarray(axis_rate_hz, dtype=float).reshape(4)
    min_gap = max(float(min_stage_rate_gap_hz), 0.0)
    if not np.all(np.isfinite(rates)):
        return False
    return bool(
        abs(float(rates[0] - rates[1])) + 1e-12 >= min_gap
        and abs(float(rates[2] - rates[3])) + 1e-12 >= min_gap
    )


def gpr_sweep_v3_wave(u, fast_fraction):
    """Piecewise-linear carrier with an exactly uniform position density.

    ``u`` is the phase in turns.  The lower half of the range is crossed in
    ``fast_fraction`` of a cycle on the rising branch and the upper half on the
    falling branch, and vice versa for the remaining time; because the dwell
    times of the two branches add up to the same amount on both halves, the
    visited positions are uniformly distributed over [-1, 1].
    """
    p = float(np.clip(fast_fraction, 0.05, 0.25))
    q = 0.5 - p
    u = np.asarray(u, dtype=float)
    u = u - np.floor(u)
    return np.where(
        u < p,
        -1.0 + u / p,
        np.where(
            u < 0.5,
            (u - p) / q,
            np.where(
                u < 0.5 + p,
                1.0 - (u - 0.5) / p,
                -(u - 0.5 - p) / q,
            ),
        ),
    )


def gpr_sweep_v3_envelope(times, ramp_s):
    """Smooth start so the nominal path leaves the home pose smoothly."""
    r = np.clip(
        np.asarray(times, dtype=float) / max(float(ramp_s), 1e-6), 0.0, 1.0
    )
    return r * r * (3.0 - 2.0 * r)


def gpr_sweep_v3_targets(
    times,
    axis_rate_hz,
    axis_phase_rad,
    fast_fraction,
    position_limit_mm,
    ramp_s,
):
    """Nominal v3 sweep target (mm) for the given virtual times."""
    times = np.maximum(np.asarray(times, dtype=float).reshape(-1), 0.0)
    rates = np.asarray(axis_rate_hz, dtype=float).reshape(4)
    phases_turns = np.asarray(axis_phase_rad, dtype=float).reshape(4) / (
        2.0 * np.pi
    )
    fast = np.asarray(fast_fraction, dtype=float).reshape(4)
    u = np.mod(
        phases_turns[None, :] + times[:, None] * rates[None, :], 1.0
    )
    wave = np.empty_like(u)
    for axis in range(4):
        wave[:, axis] = gpr_sweep_v3_wave(u[:, axis], fast[axis])
    envelope = gpr_sweep_v3_envelope(times, ramp_s)
    limit = float(position_limit_mm)
    return np.clip(limit * envelope[:, None] * wave, -limit, limit)


def gpr_sweep_v3_bin_indices(targets, position_limit_mm, bins):
    """Aligned grid cell index per axis, identical to the v2 coverage metric."""
    limit = max(float(position_limit_mm), 1e-9)
    bins = max(int(bins), 2)
    index = np.floor(
        (np.asarray(targets, dtype=float) + limit) / (2.0 * limit) * bins
    )
    return np.clip(index.astype(np.int64), 0, bins - 1)


def gpr_sweep_v3_metrics(
    targets, position_limit_mm, bins, increment_limit_mm
):
    """Coverage, combination and command-richness metrics of one nominal path."""
    targets = np.asarray(targets, dtype=float).reshape(-1, 4)
    limit = max(float(position_limit_mm), 1e-9)
    bins = max(int(bins), 2)
    increment_limit = max(float(increment_limit_mm), 1e-9)
    metrics = {}

    index = gpr_sweep_v3_bin_indices(targets, limit, bins)
    counts = np.bincount(
        np.ravel_multi_index(index.T, (bins,) * 4), minlength=bins ** 4
    )
    occupied = int(np.count_nonzero(counts))
    total_cells = float(bins ** 4)
    nonzero = counts[counts > 0].astype(float)
    probabilities = nonzero / max(float(counts.sum()), 1.0)
    entropy = float(-np.sum(probabilities * np.log(probabilities)))
    metrics.update({
        'bins_per_axis': int(bins),
        'cells': occupied,
        'cells_total': int(bins ** 4),
        'coverage_fraction': float(occupied / total_cells),
        'cell_min_count': int(nonzero.min()) if nonzero.size else 0,
        'entropy': entropy,
        'entropy_normalized': (
            float(entropy / np.log(total_cells)) if total_cells > 1.0 else 0.0
        ),
    })

    # Combination coverage of the two stages: 3x3 regions per stage -> 81 pairs
    # (for example "upper stage towards +X while lower stage towards -X").
    region = np.clip(
        np.floor((targets + limit / 3.0) / (2.0 * limit / 3.0)).astype(np.int64)
        + 1,
        0,
        2,
    )
    region_counts = np.bincount(
        region[:, 0] * 27 + region[:, 1] * 9 + region[:, 2] * 3 + region[:, 3],
        minlength=81,
    )
    metrics.update({
        'combination_cells': int(np.count_nonzero(region_counts)),
        'combination_total': 81,
        'combination_fraction': float(np.count_nonzero(region_counts) / 81.0),
        'combination_min_count': int(region_counts.min()),
    })

    # Direction quadrants of the four axes (1-mm dead band around zero).
    sign = np.where(
        targets > 1.0, 1, np.where(targets < -1.0, -1, 0)
    ).astype(np.int64)
    quadrant_valid = np.all(sign != 0, axis=1)
    quadrant_counts = np.bincount(
        (
            (sign[:, 0] > 0) * 8 + (sign[:, 1] > 0) * 4
            + (sign[:, 2] > 0) * 2 + (sign[:, 3] > 0)
        )[quadrant_valid],
        minlength=16,
    )
    metrics.update({
        'quadrant_cells': int(np.count_nonzero(quadrant_counts)),
        'quadrant_total': 16,
        'quadrant_fraction': float(np.count_nonzero(quadrant_counts) / 16.0),
        'quadrant_min_count': int(quadrant_counts.min()),
    })

    steps = np.diff(targets, axis=0)
    magnitude = np.abs(steps)
    if magnitude.size:
        band = np.clip(
            np.floor(magnitude / increment_limit * 4.0).astype(np.int64), 0, 3
        )
        band_counts = np.bincount(band.ravel(), minlength=4)
        command_state = (magnitude >= 0.5 * increment_limit).astype(np.int64) * 2
        command_state += (steps > 0).astype(np.int64)
        command_counts = np.bincount(
            command_state[:, 0] * 64 + command_state[:, 1] * 16
            + command_state[:, 2] * 4 + command_state[:, 3],
            minlength=256,
        )
        epsilon = 1e-9
        reversals = np.count_nonzero(
            (magnitude[1:] > epsilon)
            & (magnitude[:-1] > epsilon)
            & (steps[1:] * steps[:-1] < 0.0),
            axis=0,
        )
        metrics.update({
            'step_max_mm': float(magnitude.max()),
            'step_mean_mm': float(magnitude.mean()),
            'target_max_abs_mm': float(np.abs(targets).max()),
            'command_bands': (
                band_counts / max(float(band_counts.sum()), 1.0)
            ).tolist(),
            'command_cells': int(np.count_nonzero(command_counts)),
            'command_total': 256,
            'command_fraction': float(np.count_nonzero(command_counts) / 256.0),
            'reversal_counts': reversals.astype(int).tolist(),
        })
    else:
        metrics.update({
            'step_max_mm': 0.0,
            'step_mean_mm': 0.0,
            'target_max_abs_mm': float(np.abs(targets).max()),
            'command_bands': [0.0, 0.0, 0.0, 0.0],
            'command_cells': 0,
            'command_total': 256,
            'command_fraction': 0.0,
            'reversal_counts': [0, 0, 0, 0],
        })

    if targets.shape[0] >= 3:
        correlation = np.corrcoef(targets, rowvar=False)
        off_diagonal = np.abs(correlation[np.triu_indices(4, k=1)])
        max_abs_correlation = float(np.nanmax(off_diagonal))
        if not np.isfinite(max_abs_correlation):
            max_abs_correlation = 1.0
    else:
        max_abs_correlation = 1.0
    metrics['max_abs_axis_correlation'] = max_abs_correlation

    # Stage-plane fill: how many 1-mm cells of each single stage plane the path
    # samples.  A design can have excellent 4-D coverage while one stage plane
    # is filled by a coarse braid, which is visible as bare patches in the
    # per-stage plots; scoring this term keeps both stage planes evenly woven.
    plane_bins = max(int(round(2.0 * limit)), 2)
    plane_cells = []
    for first, second in ((0, 1), (2, 3)):
        index2 = np.clip(
            np.floor(
                (targets[:, (first, second)] + limit) / (2.0 * limit) * plane_bins
            ).astype(np.int64),
            0,
            plane_bins - 1,
        )
        counts2 = np.bincount(
            index2[:, 0] * plane_bins + index2[:, 1],
            minlength=plane_bins ** 2,
        )
        plane_cells.append(int(np.count_nonzero(counts2)))
    metrics.update({
        'plane_bins_per_axis': int(plane_bins),
        'plane_cells_min': int(min(plane_cells)),
        'plane_cells': [int(value) for value in plane_cells],
    })
    return metrics


def gpr_sweep_effective_data_report(
    boundary_rows,
    position_limit_mm,
    bins,
    training_step_limit_mm,
    reversal_eps=1e-4,
    ndi_edge_guard=2,
    motion_mismatch_limit_mm=1.0,
    min_reversal_samples_per_axis=5,
):
    """Summarize the data that the schema-v5 trainer can actually consume.

    A format-v9 training item needs four consecutive same-segment sweep
    boundaries. Recovery-return rows and a configurable margin around every
    unusable row are excluded. Keeping this rule here in
    sync with ``build_samples`` prevents planned-command coverage from hiding
    holes caused by NDI dropouts.
    """
    rows = list(boundary_rows or [])
    bins = max(int(bins), 2)
    total_4d_cells = int(bins ** 4)
    step_limit = max(float(training_step_limit_mm), 1e-9)
    mismatch_limit = max(float(motion_mismatch_limit_mm), 0.0)
    minimum_reversals = max(int(min_reversal_samples_per_axis), 0)
    axis_names = ('X1', 'Y1', 'X2', 'Y2')

    def numeric(row, key):
        try:
            return float(row.get(key, np.nan))
        except (TypeError, ValueError):
            return np.nan

    def declared_valid(row):
        try:
            return int(row.get('MeasurementValid', 0)) == 1
        except (TypeError, ValueError):
            return False

    boundary_count = len(rows)
    if boundary_count:
        q_measured = np.asarray([
            [numeric(row, f'Act_q{axis + 1}') for axis in range(4)]
            for row in rows
        ], dtype=float)
        q_commanded = np.asarray([
            [numeric(row, name) for name in axis_names] for row in rows
        ], dtype=float)
        declared = np.asarray([declared_valid(row) for row in rows], dtype=bool)
        finite_pose = (
            np.all(np.isfinite(q_measured), axis=1)
            & np.all(np.isfinite(q_commanded), axis=1)
        )
        row_valid = declared & finite_pose
        event_role = np.asarray([
            str(row.get('EventRole', 'sweep') or 'sweep').strip().lower()
            for row in rows
        ], dtype=object)
        segment_id = np.asarray([
            int(row.get('SegmentId', 0) or 0) for row in rows
        ], dtype=int)
        trainable_row = row_valid & (event_role == 'sweep')
        guarded_trainable = trainable_row.copy()
        edge_guard = max(int(ndi_edge_guard), 0)
        if edge_guard > 0:
            for unusable_index in np.flatnonzero(~trainable_row):
                start = max(0, int(unusable_index) - edge_guard)
                stop = min(
                    boundary_count, int(unusable_index) + edge_guard + 1
                )
                guarded_trainable[start:stop] = False
    else:
        q_measured = np.empty((0, 4), dtype=float)
        q_commanded = np.empty((0, 4), dtype=float)
        declared = np.empty(0, dtype=bool)
        finite_pose = np.empty(0, dtype=bool)
        row_valid = np.empty(0, dtype=bool)
        event_role = np.empty(0, dtype=object)
        segment_id = np.empty(0, dtype=int)
        trainable_row = np.empty(0, dtype=bool)
        guarded_trainable = np.empty(0, dtype=bool)

    invalid_reason_counts = {}
    for index, row in enumerate(rows):
        if row_valid[index]:
            continue
        if not declared[index]:
            reason = str(row.get('InvalidReason', '')).strip() or 'unspecified'
        else:
            reason = 'nonfinite_pose'
        invalid_reason_counts[reason] = invalid_reason_counts.get(reason, 0) + 1

    commands = np.diff(q_commanded, axis=0)
    finite_command = np.all(np.isfinite(commands), axis=1)
    within_step_limit = np.zeros(commands.shape[0], dtype=bool)
    if commands.shape[0]:
        within_step_limit[finite_command] = (
            np.max(np.abs(commands[finite_command]), axis=1) <= step_limit + 1e-9
        )
    realized = np.diff(q_measured, axis=0)
    finite_realized = np.all(np.isfinite(realized), axis=1)
    finite_motion_pair = finite_command & finite_realized
    motion_mismatch = np.full(commands.shape[0], np.nan, dtype=float)
    motion_mismatch[finite_motion_pair] = np.max(
        np.abs(realized[finite_motion_pair] - commands[finite_motion_pair]),
        axis=1,
    )
    within_motion_mismatch = finite_motion_pair.copy()
    if mismatch_limit > 0.0:
        within_motion_mismatch[finite_motion_pair] = (
            motion_mismatch[finite_motion_pair] <= mismatch_limit + 1e-9
        )

    accepted_centres = []
    skipped = {
        'invalid_adjacent_boundary': 0,
        'non_sweep_boundary': 0,
        'segment_boundary': 0,
        'ndi_edge_guard': 0,
        'nonfinite_command': 0,
        'command_step_limit': 0,
        'motion_mismatch': 0,
    }
    for centre in range(2, max(boundary_count - 1, 2)):
        boundary_slice = slice(centre - 2, centre + 2)
        if not np.all(row_valid[boundary_slice]):
            skipped['invalid_adjacent_boundary'] += 1
            continue
        if not np.all(event_role[boundary_slice] == 'sweep'):
            skipped['non_sweep_boundary'] += 1
            continue
        if np.unique(segment_id[boundary_slice]).size != 1:
            skipped['segment_boundary'] += 1
            continue
        if not np.all(guarded_trainable[boundary_slice]):
            skipped['ndi_edge_guard'] += 1
            continue
        command_indices = (centre - 2, centre - 1, centre)
        if not all(finite_command[item] for item in command_indices):
            skipped['nonfinite_command'] += 1
            continue
        if not all(within_step_limit[item] for item in command_indices):
            skipped['command_step_limit'] += 1
            continue
        if (
            mismatch_limit > 0.0
            and not all(within_motion_mismatch[item] for item in command_indices)
        ):
            skipped['motion_mismatch'] += 1
            continue
        accepted_centres.append(centre)

    accepted = np.asarray(accepted_centres, dtype=int)
    sample_states = (
        q_measured[accepted] if accepted.size else np.empty((0, 4), dtype=float)
    )
    sample_commands = (
        commands[accepted] if accepted.size else np.empty((0, 4), dtype=float)
    )
    previous_commands = (
        commands[accepted - 1]
        if accepted.size else np.empty((0, 4), dtype=float)
    )

    limit = max(float(position_limit_mm), 1e-9)
    position_index = gpr_sweep_v3_bin_indices(sample_states, limit, bins)
    if position_index.shape[0]:
        codes = np.ravel_multi_index(position_index.T, (bins,) * 4)
        actual_4d_cells = int(np.unique(codes).size)
    else:
        actual_4d_cells = 0
    visible_sweep_states = q_measured[trainable_row]
    visible_sweep_index = gpr_sweep_v3_bin_indices(
        visible_sweep_states, limit, bins
    )
    if visible_sweep_index.shape[0]:
        visible_codes = np.ravel_multi_index(
            visible_sweep_index.T, (bins,) * 4
        )
        observable_4d_cells = int(np.unique(visible_codes).size)
    else:
        observable_4d_cells = 0

    increment_bins = 2 * bins
    increment_index = np.clip(
        np.floor(
            (sample_commands + step_limit) / (2.0 * step_limit) * increment_bins
        ).astype(np.int64),
        0,
        increment_bins - 1,
    )
    reversal_opportunity = (
        (np.abs(previous_commands) > float(reversal_eps))
        & (np.abs(sample_commands) > float(reversal_eps))
    )
    reversal = reversal_opportunity & (previous_commands * sample_commands < 0.0)

    axes = []
    for axis, name in enumerate(axis_names):
        position_cells = (
            int(np.unique(position_index[:, axis]).size)
            if position_index.shape[0] else 0
        )
        increment_cells = (
            int(np.unique(increment_index[:, axis]).size)
            if increment_index.shape[0] else 0
        )
        opportunities = int(np.count_nonzero(reversal_opportunity[:, axis]))
        reversal_count = int(np.count_nonzero(reversal[:, axis]))
        axes.append({
            'axis': name,
            'position_cells': position_cells,
            'position_total_cells': bins,
            'position_coverage_fraction': float(position_cells / bins),
            'position_min_mm': (
                float(np.min(sample_states[:, axis])) if sample_states.size else None
            ),
            'position_max_mm': (
                float(np.max(sample_states[:, axis])) if sample_states.size else None
            ),
            'increment_cells': increment_cells,
            'increment_total_cells': increment_bins,
            'increment_coverage_fraction': float(increment_cells / increment_bins),
            'increment_negative_count': int(np.count_nonzero(
                sample_commands[:, axis] < -float(reversal_eps)
            )),
            'increment_positive_count': int(np.count_nonzero(
                sample_commands[:, axis] > float(reversal_eps)
            )),
            'reversal_count': reversal_count,
            'reversal_opportunities': opportunities,
            'reversal_fraction': float(
                reversal_count / opportunities if opportunities else 0.0
            ),
        })

    valid_boundary_count = int(np.count_nonzero(row_valid))
    invalid_boundary_count = int(boundary_count - valid_boundary_count)
    candidate_samples = max(boundary_count - 3, 0)
    role_counts = {}
    for role in event_role:
        key = str(role or 'unspecified')
        role_counts[key] = role_counts.get(key, 0) + 1
    finite_mismatch = motion_mismatch[np.isfinite(motion_mismatch)]
    mismatch_exceeding = (
        int(np.count_nonzero(finite_mismatch > mismatch_limit))
        if mismatch_limit > 0.0 else 0
    )
    trainer_blockers = []
    if accepted.size == 0:
        trainer_blockers.append('no_effective_training_samples')
    low_reversal_axes = [
        axis['axis'] for axis in axes
        if axis['reversal_count'] < minimum_reversals
    ]
    if low_reversal_axes:
        trainer_blockers.append(
            'insufficient_reversal_coverage:' + ','.join(low_reversal_axes)
        )
    return {
        'boundary_count': int(boundary_count),
        'valid_boundary_count': valid_boundary_count,
        'invalid_boundary_count': invalid_boundary_count,
        'invalid_fraction': float(
            invalid_boundary_count / boundary_count if boundary_count else 0.0
        ),
        'invalid_reason_counts': invalid_reason_counts,
        'event_role_counts': role_counts,
        'segment_count': int(np.unique(segment_id).size) if segment_id.size else 0,
        'candidate_training_samples': int(candidate_samples),
        'effective_training_samples': int(accepted.size),
        'skipped_training_samples': skipped,
        'motion_mismatch_limit_mm': float(mismatch_limit),
        'motion_mismatch_exceeding_transitions': mismatch_exceeding,
        'motion_mismatch_max_abs_mm': (
            float(np.max(finite_mismatch)) if finite_mismatch.size else None
        ),
        'minimum_reversal_samples_per_axis': int(minimum_reversals),
        'trainer_ready': not trainer_blockers,
        'trainer_blockers': trainer_blockers,
        'actual_4d_coverage': {
            'cells': actual_4d_cells,
            'total_cells': total_4d_cells,
            'fraction': float(actual_4d_cells / total_4d_cells),
            'bins_per_axis': bins,
        },
        'observable_4d_coverage': {
            'covered_cells': actual_4d_cells,
            'observable_cells': observable_4d_cells,
            'fraction': float(
                actual_4d_cells / observable_4d_cells
                if observable_4d_cells else 0.0
            ),
            'bins_per_axis': bins,
            'semantics': 'eligible_window_cells_relative_to_cells_visited_by_valid_sweep_boundaries',
            'full_observable_workspace_measured': False,
        },
        'axes': axes,
    }


def gpr_sweep_ndi_abort_reason(
    invalid_boundaries,
    consecutive_invalid_boundaries,
    observed_boundaries,
    max_consecutive_invalid_boundaries=100,
    max_invalid_fraction=0.40,
    invalid_fraction_min_boundaries=100,
):
    """Return an abort reason when NDI loss crosses either safety threshold."""
    invalid = max(int(invalid_boundaries), 0)
    consecutive = max(int(consecutive_invalid_boundaries), 0)
    observed = max(int(observed_boundaries), 0)
    consecutive_limit = int(max_consecutive_invalid_boundaries)
    if consecutive_limit > 0 and consecutive >= consecutive_limit:
        return f'persistent_ndi_loss_after_{consecutive}_boundaries'

    ratio_limit = float(max_invalid_fraction)
    ratio_min = max(int(invalid_fraction_min_boundaries), 1)
    invalid_fraction = invalid / float(max(observed, 1))
    if (
        observed >= ratio_min
        and 0.0 <= ratio_limit < 1.0
        and invalid_fraction > ratio_limit
    ):
        return (
            'excessive_ndi_invalid_fraction_'
            f'{invalid_fraction:.3f}_after_{observed}_boundaries'
        )
    return ''


def gpr_sweep_v3_score(metrics):
    """Lexicographic objective: 4-D workspace cells, stage planes, combinations."""
    return (
        int(metrics['cells']),
        int(metrics.get('plane_cells_min', 0)),
        int(metrics['combination_cells']),
        int(metrics['quadrant_cells']),
        int(metrics['command_cells']),
        round(float(metrics['entropy_normalized']), 4),
        -round(float(metrics['max_abs_axis_correlation']), 4),
    )


def gpr_sweep_v3_screen_tables(
    count,
    virtual_dt_s,
    position_limit_mm,
    ramp_s,
    fast_fraction,
    bins,
    quantisation=GPR_SWEEP_V3_PHASE_QUANTISATION,
):
    """Quantised phase -> cell tables used by the coarse design screen."""
    count = max(int(count), 1)
    dt = float(virtual_dt_s)
    bins = max(int(bins), 2)
    quant = max(int(quantisation), 32)
    times = np.arange(1, count + 1, dtype=float) * dt
    envelope = gpr_sweep_v3_envelope(times, ramp_s)
    ramped = envelope < 1.0
    u_mid = (np.arange(quant, dtype=float) + 0.5) / float(quant)
    fast = np.asarray(fast_fraction, dtype=float).reshape(4)
    ramp_count = int(np.count_nonzero(ramped))
    tail_lut = np.empty((4, quant), dtype=np.int32)
    ramp_lut = np.empty((4, ramp_count, quant), dtype=np.int32)
    ramp_envelope = envelope[ramped]
    for axis in range(4):
        wave = gpr_sweep_v3_wave(u_mid, fast[axis])
        tail_lut[axis] = np.clip(
            np.floor((wave + 1.0) * 0.5 * bins), 0, bins - 1
        ).astype(np.int32)
        ramp_lut[axis] = np.clip(
            np.floor(
                (ramp_envelope[:, None] * wave[None, :] + 1.0) * 0.5 * bins
            ),
            0,
            bins - 1,
        ).astype(np.int32)
    # Flat tables plus the per-row / per-axis strides used for indexing.
    tail = {
        'lut': tail_lut.reshape(-1),
        'axis_stride': quant,
        'row_offsets': np.zeros(1, dtype=np.int32),
        'times': times[~ramped],
    }
    ramp = {
        'lut': ramp_lut.reshape(-1),
        'axis_stride': ramp_count * quant,
        'row_offsets': (np.arange(ramp_count, dtype=np.int32) * quant),
        'times': times[ramped],
    }
    return tail, ramp


def _gpr_sweep_v3_phase_codes(phases_turns, times, rates, table, quant, bins):
    """Cell codes for one batch of candidates from a quantised phase table.

    Single precision plus an explicit fractional part is used here: np.mod is an
    order of magnitude slower than ``x - floor(x)`` and the screen only needs
    the cell a command falls into, not the exact position.
    """
    times = np.asarray(times, dtype=np.float32)
    if times.size == 0:
        return None
    phases = np.asarray(phases_turns, dtype=np.float32)
    rates = np.asarray(rates, dtype=np.float32)
    u = phases[:, None, :] + times[None, :, None] * rates[:, None, :]
    u -= np.floor(u)
    index = (u * np.float32(quant)).astype(np.int32)
    np.clip(index, 0, quant - 1, out=index)
    index += table['row_offsets'][None, :, None]
    index += (
        np.arange(4, dtype=np.int32) * np.int32(table['axis_stride'])
    )[None, None, :]
    cell = table['lut'][index]
    code = cell[..., 0] * np.int32(bins ** 3)
    code += cell[..., 1] * np.int32(bins ** 2)
    code += cell[..., 2] * np.int32(bins)
    code += cell[..., 3]
    return code


def gpr_sweep_v3_screen_cells(
    rates, phases_turns, tail_table, ramp_table, bins,
    quantisation=GPR_SWEEP_V3_PHASE_QUANTISATION,
):
    """Occupied-cell count for a batch of candidate designs (fast screen)."""
    rates = np.asarray(rates, dtype=float).reshape(-1, 4)
    phases_turns = np.asarray(phases_turns, dtype=float).reshape(-1, 4)
    quant = max(int(quantisation), 32)
    total = int(max(int(bins), 2)) ** 4
    # Ramp and steady-state tables can visit the same cell.  Track one shared
    # occupancy set per candidate so those cells are counted exactly once.
    occupied = np.zeros((rates.shape[0], total), dtype=bool)
    for table in (tail_table, ramp_table):
        codes = _gpr_sweep_v3_phase_codes(
            phases_turns, table['times'], rates, table, quant, int(bins)
        )
        if codes is None:
            continue
        occupied[np.arange(rates.shape[0])[:, None], codes] = True
    return np.count_nonzero(occupied, axis=1).astype(np.int64)


def gpr_sweep_v3_missing_cell_centres(targets, position_limit_mm, bins):
    """Centres of the aligned grid cells that the given path never visits."""
    limit = float(position_limit_mm)
    bins = max(int(bins), 2)
    index = gpr_sweep_v3_bin_indices(targets, limit, bins)
    codes = np.ravel_multi_index(index.T, (bins,) * 4)
    hit = np.zeros(bins ** 4, dtype=bool)
    hit[codes] = True
    missing = np.flatnonzero(~hit)
    width = 2.0 * limit / bins
    centres = np.empty((missing.size, 4), dtype=float)
    for row, code in enumerate(missing):
        for axis, shift in enumerate((3, 2, 1, 0)):
            digit = (int(code) // (bins ** shift)) % bins
            centres[row, axis] = -limit + (digit + 0.5) * width
    return centres, missing


def gpr_sweep_v3_fill_tour(
    start_pose,
    centres,
    increment_limit_mm,
    dither=2,
    max_events=None,
    position_limit_mm=None,
):
    """Nearest-neighbour tour that samples the given cell centres.

    Every leg is at most ``increment_limit_mm`` per axis, so the tour is a legal
    command sequence.  Each visited cell receives one sample at its centre plus
    ``dither`` further samples inside the same cell; when the event budget is
    larger than the cell list the tour restarts, which turns the leftover events
    into repeated measurements at the hardest cells instead of idle commands.
    """
    increment_limit = float(increment_limit_mm) * (1.0 - 1e-6)
    dither = max(int(dither), 0)
    centres = np.asarray(centres, dtype=float).reshape(-1, 4)
    pose = np.asarray(start_pose, dtype=float).reshape(4).copy()
    tour = []
    filled = 0
    remaining = list(range(centres.shape[0]))
    while centres.shape[0] and (max_events is None or len(tour) < max_events):
        if not remaining:
            remaining = list(range(centres.shape[0]))
        distance = [float(np.max(np.abs(centres[i] - pose))) for i in remaining]
        centre = centres[remaining.pop(int(np.argmin(distance)))]
        guard = 0
        while (
            np.max(np.abs(centre - pose)) > increment_limit
            and guard < 1000
            and (max_events is None or len(tour) < max_events)
        ):
            delta = centre - pose
            pose = pose + delta / max(
                float(np.max(np.abs(delta))) / increment_limit, 1.0
            )
            tour.append(pose.copy())
            guard += 1
        if np.max(np.abs(centre - pose)) > increment_limit:
            break
        if max_events is not None and len(tour) >= max_events:
            break
        tour.append(centre.copy())
        pose = centre.copy()
        for step in range(dither):
            if max_events is not None and len(tour) >= max_events:
                break
            # cycle the dither across the four axes so the repeated in-cell
            # samples do not all sit on one channel
            offset = filled + step
            sample = pose.copy()
            sample[offset % 4] += 0.5 if (offset // 4) % 2 == 0 else -0.5
            if position_limit_mm is not None:
                limit = float(position_limit_mm)
                sample = np.clip(sample, -limit, limit)
            tour.append(sample.copy())
            pose = sample.copy()
        filled += 1
    return tour, filled


def gpr_sweep_v3_design(
    seed,
    count,
    fast_fraction,
    position_limit_mm,
    increment_limit_mm,
    virtual_dt_s,
    ramp_s,
    bins,
    screen_candidates=1200,
    shortlist_size=24,
    refine_rounds=2,
    refine_budget=300,
    rate_fraction_low=0.42,
    screen_chunk=64,
    quantisation=GPR_SWEEP_V3_PHASE_QUANTISATION,
    min_stage_rate_gap_hz=GPR_SWEEP_V3_MIN_STAGE_RATE_GAP_HZ,
    fill_fraction=GPR_SWEEP_V3_FILL_FRACTION,
    fill_dither=GPR_SWEEP_V3_FILL_DITHER,
):
    """Search one reproducible v3 sweep design for the requested command count.

    The search is deterministic for a given seed, command count, generator
    version and the three tuning arguments below, so the ``SweepSeed`` recorded
    in the CSV is enough to regenerate the exact nominal path later.

    ``min_stage_rate_gap_hz`` rejects candidate designs whose two rates inside a
    stage pair (X1/Y1 or X2/Y2) are nearly equal: the stage plane of such a
    design is filled by a coarse braid (measured: the 1-mm plane cells that stay
    empty grew from 18 to 52 while the 4-D coverage stayed high), because the
    relative phase only drifts at that rate difference.

    ``fill_fraction`` reserves that share of the command budget for a final
    nearest-neighbour tour that visits exactly the aligned cells the coverage
    phase never touched, so the recorded coverage can reach 100%.
    """
    seed = int(seed)
    if seed < 0 or seed > np.iinfo(np.uint32).max:
        raise ValueError('GPR sweep seed must be in [0, 4294967295]')
    count = max(int(count), 1)
    fast = np.asarray(fast_fraction, dtype=float).reshape(4)
    limit = float(position_limit_mm)
    increment_limit = float(increment_limit_mm)
    dt = float(virtual_dt_s)
    # A 1e-6 margin keeps the fastest segment strictly inside the increment
    # limit, so the dispatch clamp never has to rescale a designed command.
    caps = np.asarray([
        gpr_sweep_v3_rate_cap_hz(f, increment_limit, limit, dt) for f in fast
    ]) * (1.0 - 1e-6)
    low = float(np.clip(rate_fraction_low, 0.05, 1.0))
    min_gap = max(float(min_stage_rate_gap_hz), 0.0)
    shortlist = max(int(shortlist_size), 1)
    screen_candidates = max(int(screen_candidates), shortlist)
    chunk = max(int(screen_chunk), 1)

    def search_pass(cover_count):
        """Coarse screen -> exact shortlist -> refinement for one length."""
        cover_count = max(int(cover_count), 1)
        times = np.arange(1, cover_count + 1, dtype=float) * dt
        rng = np.random.default_rng(seed)
        rates = np.empty((screen_candidates, 4), dtype=float)
        phases_turns = rng.random((screen_candidates, 4))
        drawn = 0
        attempts = 0
        max_attempts = 80 * screen_candidates
        while drawn < screen_candidates and attempts < max_attempts:
            attempts += 1
            candidate = caps * rng.uniform(low, 1.0, 4)
            if not gpr_sweep_v3_stage_rate_gap_is_valid(candidate, min_gap):
                continue
            rates[drawn] = candidate
            drawn += 1
        if drawn < shortlist:
            raise ValueError(
                'minimum GPR sweep stage-rate gap is infeasible for the '
                'configured rate caps'
            )
        # Never backfill with unconstrained candidates: doing so made a tight
        # rate-gap request silently ineffective.  A partial feasible pool is
        # sufficient for screening as long as it can fill the shortlist.
        rates = rates[:drawn]
        phases_turns = phases_turns[:drawn]
        tail_table, ramp_table = gpr_sweep_v3_screen_tables(
            cover_count, dt, limit, ramp_s, fast, bins, quantisation
        )
        candidate_count = rates.shape[0]
        screened_cells = np.empty(candidate_count, dtype=np.int64)
        for start in range(0, candidate_count, chunk):
            stop = min(start + chunk, candidate_count)
            screened_cells[start:stop] = gpr_sweep_v3_screen_cells(
                rates[start:stop], phases_turns[start:stop], tail_table,
                ramp_table, bins, quantisation,
            )

        def judge(candidate_rates, candidate_turns):
            # Refinement perturbs the rates independently, so every exact
            # evaluation must re-apply the same hard constraint as the coarse
            # draw.  This is the final acceptance gate for the champion.
            if not gpr_sweep_v3_stage_rate_gap_is_valid(
                candidate_rates, min_gap
            ):
                return None
            targets = gpr_sweep_v3_targets(
                times, candidate_rates, candidate_turns * 2.0 * np.pi, fast,
                limit, ramp_s,
            )
            metrics = gpr_sweep_v3_metrics(
                targets, limit, bins, increment_limit
            )
            if metrics['step_max_mm'] > increment_limit + 1e-9:
                return None
            return {'score': gpr_sweep_v3_score(metrics), 'metrics': metrics}

        # Designs whose 4-D coverage is equal are ranked by how evenly both
        # single-stage planes are woven; a design that leaves bare patches in
        # one stage plane is only accepted when nothing better exists.
        plane_bins = max(int(round(2.0 * limit)), 2)
        plane_floor = int(0.94 * plane_bins ** 2)

        def rank(verdict):
            passes = int(
                verdict['metrics'].get('plane_cells_min', 0) >= plane_floor
            )
            return (passes, verdict['score'])

        best = None
        order = np.argsort(-screened_cells, kind='stable')[:shortlist]
        for index in order:
            verdict = judge(rates[index], phases_turns[index])
            if verdict is None:
                continue
            verdict['index'] = int(index)
            if best is None or rank(verdict) > rank(best):
                best = verdict
        if best is None:
            raise ValueError('no feasible GPR sweep design was found')
        champion_rates = rates[best['index']].copy()
        champion_turns = phases_turns[best['index']].copy()
        scales = (0.03, 0.012, 0.005)
        for round_index in range(max(int(refine_rounds), 0)):
            scale = scales[min(round_index, len(scales) - 1)]
            budget = max(int(refine_budget), 1)
            trial_rates = np.clip(
                champion_rates[None, :] * (1.0 + rng.normal(0.0, scale, (budget, 4))),
                0.15 * caps[None, :], caps[None, :],
            )
            trial_turns = np.mod(
                champion_turns[None, :]
                + rng.normal(0.0, scale * 2.0, (budget, 4)), 1.0,
            )
            trial_cells = np.empty(budget, dtype=np.int64)
            for start in range(0, budget, chunk):
                stop = min(start + chunk, budget)
                trial_cells[start:stop] = gpr_sweep_v3_screen_cells(
                    trial_rates[start:stop], trial_turns[start:stop], tail_table,
                    ramp_table, bins, quantisation,
                )
            gap_valid = np.asarray([
                gpr_sweep_v3_stage_rate_gap_is_valid(row, min_gap)
                for row in trial_rates
            ], dtype=bool)
            trial_cells[~gap_valid] = -1
            for index in np.argsort(-trial_cells, kind='stable')[:8]:
                verdict = judge(trial_rates[index], trial_turns[index])
                if verdict is None or rank(verdict) <= rank(best):
                    continue
                previous_index = int(best.get('index', 0))
                best = dict(verdict)
                best['index'] = previous_index
                champion_rates = trial_rates[index].copy()
                champion_turns = trial_turns[index].copy()
        if not gpr_sweep_v3_stage_rate_gap_is_valid(champion_rates, min_gap):
            raise AssertionError('refined GPR sweep violates the stage-rate gap')
        cover_targets = gpr_sweep_v3_targets(
            times, champion_rates, champion_turns * 2.0 * np.pi, fast, limit,
            ramp_s,
        )
        return {
            'targets': cover_targets,
            'rates': champion_rates,
            'turns': champion_turns,
            'metrics': best['metrics'],
            'score': list(best['score']),
            'index': int(best['index']),
        }

    # --- coverage phase, plus an optional gap-filling tail ---------------
    # How much budget the filling tour needs is only known once the coverage
    # phase has been searched, so the search is repeated once with the budget
    # the measured shortfall requires (~6 command events per unvisited cell
    # plus the travel between them).
    reserve = 0
    if float(fill_fraction) > 0.0 and count >= 40:
        reserve = int(round(count * float(np.clip(fill_fraction, 0.0, 0.4))))
        reserve = int(np.clip(reserve, 0, max(count - 20, 0)))
    # A filling tour is only built with at least eight events.  A smaller
    # reserve must stay in the carrier: stationary padding is not a physical
    # command and is rejected by the command ledger before serial submission.
    if reserve < 8:
        reserve = 0
    coverage_pass = search_pass(max(count - reserve, 1))
    fill_info = {
        'reserve_events': int(reserve),
        'tour_events': 0,
        'missing_cells': 0,
        'filled_cells': 0,
        'repeat_passes': 0,
        'dither': int(fill_dither),
        'hold_events': 0,
    }
    if reserve >= 8:
        centres, missing = gpr_sweep_v3_missing_cell_centres(
            coverage_pass['targets'], limit, bins
        )
        # Only grow the filling budget when the remaining cells are few enough
        # to be closed: removing commands from the coverage phase creates new
        # empty cells (~0.1 per moved command), so an oversized reserve would
        # lose more cells than the tour can visit.
        if missing.size <= 0.25 * bins ** 4:
            needed = int(np.clip(
                missing.size * 6 + 20, 8, int(0.30 * count)
            ))
            if abs(needed - reserve) > max(16, int(0.03 * count)):
                reserve = needed
                coverage_pass = search_pass(max(count - reserve, 1))
                fill_info['reserve_events'] = int(reserve)
        centres, missing = gpr_sweep_v3_missing_cell_centres(
            coverage_pass['targets'], limit, bins
        )
        tour, filled = gpr_sweep_v3_fill_tour(
            coverage_pass['targets'][-1], centres, increment_limit,
            fill_dither, reserve, limit,
        )
        fill_info.update(
            tour_events=int(len(tour)),
            missing_cells=int(missing.size),
            filled_cells=int(filled),
            repeat_passes=int(max(filled - missing.size, 0)),
        )
        command_table = coverage_pass['targets']
        if tour:
            command_table = np.vstack(
                [command_table, np.asarray(tour, dtype=float).reshape(-1, 4)]
            )
    else:
        command_table = coverage_pass['targets']
    if command_table.shape[0] < count:
        # An exhausted/empty tour must not turn the remaining budget into
        # no-op holds.  Search a full-length carrier instead, so all requested
        # events correspond to actual moves and metadata describes that path.
        coverage_pass = search_pass(count)
        command_table = coverage_pass['targets']
        fill_info.update(
            reserve_events=0, tour_events=0, missing_cells=0,
            filled_cells=0, repeat_passes=0, hold_events=0,
            fallback_reason='incomplete_fill_tour',
        )
    command_table = np.asarray(command_table[:count], dtype=float)
    command_table = np.clip(command_table, -limit, limit)
    if command_table.shape != (count, 4) or not np.all(np.isfinite(command_table)):
        raise ValueError('GPR sweep design has an invalid command table')
    # Match the firmware-facing four-decimal serialization.  This includes
    # the first move from HOME; no command may wait for a DONE that cannot
    # exist because its serialized increment is zero.
    serialized = np.asarray([
        [float(format(float(value), '.4f')) for value in row]
        for row in command_table
    ], dtype=float)
    serialized_steps = np.diff(np.vstack([np.zeros((1, 4)), serialized]), axis=0)
    stationary = np.flatnonzero(np.all(np.abs(serialized_steps) < 1e-12, axis=1))
    if stationary.size:
        raise ValueError(
            'GPR sweep design contains a rounded no-motion command at event '
            f'{int(stationary[0]) + 1}; choose another seed'
        )
    metrics = gpr_sweep_v3_metrics(command_table, limit, bins, increment_limit)
    champion_rates = coverage_pass['rates']
    champion_turns = coverage_pass['turns']

    return {
        'generator': GPR_SWEEP_V3_GENERATOR,
        'seed': seed,
        'commands': count,
        'coverage_commands': int(command_table.shape[0] - fill_info['tour_events'] - fill_info['hold_events']),
        'fast_fraction': fast.tolist(),
        'rate_caps_hz': caps.tolist(),
        'rates_hz': champion_rates.tolist(),
        'phases_rad': (champion_turns * 2.0 * np.pi).tolist(),
        'stage_rate_gap_hz': [
            abs(float(champion_rates[0] - champion_rates[1])),
            abs(float(champion_rates[2] - champion_rates[3])),
        ],
        'metrics': metrics,
        'coverage_metrics': coverage_pass['metrics'],
        'fill': fill_info,
        'command_table': command_table,
        'score': list(coverage_pass['score']),
        'screened_candidates': int(screen_candidates),
        'selected_candidate': int(coverage_pass['index']),
    }


# P1/P2 numeric core. Embedded into module1.py; no extra installed module.
















class AugmentedUKF:
    def __init__(self, dt=0.1):
        self.dt = dt
        # zeta_i = [q_i^a, q_{i-1}^a, u_{i-1}] at command-event boundary i.
        # The residual is queried from the event GPR and is not persistent.
        self.L = 12
        self.x = np.zeros(self.L)
        self.P = np.eye(self.L) * 0.1
        self.P[8:12, :] = 0.0
        self.P[:, 8:12] = 0.0
        self.initialized = False

        self.Q_base = np.zeros((self.L, self.L))
        self.Q_base[0:4, 0:4] = np.eye(4) * 5e-5
        self.R = np.diag([1.5, 1.5, 1.5, 5e-3, 5e-3, 5e-3])
        self.base_to_tip_matrix = None
        self.world_to_base_matrix = None
        self.dz_val = dz

        # --- UT 变换参数 (Merwe Scaled Sigma Points) ---
        # Keep the 12-D sigma-point weights numerically moderate.
        self.alpha = 0.20
        self.beta = 2.0    # 融入高斯分布先验知识
        self.kappa = 0.0   # 次级缩放参数
        self.lambda_ = self.alpha**2 * (self.L + self.kappa) - self.L

        # 预计算 Sigma 点的均值(Wm)与协方差(Wc)权重
        self.Wm = np.full(2 * self.L + 1, 1.0 / (2.0 * (self.L + self.lambda_)))
        self.Wc = np.full(2 * self.L + 1, 1.0 / (2.0 * (self.L + self.lambda_)))
        self.Wm[0] = self.lambda_ / (self.L + self.lambda_)
        self.Wc[0] = self.lambda_ / (self.L + self.lambda_) + (1.0 - self.alpha**2 + self.beta)
        self.innovation_gate_threshold = 16.812  # chi-square(6), about 99%
        self.covariance_floor = 1e-10
        self.covariance_ceiling = 1e6
        self.last_update_accepted = False
        self.last_innovation_mahalanobis = np.nan
        self._reset_update_diagnostics()

    def set_geometry(self, base_to_tip_matrix, world_to_base_matrix, dz_val):
        self.base_to_tip_matrix = None if base_to_tip_matrix is None else np.array(base_to_tip_matrix, dtype=float)
        self.world_to_base_matrix = None if world_to_base_matrix is None else np.array(world_to_base_matrix, dtype=float)
        self.dz_val = float(dz_val)

    def _reset_update_diagnostics(self):
        """Clear the complete diagnostic snapshot for one UKF measurement event."""
        self.last_prior_state = np.full(self.L, np.nan)
        self.last_prior_covariance = np.full((self.L, self.L), np.nan)
        self.last_posterior_state = np.full(self.L, np.nan)
        self.last_posterior_covariance = np.full((self.L, self.L), np.nan)
        self.last_measurement = np.full(6, np.nan)
        self.last_predicted_measurement = np.full(6, np.nan)
        self.last_innovation = np.full(6, np.nan)
        self.last_innovation_covariance = np.full((6, 6), np.nan)
        self.last_kalman_gain = np.full((self.L, 6), np.nan)
        self.last_state_correction = np.full(self.L, np.nan)

    def _calculate_virtual_line_pose(self, axis_state):
        axis_state = np.asarray(axis_state, dtype=float)
        if self.base_to_tip_matrix is None or self.world_to_base_matrix is None:
            return np.zeros(6)

        x1, y1, x2, y2 = axis_state
        T_CD = calculateT_CD_opt(x1, y1, x2, y2, self.dz_val)
        translation1 = np.eye(4)
        translation1[:3, 3] = [x2, y2, 0.0]

        T_platform_in_base = translation1 @ T_CD
        T_platform_in_world = self.world_to_base_matrix @ T_platform_in_base

        line_start_world = T_platform_in_world[:3, 3]
        line_dir_world = -1.0 * T_platform_in_world[:3, 2]
        norm = np.linalg.norm(line_dir_world)
        if norm > 1e-8:
            line_dir_world = line_dir_world / norm
        else:
            line_dir_world = np.array([0.0, 0.0, -1.0])

        return np.concatenate([line_start_world, line_dir_world])

    def initialize_from_measurement(self, q_measured, previous_command=None):
        """Bootstrap zeta_k when the first current NDI measurement arrives."""
        q_measured = np.asarray(q_measured, dtype=float).reshape(4)
        previous_command = (
            np.zeros(4) if previous_command is None
            else np.asarray(previous_command, dtype=float).reshape(4)
        )
        self.x[:] = 0.0
        self.x[0:4] = q_measured
        self.x[4:8] = q_measured
        self.x[8:12] = previous_command
        self.P = np.eye(self.L) * 0.1
        self.P[8:12, :] = 0.0
        self.P[:, 8:12] = 0.0
        self.initialized = True

    def _sigma_points(self):
        """Generate sigma points from a positive-semidefinite covariance."""
        P_sym = (self.P + self.P.T) / 2.0
        if P_sym.shape != (self.L, self.L) or not np.all(np.isfinite(P_sym)):
            P_sym = np.eye(self.L) * 0.1
        eigvals, eigvecs = np.linalg.eigh(P_sym)
        eigvals = np.clip(
            np.nan_to_num(
                eigvals,
                nan=self.covariance_floor,
                posinf=self.covariance_ceiling,
                neginf=0.0,
            ),
            0.0,
            self.covariance_ceiling,
        )
        root = eigvecs @ np.diag(np.sqrt((self.L + self.lambda_) * eigvals))

        sigmas = np.zeros((2 * self.L + 1, self.L))
        sigmas[0] = self.x
        for i in range(self.L):
            sigmas[i + 1] = self.x + root[:, i]
            sigmas[self.L + i + 1] = self.x - root[:, i]
        return sigmas

    def _stabilize_covariance(self, covariance):
        """Symmetrize and project a covariance to a finite PSD matrix."""
        covariance = np.asarray(covariance, dtype=float)
        if covariance.shape != (self.L, self.L) or not np.all(np.isfinite(covariance)):
            return np.eye(self.L) * 0.1
        covariance = (covariance + covariance.T) / 2.0
        eigvals, eigvecs = np.linalg.eigh(covariance)
        eigvals = np.clip(
            np.nan_to_num(
                eigvals,
                nan=self.covariance_floor,
                posinf=self.covariance_ceiling,
                neginf=self.covariance_floor,
            ),
            self.covariance_floor,
            self.covariance_ceiling,
        )
        stabilized = eigvecs @ np.diag(eigvals) @ eigvecs.T
        return (stabilized + stabilized.T) / 2.0

    def _state_transition(self, x_sigma, command, residual_mean):
        """Propagate one complete command event with its candidate residual."""
        command = np.nan_to_num(
            np.asarray(command, dtype=float).reshape(4),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        x_next = np.zeros(self.L)
        x_next[0:4] = x_sigma[0:4] + command - residual_mean
        x_next[4:8] = x_sigma[0:4]
        x_next[8:12] = command
        return x_next

    def predict_event(self, command, residual_mean, residual_var):
        """Predict zeta_{i+1|i} after command u_i is accepted by hardware."""
        command = np.nan_to_num(
            np.asarray(command, dtype=float).reshape(4),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        residual_mean = np.nan_to_num(
            np.asarray(residual_mean, dtype=float).reshape(4),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        residual_var = np.maximum(
            np.nan_to_num(
                np.asarray(residual_var, dtype=float).reshape(4),
                nan=0.25,
                posinf=self.covariance_ceiling,
                neginf=0.0,
            ),
            0.0,
        )

        sigmas = self._sigma_points()
        sigmas_f = np.zeros_like(sigmas)
        for i in range(2 * self.L + 1):
            sigmas_f[i] = self._state_transition(sigmas[i], command, residual_mean)

        x_pred = np.zeros(self.L)
        for i in range(2 * self.L + 1):
            x_pred += self.Wm[i] * sigmas_f[i]

        G_d = np.zeros((self.L, 4))
        G_d[0:4, :] = -np.eye(4)
        Q_dyn = self.Q_base.copy()
        Q_dyn += G_d @ np.diag(residual_var) @ G_d.T

        P_pred = Q_dyn.copy()
        for i in range(2 * self.L + 1):
            diff = sigmas_f[i] - x_pred
            P_pred += self.Wc[i] * np.outer(diff, diff)

        self.x = x_pred
        self.P = self._stabilize_covariance(P_pred)
        self.P[8:12, :] = 0.0
        self.P[:, 8:12] = 0.0
        return self.x

    def update(self, z):
        """Update zeta_k with the current NDI line measurement z_k."""
        Z_dim = 6
        self.last_update_accepted = False
        self.last_innovation_mahalanobis = np.nan
        self._reset_update_diagnostics()
        self.last_prior_state = self.x.copy()
        self.last_prior_covariance = self.P.copy()
        self.last_posterior_state = self.x.copy()
        self.last_posterior_covariance = self.P.copy()
        z = np.asarray(z, dtype=float).reshape(Z_dim)
        self.last_measurement = z.copy()
        if not np.all(np.isfinite(z)):
            return self.x.copy()
        if self.base_to_tip_matrix is None or self.world_to_base_matrix is None:
            return self.x.copy()
        sigmas = self._sigma_points()

        sigmas_h = np.zeros((2 * self.L + 1, Z_dim))
        for i in range(2 * self.L + 1):
            sigmas_h[i] = self._calculate_virtual_line_pose(sigmas[i][0:4])

        # 2. 计算预测的量测均值 z_pred
        z_pred = np.zeros(Z_dim)
        for i in range(2 * self.L + 1):
            z_pred += self.Wm[i] * sigmas_h[i]
        self.last_predicted_measurement = z_pred.copy()

        # 3. 计算量测协方差 S 与互协方差 Pxz
        S = self.R.copy()
        Pxz = np.zeros((self.L, Z_dim))

        for i in range(2 * self.L + 1):
            diff_z = sigmas_h[i] - z_pred
            S += self.Wc[i] * np.outer(diff_z, diff_z)

            diff_x = sigmas[i] - self.x
            Pxz += self.Wc[i] * np.outer(diff_x, diff_z)

        # Negative UT weights can introduce tiny asymmetric/negative numerical
        # modes.  Project the innovation covariance before solving for K.
        S = (S + S.T) / 2.0
        if not np.all(np.isfinite(S)):
            return self.x.copy()
        s_eigvals, s_eigvecs = np.linalg.eigh(S)
        s_eigvals = np.clip(
            np.nan_to_num(
                s_eigvals,
                nan=self.covariance_floor,
                posinf=self.covariance_ceiling,
                neginf=self.covariance_floor,
            ),
            self.covariance_floor,
            self.covariance_ceiling,
        )
        S = s_eigvecs @ np.diag(s_eigvals) @ s_eigvecs.T
        S = (S + S.T) / 2.0
        self.last_innovation_covariance = S.copy()

        # 4. 计算卡尔曼增益 K 并更新状态与协方差
        try:
            y = z - z_pred
            self.last_innovation = y.copy()
            innovation_distance = float(y @ np.linalg.solve(S, y))
            self.last_innovation_mahalanobis = innovation_distance
            if (
                not np.isfinite(innovation_distance)
                or innovation_distance > self.innovation_gate_threshold
            ):
                return self.x.copy()
            K = np.linalg.solve(S.T, Pxz.T).T
            prior_state = self.x.copy()
            self.last_kalman_gain = K.copy()
            self.x = self.x + K @ y
            self.P = self._stabilize_covariance(self.P - K @ S @ K.T)
            self.P[8:12, :] = 0.0
            self.P[:, 8:12] = 0.0
            self.last_state_correction = self.x - prior_state
            self.last_posterior_state = self.x.copy()
            self.last_posterior_covariance = self.P.copy()
            self.last_update_accepted = True
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return self.x.copy()

        return self.x

    def reset_state(self):
        self.x = np.zeros(self.L)
        self.P = np.eye(self.L) * 0.1
        self.P[8:12, :] = 0.0
        self.P[:, 8:12] = 0.0
        self.initialized = False
        self.last_update_accepted = False
        self.last_innovation_mahalanobis = np.nan
        self._reset_update_diagnostics()

class module1(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "module1"
        self.parent.categories = ["Examples"]
        self.parent.dependencies = []
        self.parent.contributors = ["K"]
        self.parent.helpText = "Module for NDI tracking, robot control, and UKF-based calibration."
        self.parent.acknowledgementText = "This file was developed for advanced robotics control."


class SerialController(SerialTransport):
    def __init__(self):
        super().__init__(serial_factory=lambda *args, **kwargs: serial.Serial(*args, **kwargs))


class JointCalibrator:
    def __init__(self):
        self.data_points = []
        self.diagnostics = {}

    def add_point(self, axis_state, world_pos):
        """添加采集的数据点"""
        self.data_points.append({
            'state': axis_state,
            'pos_world': np.array(world_pos)
        })

    def optimize(self, initial_dz, initial_T_BT_vtk, initial_T_WB_vtk):
        # Position contains no information about R_X: keep the full-pose result fixed.
        try:
            result = refine_position_calibration(
                [p['state'] for p in self.data_points], [p['pos_world'] for p in self.data_points],
                geometry_config, matrix_array(initial_T_BT_vtk), matrix_array(initial_T_WB_vtk))
            self.diagnostics = result
            return True, result['geometry'].dz_mm, result['X'], result['Y']
        except ValueError as error:
            self.diagnostics = {'error': str(error)}
            print('Position refinement rejected: ' + str(error))
            return False, None, None, None


class ContinuousHeadFollowPolicy:
    """Deterministic follow/hold/recovery policy; no GUI, serial, or device calls."""
    def __init__(self, position_tolerance, angle_tolerance, resume_factor=1.5,
                 max_head_age_s=0.15, max_pair_skew_s=0.10,
                 loss_timeout_s=2.0, recovery_frames=3, hold_frames=3):
        values = (position_tolerance, angle_tolerance, resume_factor,
                  max_head_age_s, max_pair_skew_s, loss_timeout_s)
        if not all(math.isfinite(float(v)) and float(v) > 0 for v in values):
            raise ValueError('Follow thresholds must be finite and positive')
        if resume_factor <= 1 or recovery_frames < 1 or hold_frames < 1:
            raise ValueError('Follow hysteresis/count configuration is invalid')
        self.position_tolerance = float(position_tolerance)
        self.angle_tolerance = float(angle_tolerance)
        self.resume_factor = float(resume_factor)
        self.max_head_age_s = float(max_head_age_s)
        self.max_pair_skew_s = float(max_pair_skew_s)
        self.loss_timeout_s = float(loss_timeout_s)
        self.recovery_frames = int(recovery_frames)
        self.hold_frames = int(hold_frames)
        self.state = 'TRACKING'
        self.loss_started = None
        self.recovery_count = 0
        self.last_recovery_pair = None
        self.last_error_pair = None
        self.hold_count = 0
        self.hold_episodes = 0
        self.resume_episodes = 0
        self.pause_episodes = 0
        self.last_seen_head_id = -1
        self.last_seen_probe_id = -1

    @property
    def snapshot(self):
        return {key: getattr(self, key) for key in (
            'position_tolerance', 'angle_tolerance', 'resume_factor',
            'max_head_age_s', 'max_pair_skew_s', 'loss_timeout_s',
            'recovery_frames', 'hold_frames')}

    def observe_tracking(self, now, head_id, head_time, probe_id, probe_time,
                         head_valid=True, probe_valid=True, moving=False):
        if not math.isfinite(float(now)):
            raise ValueError('Monotonic observation time is invalid')
        times = (now, head_time, probe_time)
        finite = all(math.isfinite(float(v)) for v in times)
        fresh = bool(finite and head_valid and probe_valid and head_id >= 0 and probe_id >= 0
                     and 0 <= now - head_time <= self.max_head_age_s
                     and 0 <= now - probe_time <= self.max_head_age_s
                     and abs(head_time - probe_time) <= self.max_pair_skew_s
                     and head_id >= self.last_seen_head_id and probe_id >= self.last_seen_probe_id)
        if fresh:
            self.last_seen_head_id = int(head_id)
            self.last_seen_probe_id = int(probe_id)
        if not fresh:
            if moving:
                return 'abort_in_motion'
            if self.loss_started is None:
                self.loss_started = float(now)
                self.pause_episodes += 1
            self.state = 'WAITING_TRACKING'
            self.recovery_count = 0
            self.last_recovery_pair = None
            self.hold_count = 0
            if now - self.loss_started >= self.loss_timeout_s:
                return 'abort_timeout'
            return 'pause'
        if self.state == 'WAITING_TRACKING':
            if now - self.loss_started >= self.loss_timeout_s:
                return 'abort_timeout'
            pair = (int(head_id), int(probe_id))
            if self.last_recovery_pair is None or (
                    pair[0] > self.last_recovery_pair[0]
                    and pair[1] > self.last_recovery_pair[1]):
                self.recovery_count += 1
                self.last_recovery_pair = pair
            if self.recovery_count < self.recovery_frames:
                return 'pause'
            self.state = 'TRACKING'
            self.loss_started = None
            self.last_error_pair = None
            self.resume_episodes += 1
            return 'resume'
        return 'ready'

    def error_action(self, position_error, angle_error, pair):
        if not all(math.isfinite(float(v)) and float(v) >= 0
                   for v in (position_error, angle_error)):
            raise ValueError('Follow error is not a finite nonnegative measurement')
        if self.state == 'WAITING_TRACKING':
            return 'observe'
        if self.state == 'HOLDING':
            if (position_error <= self.resume_factor * self.position_tolerance
                    and angle_error <= self.resume_factor * self.angle_tolerance):
                return 'hold'
            self.state = 'TRACKING'
            self.hold_count = 0
            self.resume_episodes += 1
            self.last_error_pair = pair
            return 'adjust'
        if position_error <= self.position_tolerance and angle_error <= self.angle_tolerance:
            if pair != self.last_error_pair:
                self.hold_count += 1
                self.last_error_pair = pair
            if self.hold_count >= self.hold_frames:
                self.state = 'HOLDING'
                self.hold_episodes += 1
                return 'hold'
            return 'observe'
        self.hold_count = 0
        self.last_error_pair = pair
        return 'adjust'


class module1Widget(PaperRuntimeMixin, ExperimentToolsMixin, ScriptedLoadableModuleWidget, VTKObservationMixin):
    def __init__(self, parent):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self.logic = None
        self.CV2_AVAILABLE = CV2_AVAILABLE


        # NDI Tracking
        self.tracker = None
        self.transform_node = None
        self.update_interval = 0.016
        self.tracking = False
        self.missing_detection_counter = 0
        self.missing_threshold = 20
        self.last_valid_matrix = vtk.vtkMatrix4x4()
        self.latest_ndi_frame_id = -1
        self.ndi_callback_last_monotonic = np.nan
        self.ndi_callback_stall_count = 0
        self.latest_ndi_timestamp = np.nan
        self.latest_ndi_receive_time = np.nan
        self.latest_ndi_receive_monotonic = np.nan
        self.latest_ndi_quality = np.nan
        self.latest_raw_ndi_matrix = None
        # Raw acquisition state is kept separate from the controller-visible
        # cache so software-injected dropout never stops tracker acquisition.
        self.raw_ndi_frame_id = -1
        self.raw_ndi_timestamp = np.nan
        self.raw_ndi_receive_time = np.nan
        self.raw_ndi_receive_monotonic = np.nan
        self.raw_ndi_quality = np.nan
        self.raw_ndi_matrix = None
        # A second passive tool (head.rom) is rigidly fixed to the skull.
        # ProbeA remains the controller tool; the head tool only drives the
        # displayed skull and the transformed skull-intersection geometry.
        self.ndi_probe_tool_index = 0
        self.ndi_head_tool_index = 1
        self.head_tracker_transform_node = None
        self.head_motion_transform_node = None
        self.latest_raw_head_matrix = None
        self.latest_filtered_head_matrix = None
        self.latest_head_frame_id = -1
        self.latest_head_receive_monotonic = np.nan
        self.latest_head_quality = np.nan
        self.head_tracking_matrix_buffer = []
        self.head_reference_pose_ras = None
        self.head_model_to_marker_matrix = None
        self.head_tracking_registered = False
        self.head_tracking_visible = False
        self.head_missing_detection_counter = 0
        self.head_tracking_last_log_monotonic = 0.0
        self.head_bound_target_refresh_active = False
        self.head_bound_target_ui_last_monotonic = 0.0
        self.head_bound_target_ui_interval_s = 0.1
        self.bind_head_tracker_button = None
        self.last_gpr_recorded_frame_id = -1
        self.last_control_ndi_frame_id = -1

        # Software-injected complete NDI dropout experiment.  Motion commands
        # are held while data are unavailable; STOP remains always admissible.
        self.ndi_dropout_active = False
        self.ndi_dropout_waiting_recovery = False
        self.ndi_dropout_mode = 'frames'
        self.ndi_dropout_requested_value = 10
        self.ndi_dropout_requested_frames = 0
        self.ndi_dropout_requested_duration_ms = 0.0
        self.ndi_dropout_stop_threshold_ms = 500.0
        self.ndi_dropout_deadline_monotonic = np.nan
        self.ndi_dropout_id = None
        self.ndi_dropout_context = None
        self.ndi_dropout_request_wall_time = np.nan
        self.ndi_dropout_request_monotonic = np.nan
        self.ndi_dropout_start_wall_time = np.nan
        self.ndi_dropout_start_monotonic = np.nan
        self.ndi_dropout_end_wall_time = np.nan
        self.ndi_dropout_end_monotonic = np.nan
        self.ndi_dropout_last_visible_frame_id = -1
        self.ndi_dropout_last_visible_receive_monotonic = np.nan
        self.ndi_dropout_first_suppressed_frame_id = -1
        self.ndi_dropout_last_suppressed_frame_id = -1
        self.ndi_dropout_actual_dropped_frames = 0
        self.ndi_dropout_blocked_motion_commands = 0
        self.ndi_dropout_accepted_motion_commands = 0
        self.ndi_dropout_stop_issued = False
        self.ndi_dropout_stop_sent = False
        self.ndi_dropout_stop_wall_time = np.nan
        self.ndi_dropout_stop_monotonic = np.nan
        self.ndi_dropout_end_reason = ''
        self.ndi_dropout_event_logged = False
        self.ndi_dropout_watchdog_timer = None

        self.tracking_matrix_buffer = []

        # Serial communication
        self.serial_controller = SerialController() if SERIAL_AVAILABLE else None
        self.serial_timer = None
        self.partial_serial_buffer = ""

        # Calibration variables
        # Historical name; this is Y = Base_to_World in A = Y B X.
        self.world_to_base_matrix = None
        self.base_to_tip_calibration = vtk.vtkMatrix4x4()
        self.base_to_tip_actual = vtk.vtkMatrix4x4()
        self.is_calibrated = False
        self.home_pressed = False
        self.base_to_tip_is_calibrated = False
        self.calibration_validation_status = 'unverified'
        self.calibration_metadata = {}
        self.calibration_solution = None
        self.calibration_in_progress = False
        self._fixed_tool_reference = None
        self._base_frame_calibrated_this_start = False

        # T_Ref_to_W (Hardcoded)
        self.T_Ref_to_W = vtk.vtkMatrix4x4()

        # Calibration Process variables
        self.calibration_points = []
        self.current_calibration_step = 0
        self.calibration_sample_points = [
            (0, 0), (10, 0), (-10, 0), (0, 10), (0, -10),
            (10, 10), (-10, 10), (10, -10), (-10, -10)
        ]
        self.waiting_for_calibration_move = False
        self.waiting_for_calibration_return_home = False
        self.module_dir = os.path.dirname(
            os.path.abspath(globals().get('__file__', 'module1.py'))
        )
        self.calibration_save_dir = self.module_dir
        self.experiment_data_dir = os.path.join(
            self.module_dir, 'experiment_data'
        )
        self.gpr_session_data_dir = os.path.join(
            self.experiment_data_dir, 'gpr_sessions'
        )
        self.calibration_file_name = "base_to_tip.json"

        self.gpr_data_file = os.path.join(self.calibration_save_dir, "gpr_history_data.csv")
        self.gpr_model_file = os.path.join(self.calibration_save_dir, "gpr_model.pkl")
        # The deployed artifact can be hundreds of megabytes.  Hash it once
        # when it is loaded, never repeatedly from the GUI-thread experiment
        # context path (which would starve the NDI timer callback).
        self.gpr_model_signature_cache = None
        self.gpr_model_signature_cache_key = None

        # DZ Calibration variables
        self.dz_calibration_points = []
        self.dz_data_collection = []
        self.current_dz_step = 0
        self.waiting_for_dz_move = False

        # Control Variables
        self.current_axis_state = np.array([0.0, 0.0, 0.0, 0.0])
        self.target_pose_world = None

        # Feedback Control Parameters
        self.control_timer = None
        self.control_active = False
        self.control_gain = 0.3
        self.control_max_step = 0.5
        self.control_travel_limit_mm = 10.0
        self.paper_dropout_stop_s = 0.5
        self.paper_require_exposure_sync = False
        self.control_tolerance_pos = 0.2
        self.control_tolerance_ang = 0.8
        self.control_max_duration_s = 300.0
        self.head_follow_active = False
        self.head_follow_timer = None
        self._head_follow_policy = None
        self._head_follow_last_stop_reason = None
        self._head_follow_ui_enabled = {}
        self.damping_factor = 0.01

        # --- 表面任务空间反馈参数 ---
        # 说明：控制目标是“头模表面交点 + 入射方向”，因此雅可比也必须在同一任务空间中计算。
        self.surface_fd_delta = 0.05          # 数值雅可比差分步长 (mm)，过小会放大几何/网格噪声
        self.surface_pos_damping = 0.02      # 位置主任务阻尼
        self.surface_ang_damping = 0.02      # 方向副任务阻尼
        self.surface_ang_weight_far = 2.0   # 远离目标点时的方向权重
        self.surface_ang_weight_near = 5.0  # 接近目标点时的方向权重
        self.surface_angle_priority_distance = 2.0  # 当位置误差小于该值时，提高角度优先级

        # Event-aligned GPR. Format v9 uses two-step causal history plus the
        # current command-position error and a per-axis reversal indicator;
        # format v8 artifacts remain loadable for backward compatibility.
        self.gpr_model = None
        self.gpr_scaler = None
        self.gpr_model_format_version = 9
        self.gpr_X = []
        self.gpr_y = []
        self.is_gpr_trained = False
        self.gpr_data_schema_version = 5
        self.gpr_event_settle_ms = 200
        # Sweep acquisition uses a longer, dedicated dwell than online
        # control.  After this dwell, several distinct post-settle NDI frames
        # are averaged before the next command is sent.  The one-second dwell
        # and 20-frame window deliberately trade acquisition time for cleaner
        # labels; no subsequent command is dispatched until averaging ends.
        self.gpr_sweep_settle_ms = 1000
        self.gpr_boundary_average_frames = 1
        self.gpr_measurement_policy = 'raw_single_v1'
        self.gpr_model_measurement_policy = 'legacy_mixed_v0'
        self.gpr_boundary_average_min_fraction = 0.8
        self.gpr_boundary_average_timeout_ms = 2000
        # Reject an averaged boundary when the supposedly stationary window is
        # still moving or the optical/IK reconstruction is oscillating.  This
        # only invalidates the CSV row; it never truncates the planned sweep.
        self.gpr_boundary_average_max_translation_rms_mm = 0.75
        self.gpr_boundary_average_max_rotation_rms_deg = 0.75
        self.gpr_boundary_average_max_axis_rms_mm = 0.50
        self.serial_poll_interval_ms = 10
        self.gpr_boundary_measurement_timeout_ms = 1000
        self.gpr_boundary_poll_interval_ms = 10
        self.gpr_command_timeout_s = 30.0
        self.control_command_timeout_s = 10.0
        self.open_loop_command_timeout_s = 30.0
        # Must match GOTO_MAX_SPEED_MM_S and GOTO_ACCEL_MM_S2 in main.cpp.
        # Changing either invalidates previously collected event-GPR data.
        self.gpr_speed_setting = 5.0
        self.gpr_acceleration_setting = 5.0
        self.gpr_load_condition = 'head_phantom'
        # With the tighter +/-10 mm range and 0.5 mm increment budget, use the
        # UI's 6000-event allowance to retain as much 4-D coverage as possible.
        # Independent sessions use different seeds and can be merged later.
        self.gpr_sweep_event_count = 6000
        # NDI quality never aborts a sweep. Every unavailable or rejected
        # measurement is retained as an auditable invalid row and removed by
        # the trainer later, while the complete planned command trajectory is
        # still executed. Hardware/serial timeouts, emergency stop and an
        # operator stop remain abort conditions.
        self.gpr_sweep_max_consecutive_invalid_boundaries = 0
        self.gpr_sweep_max_invalid_fraction = 1.0
        self.gpr_sweep_invalid_fraction_min_boundaries = 100
        # The tracker callback is a GUI-thread Qt timer, so a busy GUI (render,
        # logging, CSV I/O) can stop publishing frames for a second or more
        # while the probe is still tracked.  That is a host-side stall, not an
        # occlusion: the measurement wait is extended up to this patience before
        # the boundary is recorded as invalid.
        self.gpr_sweep_stale_frame_patience_ms = 5000
        # Reject a boundary when any reconstructed-axis increment differs from
        # the corresponding commanded increment by more than this amount.  A
        # test5 threshold sweep found 0.4 mm to remove the retained 0.9 mm
        # multi-axis jumps without the accuracy loss caused by a 0.3 mm gate.
        # The row is still saved and the sweep continues; only training validity
        # changes.  The external trainer uses the same default.
        self.gpr_ndi_max_boundary_jump_mm = 0.4
        # Training excludes two additional boundaries on both sides of an
        # invalid boundary, beyond the history/target rows themselves.
        self.gpr_ndi_edge_guard_boundaries = 2
        # Visibility cells are recorded online in command space purely as a
        # diagnostic: after an occluded target the controller returns to the
        # last visible command state and notes that cell plus a one-cell safety
        # margin.  Planned commands are never suppressed because of that note,
        # so the event count stays the number of commands actually sent.
        self.gpr_sweep_visibility_bins_per_axis = 12
        self.gpr_sweep_visibility_margin_cells = 1
        # The deployed model is trained from the same <=0.5 mm command-event
        # data.  Larger direct moves are still permitted, but are explicitly
        # logged as extrapolation instead of being mistaken for in-range use.
        self.gpr_training_max_increment = 0.5
        # Space-filling sweep configuration. The acquisition stays inside
        # +/-10 mm and every commanded axis increment is at most 0.5 mm.
        #
        # ``gpr_sweep_increment_limit_mm`` is the single step-size knob: the
        # design search bounds every nominal increment with it and the dispatch
        # guard uses the same value, so one GOTO moves at most this far and the
        # executed path equals the designed path.  A per-event clip pattern used
        # to sit on top of the trajectory; because the design already runs near
        # its own limit, that clip degenerated into a rate limiter that pulled
        # the executed 4-D coverage down to 497/1296 (38%) while the log still
        # reported the nominal 99.5%.  Do not reintroduce a clip below this
        # limit: shrink the budget here instead.
        #
        # Coverage is evaluated from this exact bounded command table and is
        # written to the design JSON before acquisition starts.
        self.gpr_sweep_position_limit_mm = 10.0
        self.gpr_sweep_increment_limit_mm = 0.5
        self.gpr_sweep_ramp_virtual_s = 8.0
        # Sweep trajectory v3 (uniform-marginal "seesaw" lattice carrier).
        # Every axis keeps a uniform position density over the configured
        # [-10, +10] mm range, and the
        # four axes run at mutually incommensurate rates, so the joint
        # (X1, Y1, X2, Y2) path fills the whole 4-D box, including every
        # upper-stage / lower-stage direction combination.  The per-axis
        # fast_fraction below splits each cycle into a fast half (largest
        # allowed command) and a slow half (smaller command), which keeps a
        # spread of command magnitudes in the session; 0.25 reproduces the
        # symmetric triangle wave, i.e. the best-coverage shape.
        #
        # Each session gets an independent design.  The seed, rates and phases
        # are stored with the session, and the deterministic search below
        # regenerates the exact nominal path from the recorded seed and command
        # count.  Set the override through set_next_gpr_sweep_seed to replay a
        # recorded session once.
        self.gpr_sweep_phase_generator = GPR_SWEEP_V3_GENERATOR
        self.gpr_sweep_seed_override = None
        self.gpr_sweep_seed = 0
        self.gpr_sweep_virtual_dt = 0.1
        self.gpr_sweep_phase_candidate_count = 1200
        self.gpr_sweep_shortlist_size = 24
        self.gpr_sweep_refine_rounds = 2
        self.gpr_sweep_refine_budget = 300
        self.gpr_sweep_rate_fraction_low = 0.42
        # Two additions on top of the plain v3 carrier:
        #  * a minimum rate separation inside each stage pair keeps the
        #    single-stage planes evenly woven instead of a coarse braid;
        #  * a gap-filling tail (fill_fraction of the command budget) tours the
        #    aligned cells the coverage phase never visited, so the workspace
        #    coverage can reach 100% with the same command count.
        self.gpr_sweep_min_stage_rate_gap_hz = GPR_SWEEP_V3_MIN_STAGE_RATE_GAP_HZ
        self.gpr_sweep_fill_fraction = GPR_SWEEP_V3_FILL_FRACTION
        self.gpr_sweep_fill_dither = GPR_SWEEP_V3_FILL_DITHER
        self.gpr_sweep_command_table = None
        self.gpr_sweep_coverage_commands = 0
        self.gpr_sweep_fill_events = 0
        self.gpr_sweep_fill_cells = 0
        self.gpr_sweep_fill_missing_cells = 0
        self.gpr_sweep_stage_rate_gap_hz = [0.0, 0.0]
        self.gpr_sweep_shape_fast_fraction = np.array(
            [0.25, 0.225, 0.20, 0.175], dtype=float
        )
        self.gpr_sweep_coverage_bins_per_axis = 6
        self.gpr_sweep_selected_candidate = 0
        self.gpr_sweep_coverage_cells = 0
        self.gpr_sweep_coverage_total_cells = 6 ** 4
        self.gpr_sweep_coverage_fraction = 0.0
        self.gpr_sweep_max_abs_correlation = np.nan
        self.gpr_sweep_design_file = None
        self.gpr_sweep_axis_rate_hz = np.zeros(4)
        self.gpr_sweep_carrier_phase = np.zeros(4)
        # v3 has no phase-modulation term; the columns are kept for schema
        # compatibility and stay zero so old readers are unaffected.
        self.gpr_sweep_modulation_phase = np.zeros(4)
        self.gpr_sweep_combination_cells = 0
        self.gpr_sweep_combination_total = 81
        self.gpr_sweep_quadrant_cells = 0
        self.gpr_sweep_quadrant_total = 16
        self.gpr_sweep_command_cells = 0
        self.gpr_sweep_command_total = 256
        self.gpr_sweep_command_bands = [0.0, 0.0, 0.0, 0.0]
        self.gpr_sweep_step_max_mm = 0.0
        self.gpr_sweep_step_mean_mm = 0.0
        self.gpr_sweep_reversal_counts = np.zeros(4, dtype=int)
        # Equal finite fit budget for legacy/physical model comparisons.
        self.gpr_training_max_samples = 600
        self.gpr_acquisition_strategy = 'task_active'
        self.gpr_training_family = 'physical_memory_gpr'
        self.gpr_use_full_transition = True
        self.control_profile = None
        self.control_profile_digest = ''
        self.p1_time_budget_s = 7200.0
        self.p1_task_depth_mm = 100.0
        self.p1_candidate_count = 40
        self.p1_sampler = None
        self.p1_last_selection = None
        self.p1_acquisition_end_reason = ''
        self.p2_play_radii_mm = list(P2_DEFAULT_RADII_MM)
        self.p2_relaxation_s = 1.0
        self.p2_ablation = 'none'
        self._reset_physical_memory('widget_initialization')
        self.gpr_training_n_restarts = 2
        self.gpr_training_seed = 0
        self.gpr_training_optimize = True
        self.gpr_training_raw_sample_count = 0
        # A sample older than this no longer represents the current sampling
        # boundary, even if the tracker still returns its cached transform.
        self.gpr_max_ndi_frame_age_s = 0.075
        self.gpr_min_reversal_samples_per_axis = 5
        self.gpr_reversal_sample_counts = np.zeros(4, dtype=int)
        self.gpr_pose_data_file = None
        self.gpr_training_source_files = []
        self.gpr_training_session_ids = []
        self.gpr_training_condition_signature = []
        self.gpr_training_calibration_version = None
        self.gpr_std_calibration_scale = np.ones(4)
        # Format-v9 artifacts can use the legacy exact GP or the independently
        # validated axiswise hybrid (Ridge X1 + histogram boosting Y1/X2/Y2).
        self.gpr_model_family = 'gpr'
        self.gpr_zero_command_taper_mm = 0.0
        self.gpr_selected_training_files = []
        self.gpr_uncertainty_calibration_files = []
        self.last_uncertainty_summary = None
        self.sweep_active = False
        self.sweep_session_id = None
        self.sweep_waiting_for_done = False
        self.sweep_command_send_time = np.nan
        self.sweep_command_send_monotonic = np.nan
        self.sweep_command_done_time = np.nan
        self.sweep_command_done_monotonic = np.nan
        self.sweep_settle_end_monotonic = np.nan
        self.sweep_measurement_deadline_monotonic = np.nan
        self.sweep_measurement_hard_deadline_monotonic = np.nan
        self.sweep_initial_boundary_deadline_monotonic = np.nan
        self.sweep_frame_id_at_done = -1
        self.last_gpr_record_measurement_valid = False
        self.last_gpr_record_invalid_reason = ''
        self.sweep_experiment_context = None
        self.sweep_start_wall_time = np.nan
        self.sweep_manifest_recorded = False
        self.sweep_invalid_boundary_count = 0
        self.sweep_consecutive_invalid_boundaries = 0
        self.sweep_boundary_counter = 0
        self.sweep_trajectory_cursor = 0
        self.sweep_segment_id = 0
        self.sweep_current_event_role = 'sweep'
        self.sweep_last_valid_command_state = None
        self.sweep_blocked_visibility_cells = set()
        self.sweep_skipped_visibility_targets = 0
        self.sweep_current_step_cap_mm = np.nan
        self.sweep_last_valid_q_m = None
        self.sweep_boundary_audit_rows = []
        self.gpr_sweep_effective_report = None
        self.gpr_sweep_effective_report_file = None
        self.gpr_sweep_filtered_report = None
        self.gpr_sweep_filter_error = ''

        self.registration_model_points = []  # 存储在模型上选取的点
        self.registration_target_points = []  # 存储探针采集的物理点
        self.registration_check_model_points = []
        self.registration_check_target_points = []
        self.registration_check_node = None
        self.registration_result = None
        self.model_point_count = 0
        self.target_point_count = 0
        self.markups_node = None
        self.markups_observer = None
        self.repick_index = None

        self.temp_target_pos = None

        self.target_markups_observers = []

        self.vector_line_node = None
        self.vector_line_observer_added = None
        self.vector_line_observer_modified = None
        self.vector_repick_index = None

        self.updating_ui = False
        self.updating_node = False

        self.target_pos_node = None
        self.target_pos_observer_added = None
        self.target_pos_observer_modified = None

        # Multi-target open-loop/GPR comparison workflow.
        self.target_sequence_node = None
        self.target_sequence_points_ras = []
        self.target_sequence_points_world = []
        self.sequence_target_states = []
        self.sequence_target_world_points = []
        self.sequence_target_world_dirs = []
        self.sequence_target_points_ras = []
        # Straight-path invariant: the path experiment never inserts software
        # interpolation points.  Each picked endpoint is sent to the firmware
        # exactly once, so every adjacent pair is one uninterrupted GOTO move.
        self.sequence_inter_waypoint_delay_ms = 100
        self.sequence_sample_interval_ms = 50
        self.sequence_motion_active = False
        self.sequence_compare_phase = None
        self.sequence_use_gpr_compensation = False
        # The continuous-path experiment is intentionally a two-axis test.
        # X2/Y2 are captured at the start of each pass and remain at those
        # absolute positions. Other motion modes continue to use all axes.
        self.sequence_command_axis_mask = np.array(
            [True, True, False, False], dtype=bool
        )
        self.sequence_locked_axis_state = np.zeros(4, dtype=float)
        self.sequence_updating_points = False
        self.sequence_motion_index = 0
        self.sequence_active_target_index = None
        self.waiting_for_sequence_move = False
        self.sequence_sample_timer = None
        self.sequence_path_node = None
        self.sequence_path_nodes = {'open_loop': None, 'gpr': None}
        self.sequence_measured_paths = {'open_loop': [], 'gpr': []}
        # Display only a sparse preview of the measured motion. All dense NDI
        # samples remain available for export and metrics.
        self.sequence_visual_max_intermediate_points = 3
        self.sequence_visual_segment_samples = []
        self.sequence_endpoint_errors = {'open_loop': [], 'gpr': []}
        self.sequence_path_records = {'open_loop': [], 'gpr': []}
        self.sequence_endpoint_records = {'open_loop': [], 'gpr': []}
        self.sequence_pass_context = {'open_loop': None, 'gpr': None}
        self.sequence_exported_files = {'open_loop': None, 'gpr': None}
        self.sequence_comparison_exported_path = None
        self.sequence_pass_complete = {'open_loop': False, 'gpr': False}
        self.sequence_comparison_results = None
        self.sequence_last_hit_ras = None
        self.sequence_last_sample_frame_id = -1
        self.sequence_pending_state = None
        self.sequence_pending_nominal_state = None
        self.sequence_pending_q_m = None
        self.sequence_pending_command = None
        self.sequence_pending_gpr_info = None
        self.sequence_command_id = 0
        self.sequence_command_send_monotonic = np.nan
        self.sequence_waiting_for_fresh_ndi = False
        self.sequence_fresh_ndi_wait_deadline_monotonic = np.nan
        self.sequence_fresh_ndi_retry_scheduled = False

        self.cached_error_text = ""

        self.smoothed_pos = None  # 记录平滑后的位置
        self.smoothed_dir = None  # 记录平滑后的方向
        self.filter_alpha = 0.02
        # Coordinate text is a human-facing view and must not be refreshed at
        # the NDI acquisition rate.  Keep its own cached frame and throttle
        # repainting without changing the control/estimation sample rate.
        self.coordinate_display_refresh_interval_ms = 100
        self.coordinate_display_stale_timeout_s = 1.0
        self.coordinate_display_latest_matrix = None
        self.coordinate_display_latest_quality = np.nan
        self.coordinate_display_latest_monotonic = np.nan
        self.coordinate_display_last_valid_monotonic = np.nan
        self.coordinate_display_last_text = None
        self.coordinate_display_timer = None
        # Virtual-line geometry is updated at the NDI rate, independently of
        # the deliberately throttled text repaint.  The legacy implementation
        # performed this computation inside every NDI callback; keeping the
        # state here avoids changing the effective low-pass time constant when
        # the coordinate panel is refreshed more slowly.
        self.coordinate_display_latest_raw_pos_world = None
        self.coordinate_display_latest_line_start_world = None
        self.coordinate_display_latest_line_direction_world = None
        self.coordinate_display_latest_line_start_ras = None
        self.coordinate_display_latest_line_end_ras = None
        self.coordinate_display_virtual_line_valid = False
        self.control_hit_pos_filtered = None
        self.control_ray_dir_filtered_ras = None
        self.display_ray_stable_start_world = None
        self.display_ray_stable_dir_world = None
        self.control_ray_stable_start_world = None
        self.control_ray_stable_dir_world = None
        self.probe_jitter_pos_deadband_mm = 0.15
        self.probe_jitter_ang_deadband_deg = 0.10
        self.control_measurement_alpha_far = 0.45
        self.control_measurement_alpha_near = 0.12
        self.control_measurement_near_distance = 1.0
        self.control_command_alpha_far = 0.85
        self.control_command_alpha_near = 0.35
        self.control_command_near_error = 1.5
        self.control_reversal_damping = 0.45
        self.ukf_raw_blend = 0.65
        # UKF is at least as aggressive as the far-field DLS gain.  The extra
        # 25% is admitted only in proportion to posterior confidence, while
        # the existing reversal and step guards remain active near the target.
        self.ukf_gain_floor = 1.0
        self.ukf_gain_scale = 1.25
        # UKF+GPR trust-region policy (2026-10): the model may contribute its
        # full confidence-weighted residual, rather than a token fixed 8%, but
        # it may never dominate the stabilizing UKF command.  The zero-command
        # prediction is subtracted first because the physical event residual
        # must be zero when no motion is requested.  The remaining correction
        # is limited to 50% of the nominal-command norm, cannot reverse an
        # already requested axis, and is disabled outside the <=0.5 mm/axis
        # training domain.  These constants are exported in every event trace
        # so UKF versus UKF+GPR remains an auditable ablation experiment.
        self.gpr_control_policy_version = 'zero_bias_trust_region_v1'
        self.ukf_gpr_zero_bias_enabled = True
        self.ukf_gpr_max_relative_authority = 0.50
        self.ukf_gpr_residual_clip_mm = 0.50
        self.ukf_gpr_prevent_axis_reversal = True
        self.ukf_overshoot_error_threshold = 3.0
        self.ukf_reversal_damping = 0.35
        self.ukf_step_guard_ratio = 0.6
        self.gpr_ff_uncertainty_ref = 0.25
        self.ukf_state_uncertainty_ref = 0.5
        self.ukf_max_consecutive_rejections = 5
        self.ukf_consecutive_rejections = 0
        self.gpr_fixed_point_damping = 0.5
        self.gpr_fixed_point_tolerance = 1e-3
        self.gpr_fixed_point_max_iterations = 20
        self.gpr_risk_weight = 0.1
        self.gpr_reversal_command_epsilon = 1e-4
        self.open_loop_gpr_output_clip = 1.0
        # Use the LQR state feedback directly.  Blending it with the geometric
        # correction can make the two terms oppose each other near the target,
        # producing unnecessarily small terminal commands.
        self.lqr_gain_scale = 0.65
        self.lqr_raw_blend = 0.0
        # Far from the target use the fast LQR state feedback.  Near the
        # target, smoothly hand over to the live NDI-derived IK correction so
        # an over-smoothed UKF posterior cannot create a long small-step tail.
        self.lqr_terminal_blend_start_mm = 1.0
        self.lqr_terminal_blend_full_mm = 0.6
        self.lqr_terminal_gain = 0.40
        # Penalize command changes explicitly.  This makes the actuator-memory
        # state u_{k-1} active in the LQR instead of merely storing it.
        self.lqr_rate_weight = 5.0
        self.lqr_ff_max = 0.08
        self.lqr_disturbance_clip = 0.35
        self.brake_pos_margin = 0.05
        self.brake_ang_margin = 0.05
        self.brake_success_threshold = 5
        self.brake_success_count = 0
        self.final_error_settle_ms = 1000
        self.final_error_sample_count = 10
        self.final_error_sample_interval_ms = 50
        self.pending_final_result = None
        self.run_lifecycle = RunLifecycle()
        self.attempt_journal = None
        self.audit_timer = None
        self._audit_run_context = None
        self._audit_start_event_id = None
        self._attempt_ended_run_id = None
        self._control_summary_written = False
        self._run_data_valid = True
        self._trajectory_samples = []
        self._final_measurement_metadata = {}
        self.command_increment_history = []
        self.control_event_records = []
        self.ukf_joint_comparison_records = []
        self.ukf_diagnostic_records = []
        self.ukf_external_truth = None
        self.ukf_external_truth_pending = False
        self.ukf_external_truth_applied_wall_time = np.nan
        self.ukf_reference_source = 'command_proxy'
        self.last_ukf_comparison_export_path = None
        self.control_sample_period_s = 0.1

        self.control_mode = "dls"  # 选项: "dls", "ukf", "lqr"
        self.control_use_gpr = False
        self.control_result_mode = 'dls'

        # LQR 权重矩阵 (Q: 状态误差惩罚, R: 输入控制量惩罚)
        self.Q_lqr = np.eye(6) * 100.0  # 重视误差收敛
        self.R_lqr = np.eye(4) * 1.0  # 适度限制电机速度

        self.ukf = AugmentedUKF(dt=0.1)

        self.prev_delta_q_star = np.zeros(4)
        self.prev_delta_q_cmd = np.zeros(4)
        self.prev_prev_delta_q_cmd = np.zeros(4)
        self.prev_delta_q_cmd_smoothed = None
        self.prev_feedback_command_smoothed = None
        self.gpr_prev_q_m = None
        self.gpr_prev_prev_q_m = None
        self.prev_q_reference = None
        # Measurement-inverted state history used by the event GP.  The UKF
        # posterior is kept separate for Bayesian inference and propagation.
        self.gpr_current_ukf_state = None
        self.control_waiting_for_done = False
        self.control_command_id = 0
        self.control_command_send_monotonic = np.nan
        self.control_command_done_monotonic = np.nan
        self.control_start_monotonic = np.nan
        self.pending_command_state = None
        self.waiting_for_open_loop_done = False
        self.pending_open_loop_state = None
        self.pending_open_loop_q_m = None
        self.pending_open_loop_command = None
        self.pending_open_loop_uses_gpr = False
        self.open_loop_command_id = 0
        self.open_loop_command_send_monotonic = np.nan

        # All runnable experiments use the rigid Head model and are grouped by
        # an operator-controlled session/trial pair for paired comparisons.
        self.experiment_session_id = time.strftime('HP_%Y%m%d_%H%M%S')
        self._last_new_experiment_session_id = self.experiment_session_id
        self.experiment_trial_index = 1
        self.active_control_experiment_context = None

        self._precompute_augmented_lqr()




    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        uiWidget = slicer.util.loadUI(
            self._resolve_module_resource_path('UI/module1.ui')
        )
        self.layout.addWidget(uiWidget)
        self.ui = slicer.util.childWidgetVariables(uiWidget)
        uiWidget.setMRMLScene(slicer.mrmlScene)

        # 实验模块导航：把各实验包装成一个按钮，点击打开子窗口
        try:
            from ui_launcher import install_launcher
            self.launcher = install_launcher(self, self.ui, uiWidget)
        except Exception as exc:
            self.launcher = None
            print('[module1] experiment launcher unavailable:', exc)

        # 1. 加载配准对话框
        try:
            reg_ui_path = self._resolve_module_resource_path(
                'UI/RegistrationDialog.ui'
            )
            if os.path.exists(reg_ui_path):
                self.registrationDialog = slicer.util.loadUI(reg_ui_path)
                self.ui_reg = slicer.util.childWidgetVariables(self.registrationDialog)
            else:
                self.registrationDialog = None
        except Exception as e:
            print(f"Error loading registration dialog: {e}")
            self.registrationDialog = None

        self.logic = module1Logic()

        # --- 连接主界面按钮 ---
        if hasattr(self.ui, 'continuousHeadFollowButton'):
            self.ui.continuousHeadFollowButton.connect('clicked(bool)', self.onContinuousHeadFollowButton)
        if hasattr(self.ui, 'connectNDIButton'): self.ui.connectNDIButton.connect('clicked(bool)',
                                                                                  self.onConnectNDIButton)
        if hasattr(self.ui, 'connectButton'): self.ui.connectButton.connect('clicked(bool)', self.onSerialConnectButton)
        if hasattr(self.ui, 'homeButton'): self.ui.homeButton.connect('clicked(bool)', self.onHomeButton)
        if hasattr(self.ui, 'stopButton'): self.ui.stopButton.connect('clicked(bool)', self.onStopButton)
        if hasattr(self.ui, 'sendVectorsButton'): self.ui.sendVectorsButton.connect('clicked(bool)',
                                                                                    self.onSendVectorsButton)
        if hasattr(self.ui, 'sendVectorsGprButton'):
            self.ui.sendVectorsGprButton.connect(
                'clicked(bool)', self.onSendVectorsGprButton
            )
        if hasattr(self.ui, 'calibrateButton'): self.ui.calibrateButton.connect('clicked(bool)', self.onCalibrateButton)
        if hasattr(self.ui, 'manualPickButton'):
            self.ui.manualPickButton.connect('clicked(bool)', self.onManualPickButton)
        if hasattr(self.ui, 'manualTrialDlsButton'):
            self.ui.manualTrialDlsButton.connect('clicked(bool)', self.onManualTrialDlsButton)
        if hasattr(self.ui, 'manualTrialUkfButton'):
            self.ui.manualTrialUkfButton.connect('clicked(bool)', self.onManualTrialUkfButton)
        if hasattr(self.ui, 'manualTrialUkfGprButton'):
            self.ui.manualTrialUkfGprButton.connect('clicked(bool)', self.onManualTrialUkfGprButton)
        if hasattr(self.ui, 'calculateAccuracyButton'): self.ui.calculateAccuracyButton.connect('clicked(bool)',
                                                                                                self.onCalculateAccuracyButton)
        if hasattr(self.ui, 'calibrateBaseToTipButton'): self.ui.calibrateBaseToTipButton.connect('clicked(bool)',
                                                                                                  self.onCalibrateBaseToTipButton)
        if hasattr(self.ui, 'autoTuneButton'): self.ui.autoTuneButton.connect('clicked(bool)',
                                                                              self.onToggleFeedbackControl)
        if hasattr(self.ui, 'trainGPRButton'): self.ui.trainGPRButton.connect('clicked(bool)', self.onTrainGPRButton)
        if hasattr(self.ui, 'selectGprSessionsButton'):
            self.ui.selectGprSessionsButton.connect(
                'clicked(bool)', self.onSelectGprTrainingSessionsButton
            )
        if hasattr(self.ui, 'evaluateGprButton'):
            self.ui.evaluateGprButton.connect(
                'clicked(bool)', self.onEvaluateGprUncertaintyButton
            )
        if hasattr(self.ui, 'selectGprCalibrationSessionsButton'):
            self.ui.selectGprCalibrationSessionsButton.connect(
                'clicked(bool)', self.onSelectGprCalibrationSessionsButton
            )
        if hasattr(self.ui, 'newExperimentSessionButton'):
            self.ui.newExperimentSessionButton.connect(
                'clicked(bool)', self.onNewExperimentSessionButton
            )
        if hasattr(self.ui, 'nextExperimentTrialButton'):
            self.ui.nextExperimentTrialButton.connect(
                'clicked(bool)', self.onNextExperimentTrialButton
            )
        if hasattr(self.ui, 'stopExperimentButton'):
            self.ui.stopExperimentButton.connect(
                'clicked(bool)', self.onStopExperimentButton
            )
        if hasattr(self.ui, 'injectNdiDropoutButton'):
            self.ui.injectNdiDropoutButton.connect(
                'clicked(bool)', self.onInjectNdiDropoutButton
            )
        if hasattr(self.ui, 'cancelNdiDropoutButton'):
            self.ui.cancelNdiDropoutButton.connect(
                'clicked(bool)', self.onCancelNdiDropoutButton
            )
        if hasattr(self.ui, 'exportComparisonButton'):
            self.ui.exportComparisonButton.connect(
                'clicked(bool)', self.onExportPathComparisonButton
            )
        if hasattr(self.ui, 'ukfReferenceSourceComboBox'):
            self.ui.ukfReferenceSourceComboBox.connect(
                'currentIndexChanged(int)', self.onUkfReferenceSourceChanged
            )
        if hasattr(self.ui, 'applyUkfExternalTruthButton'):
            self.ui.applyUkfExternalTruthButton.connect(
                'clicked(bool)', self.onApplyUkfExternalTruthButton
            )
        if hasattr(self.ui, 'exportUkfComparisonButton'):
            self.ui.exportUkfComparisonButton.connect(
                'clicked(bool)', self.onExportUkfComparisonButton
            )
        if hasattr(self.ui, 'returnZeroButton'): self.ui.returnZeroButton.connect('clicked(bool)',
                                                                                  self.onReturnZeroButton)

        # 向量拾取相关
        if hasattr(self.ui, 'pickTargetPosButton'): self.ui.pickTargetPosButton.connect('clicked(bool)',
                                                                                        self.onPickTargetPosButton)

        if hasattr(self.ui, 'pickTargetSequenceButton'):
            self.ui.pickTargetSequenceButton.connect(
                'clicked(bool)', self.onPickTargetSequenceButton
            )
        if hasattr(self.ui, 'moveTargetSequenceButton'):
            self.ui.moveTargetSequenceButton.connect(
                'clicked(bool)', self.onMoveTargetSequenceButton
            )
        if hasattr(self.ui, 'moveTargetSequenceGprButton'):
            self.ui.moveTargetSequenceGprButton.connect(
                'clicked(bool)', self.onMoveTargetSequenceGprButton
            )

        if hasattr(self.ui, 'clearTargetPickerButton'): self.ui.clearTargetPickerButton.connect('clicked(bool)',
                                                                                                self.onClearTargetPickerButton)



        if hasattr(self.ui, 'calibrateDzButton'): self.ui.calibrateDzButton.connect('clicked(bool)',
                                                                                    self.onCalibrateDzButton)
        if hasattr(self.ui, 'jointOptimizationButton'): self.ui.jointOptimizationButton.connect('clicked(bool)',
                                                                                                self.onJointOptimizationButton)

        if hasattr(self.ui, 'openRegistrationDialogButton'):
            self.ui.openRegistrationDialogButton.connect('clicked(bool)', self.onOpenRegistrationDialog)

        if hasattr(self.ui, 'vector1Edit'):
            self.ui.vector1Edit.connect('textChanged(QString)', self.onVectorInputChanged)
        if hasattr(self.ui, 'vector2Edit'):
            self.ui.vector2Edit.connect('textChanged(QString)', self.onVectorInputChanged)

        if hasattr(self.ui, 'startSweepButton'):
            self.ui.startSweepButton.connect('clicked(bool)', self.start_multisine_sweep)

        if not hasattr(self.ui, 'ukfButton'):
            self.ui.ukfButton = qt.QPushButton("开始 UKF 反馈试验")
            self.ui.ukfButton.setToolTip("使用 UKF 滤波后的状态进行反馈控制")
            # 尝试添加到 vectorGroupBox，如果不存在则添加到主布局
            if hasattr(self.ui, 'vectorGroupBox'):
                self.ui.vectorGroupBox.layout().addWidget(self.ui.ukfButton)
            else:
                self.layout.addWidget(self.ui.ukfButton)

            # 2. LQR 按钮
        if not hasattr(self.ui, 'lqrButton'):
            self.ui.lqrButton = qt.QPushButton("开始 LQR 反馈试验")
            self.ui.lqrButton.setToolTip("使用 LQR 最优控制算法计算增益")
            if hasattr(self.ui, 'vectorGroupBox'):
                self.ui.vectorGroupBox.layout().addWidget(self.ui.lqrButton)
            else:
                self.layout.addWidget(self.ui.lqrButton)

        self.ui.ukfButton.connect('clicked(bool)', self.onUkfFeedbackButton)
        self.ui.lqrButton.connect('clicked(bool)', self.onLqrFeedbackButton)
        if hasattr(self.ui, 'ukfGprButton'):
            self.ui.ukfGprButton.connect(
                'clicked(bool)', self.onUkfGprFeedbackButton
            )
        if hasattr(self.ui, 'lqrGprButton'):
            self.ui.lqrGprButton.connect(
                'clicked(bool)', self.onLqrGprFeedbackButton
            )

        # --- 连接配准对话框按钮 (修正连接逻辑) ---
        if self.registrationDialog and hasattr(self, 'ui_reg'):
            # 模型点选取
            if hasattr(self.ui_reg, 'pickModelPointButton'):
                self.ui_reg.pickModelPointButton.connect('clicked(bool)', self.onPickModelPointButton)

            # 模型点重选 (使用 lambda 传递索引)
            if hasattr(self.ui_reg, 'Repick_ModelPoint1_Button'):
                self.ui_reg.Repick_ModelPoint1_Button.connect('clicked(bool)', lambda: self.repick_specific_point(0))
            if hasattr(self.ui_reg, 'Repick_ModelPoint2_Button'):
                self.ui_reg.Repick_ModelPoint2_Button.connect('clicked(bool)', lambda: self.repick_specific_point(1))
            if hasattr(self.ui_reg, 'Repick_ModelPoint3_Button'):
                self.ui_reg.Repick_ModelPoint3_Button.connect('clicked(bool)', lambda: self.repick_specific_point(2))

            # 探针点选取
            if hasattr(self.ui_reg, 'pickProbePointButton'):
                self.ui_reg.pickProbePointButton.connect('clicked(bool)', self.onPickTargetPointButton)

            # 探针点重选
            if hasattr(self.ui_reg, 'Repick_TargetPoint1_Button'):
                self.ui_reg.Repick_TargetPoint1_Button.connect('clicked(bool)',
                                                               lambda: self.repick_specific_target_point(0))
            if hasattr(self.ui_reg, 'Repick_TargetPoint2_Button'):
                self.ui_reg.Repick_TargetPoint2_Button.connect('clicked(bool)',
                                                               lambda: self.repick_specific_target_point(1))
            if hasattr(self.ui_reg, 'Repick_TargetPoint3_Button'):
                self.ui_reg.Repick_TargetPoint3_Button.connect('clicked(bool)',
                                                               lambda: self.repick_specific_target_point(2))

            # 计算与重置
            if hasattr(self.ui_reg, 'calculateRegButton'):
                self.ui_reg.calculateRegButton.connect('clicked(bool)', self.onCalculateRegistrationButton)
            if hasattr(self.ui_reg, 'resetRegButton'):
                self.ui_reg.resetRegButton.connect('clicked(bool)', self.onResetRegistrationButton)
            if hasattr(self.ui_reg, 'pickCheckModelPointButton'):
                self.ui_reg.pickCheckModelPointButton.connect('clicked(bool)', self.onPickCheckModelPointButton)
                self.ui_reg.captureCheckProbePointButton.connect('clicked(bool)', self.onCaptureCheckProbePointButton)
                self.ui_reg.resetCheckPointsButton.connect('clicked(bool)', self.onResetCheckPointsButton)
            self._setup_head_binding_button()

        self.init_serial_settings()
        self.serial_timer = qt.QTimer()
        self.serial_timer.timeout.connect(self.read_serial_data)
        self.serial_timer.start(self.serial_poll_interval_ms)

        self.goto_debounce_timer = qt.QTimer()
        self.goto_debounce_timer.setSingleShot(True)
        self.goto_debounce_timer.timeout.connect(self.process_goto_done)

        self.control_timer = qt.QTimer()
        self.control_timer.setInterval(100)
        self.control_timer.timeout.connect(self.run_path_alignment_loop)

        self.sequence_sample_timer = qt.QTimer()
        self.sequence_sample_timer.setInterval(self.sequence_sample_interval_ms)
        self.sequence_sample_timer.timeout.connect(
            self.sample_sequence_intersection_path
        )

        self.ndi_dropout_watchdog_timer = qt.QTimer()
        self.ndi_dropout_watchdog_timer.setInterval(10)
        self.ndi_dropout_watchdog_timer.timeout.connect(
            self._enforce_ndi_dropout_stop_threshold
        )

        self.coordinate_display_timer = qt.QTimer()
        self.coordinate_display_timer.setInterval(
            int(self.coordinate_display_refresh_interval_ms)
        )
        self.coordinate_display_timer.timeout.connect(
            self._refresh_coordinate_display
        )
        self.coordinate_display_timer.start()

        self.initialize_ndi_to_world_transform()
        self.load_base_to_tip_matrix()
        self._initialize_experiment_ui()
        self._setup_p1p2_controls()
        self._setup_experiment_tools()

        # 3. 初始化变量 (防止未定义错误)
        self.repick_index = None
        self.markups_observer = None
        self.target_markups_node = None

        self.load_gpr_model()

    def _setup_p1p2_controls(self):
        names = ('p1StrategyCombo', 'p1TimeBudgetSpin', 'p1DepthSpin', 'p2TrainingCombo',
                 'p2FullTransitionCheck', 'learningFixedWeightSpin', 'learningFixedGainSpin', 'p2FitBudgetSpin')
        if all(hasattr(self.ui, n) for n in names):
            for name in names: setattr(self, name, getattr(self.ui, name))
            self.learningChannelChecks = {k: getattr(self.ui, 'learn_' + k + 'Check') for k in
                ('state_mean', 'process_covariance', 'feedforward', 'feedforward_confidence', 'feedback_gain_schedule')}
            self.ui.loadResidualModelButton.connect('clicked(bool)', self._choose_p1p2_model)
            self.p2FullTransitionCheck.setChecked(self.gpr_use_full_transition)
            return
        panel = ctk.ctkCollapsibleButton()
        panel.text = '主动辨识采集与物理记忆残差'
        self.layout.addWidget(panel)
        form = qt.QFormLayout(panel)
        self.p1StrategyCombo = qt.QComboBox()
        self.p1StrategyCombo.addItems(['任务与信息联合', '信息矩阵对照',
                                     '预测方差对照', '随机对照', '原有覆盖扫频'])
        form.addRow('采集策略', self.p1StrategyCombo)
        self.p1TimeBudgetSpin = qt.QDoubleSpinBox()
        self.p1TimeBudgetSpin.setRange(1., 1440.)
        self.p1TimeBudgetSpin.setValue(self.p1_time_budget_s / 60.)
        self.p1TimeBudgetSpin.setSuffix(' 分钟')
        form.addRow('会话时间上限', self.p1TimeBudgetSpin)
        self.p1DepthSpin = qt.QDoubleSpinBox()
        self.p1DepthSpin.setRange(1., 200.)
        self.p1DepthSpin.setValue(self.p1_task_depth_mm)
        self.p1DepthSpin.setSuffix(' mm')
        form.addRow('方向误差等效深度', self.p1DepthSpin)
        self.p2TrainingCombo = qt.QComboBox()
        self.p2TrainingCombo.addItems(['物理记忆加残差GP', '记忆GP 无物理均值', '原有32维GP'])
        form.addRow('训练模型', self.p2TrainingCombo)
        self.p2FullTransitionCheck = qt.QCheckBox('完整残差用于状态预测')
        self.p2FullTransitionCheck.setChecked(bool(getattr(self, 'gpr_use_full_transition', False)))
        form.addRow(self.p2FullTransitionCheck)
        self.learningChannelChecks = {}
        for key, label in (
            ('state_mean', '状态传播学习均值'),
            ('process_covariance', '附加学习过程协方差'),
            ('feedforward', '学习控制前馈'),
            ('feedforward_confidence', '前馈置信度缩放'),
            ('feedback_gain_schedule', '反馈增益调度'),
        ):
            checkbox = qt.QCheckBox(label)
            checkbox.setChecked(True)
            self.learningChannelChecks[key] = checkbox
            form.addRow(checkbox)
        self.learningFixedWeightSpin = qt.QDoubleSpinBox()
        self.learningFixedWeightSpin.setRange(0.0, 1.0)
        self.learningFixedWeightSpin.setValue(1.0)
        form.addRow('固定前馈权重', self.learningFixedWeightSpin)
        self.learningFixedGainSpin = qt.QDoubleSpinBox()
        self.learningFixedGainSpin.setRange(0.0, 2.0)
        self.learningFixedGainSpin.setValue(1.0)
        form.addRow('固定反馈增益倍率', self.learningFixedGainSpin)
        self.p2FitBudgetSpin = qt.QSpinBox()
        self.p2FitBudgetSpin.setRange(50, 2000)
        self.p2FitBudgetSpin.setValue(self.gpr_training_max_samples)
        form.addRow('GP拟合样本上限', self.p2FitBudgetSpin)
        button = qt.QPushButton('加载模型工件')
        button.connect('clicked(bool)', self._choose_p1p2_model)
        form.addRow(button)
        label = qt.QLabel('先完成标定再采集。新模型须训练并完成独立会话评价后使用。')
        label.setWordWrap(True);form.addRow(label)

    def _read_p1p2_options(self):
        self._read_measurement_policy()
        if hasattr(self, 'p1StrategyCombo'):
            self.gpr_acquisition_strategy = (
                'task_active', 'fisher', 'variance', 'random', 'legacy'
            )[int(self.p1StrategyCombo.currentIndex)]
            self.p1_time_budget_s = float(self.p1TimeBudgetSpin.value) * 60.
            self.p1_task_depth_mm = float(self.p1DepthSpin.value)
            self.gpr_training_family = ('physical_memory_gpr', 'memory_gpr', 'gpr', 'axiswise_hybrid_v1')[
                int(self.p2TrainingCombo.currentIndex)]
            self.gpr_training_max_samples = int(self.p2FitBudgetSpin.value)

    def _choose_p1p2_model(self):
        if self._experiment_is_busy():
            slicer.util.warningDisplay('请在运动和采集结束后切换模型。');return
        path = qt.QFileDialog.getOpenFileName(None,'选择残差模型',
                    self.calibration_save_dir,'Residual models (*.pkl)')
        if not path:return
        self.load_gpr_model(model_path=str(path))

    def _reset_physical_memory(self, reason='reset'):
        self.p2_memory = PhysicalEventMemory(getattr(
            self, 'p2_play_radii_mm', P2_DEFAULT_RADII_MM))
        self.p2_pending_motion = None
        self.p2_query_monotonic = None
        self.p2_memory_reset_reason = str(reason)

    def _p2_register_goto(self, target, origin, send_time, transaction=None):
        if getattr(self, 'p2_pending_motion', None) is not None:
            self._reset_physical_memory('unqualified_motion_boundary')
        self.p2_pending_motion = {
            'command': np.asarray(target, dtype=float) - np.asarray(origin, dtype=float),
            'send_time': float(send_time), 'done_time': np.nan,
            'frame_at_done': -1,
            'command_id': None if transaction is None else transaction.command_id,
            'connection_epoch': None if transaction is None else transaction.connection_epoch,
            'written_time': np.nan if transaction is None else transaction.written_time,
            'settle_s': float(self.gpr_sweep_settle_ms if getattr(self,'sweep_active',False)
                              else self.gpr_event_settle_ms) / 1000.,
        }

    def _p2_note_done(self, transaction=None):
        pending = getattr(self, 'p2_pending_motion', None)
        if (pending is not None and transaction is not None and
                (pending.get('command_id') != transaction.command_id or
                 pending.get('connection_epoch') != transaction.connection_epoch)):
            return
        if pending is not None and not np.isfinite(pending['done_time']):
            pending['done_time'] = time.monotonic() if transaction is None else transaction.done_time
            pending['frame_at_done'] = int(getattr(self, 'latest_ndi_frame_id', -1))

    def _accept_sequence_physical_boundary(self, hit_is_valid):
        if not hit_is_valid:
            self._accept_physical_memory_boundary(False)
            return False
        try:
            # A displayed surface hit does not establish raw axis validity.
            # This getter validates raw inverse kinematics and then commits.
            self._current_axis_measurement_for_open_loop_gpr()
        except (ValueError, FloatingPointError):
            self._accept_physical_memory_boundary(False)
            return False
        return getattr(self, 'p2_pending_motion', None) is None

    def _accept_physical_memory_boundary(self, qualified=True, boundary_time=None):
        now = time.monotonic() if boundary_time is None else float(boundary_time)
        if not hasattr(self, 'p2_memory'):
            self._reset_physical_memory('initialization')
        pending = getattr(self, 'p2_pending_motion', None)
        if not qualified:
            self._reset_physical_memory('rejected_boundary')
            self.p2_memory.reset(now)
            self.p2_query_monotonic = now
            return False
        if pending is not None:
            done = float(pending['done_time'])
            receive = float(getattr(self, 'latest_ndi_receive_monotonic', np.nan))
            frame = int(getattr(self, 'latest_ndi_frame_id', -1))
            if (not np.isfinite(done) or not np.isfinite(receive)
                    or receive < done + float(pending.get('settle_s',0.))
                    or not self._paper_capture_is_eligible(done + float(pending.get('settle_s',0.)))
                    or frame <= pending['frame_at_done']):
                self.p2_query_monotonic = now
                return False
            try:
                command_id = pending.get('command_id')
                if command_id is not None:
                    controller = self.serial_controller
                    txn = controller.transactions.get(command_id)
                    if (txn is None or txn.connection_epoch != controller.connection_epoch
                            or txn.state != 'done'):
                        self._reset_physical_memory('unmatched_boundary')
                        return False
                self.p2_memory.commit(pending['command'], pending['send_time'], done, now)
            except ValueError:
                self._reset_physical_memory('inconsistent_completed_event')
                self.p2_memory.reset(now)
                return False
            if pending.get('command_id') is not None:
                self.serial_controller.accept_boundary(pending['command_id'])
                self._serial_audit('Boundary', command_id=pending['command_id'],
                                   connection_epoch=pending['connection_epoch'],
                                   host_mono_time=now, accepted=True)
                callback = getattr(self, '_audit_transport_boundary', None)
                if callback is not None:
                    callback()
            self.p2_pending_motion = None
        elif not np.isfinite(self.p2_memory.boundary_time):
            self.p2_memory.reset(now)
        self.p2_query_monotonic = now
        return True

    def _p2_query_context(self):
        now = getattr(self, 'p2_query_monotonic', None)
        now = time.monotonic() if now is None else float(now)
        settle = (self.gpr_sweep_settle_ms if getattr(self, 'sweep_active', False)
                  else self.gpr_event_settle_ms) / 1000.
        return now, settle

    def set_p1_task_reference(self, axis_state, depth_mm=100.0):
        if getattr(self, 'sweep_active', False):
            raise ValueError('P1 reference cannot change during a session')
        q = np.asarray(axis_state,dtype=float).reshape(4)
        if (np.any(~np.isfinite(q)) or np.max(np.abs(q))>self.gpr_sweep_position_limit_mm
                or not np.isfinite(depth_mm) or depth_mm<=0):
            raise ValueError('invalid P1 reference configuration')
        self.p1_reference_state = q.copy()
        self.p1_task_depth_mm = float(depth_mm)
        if hasattr(self,'p1DepthSpin'):self.p1DepthSpin.setValue(depth_mm)

    def _p1_pose_vector(self, q, perturb=None):
        q = np.asarray(q, dtype=float).reshape(4)
        theta = np.zeros(4) if perturb is None else np.asarray(perturb, dtype=float)
        tip = self.vtk_to_numpy(self.base_to_tip_calibration).copy()
        tip[:3, 3] += theta[:3]
        wb = self.vtk_to_numpy(self.world_to_base_matrix)
        cd = calculateT_CD_opt(*q, float(dz) + theta[3])
        shift = np.eye(4);shift[:3, 3] = [q[2], q[3], 0.]
        transform = wb @ shift @ cd @ tip
        direction = -(wb[:3, :3] @ cd[:3, :3])[:, 2]
        direction /= max(float(np.linalg.norm(direction)), 1e-12)
        return np.concatenate([transform[:3, 3], direction])

    def _p1_geometry_jacobian(self, q):
        step = 0.02;j = np.zeros((6, 4))
        for k in range(4):
            theta = np.zeros(4);theta[k] = step
            j[:, k] = (self._p1_pose_vector(q, theta)
                       - self._p1_pose_vector(q, -theta)) / (2. * step)
        # Configured design scales, not independently verified sensor covariance.
        scale = np.array([.25, .25, .25,
                          math.radians(.5), math.radians(.5), math.radians(.5)])
        return j / scale[:, None]

    def _p1_task_axis_jacobian(self, q):
        q = np.asarray(q, dtype=float).reshape(4);j = np.zeros((6, 4));step = .02
        for k in range(4):
            delta = np.zeros(4);delta[k] = step
            j[:, k] = (self._p1_pose_vector(q+delta)
                       - self._p1_pose_vector(q-delta)) / (2.*step)
        j[3:] *= float(self.p1_task_depth_mm)
        return j

    def _p1_predictive_variance(self, features):
        current = validate_reference_model(self, require_ref=True)
        if current != getattr(self, 'p1_frozen_reference', current):
            raise ValueError('P1 frozen reference changed during acquisition')
        # Native GP variance is quadratic in training-set size. Keep acquisition
        # queries bounded when a legacy 6000-point exact GP is loaded.
        for estimator in getattr(self.gpr_model, 'estimators_', []):
            if len(getattr(estimator, 'X_train_', [])) > 800:
                raise ValueError('loaded exact GP exceeds the P1 query budget')
        version = int(self.gpr_model_format_version)
        feature = np.asarray(features, dtype=float)
        if version == 8:feature = np.concatenate([feature[:8], feature[12:20]])
        elif version == 9:feature = feature[:32]
        return self._predict_multioutput_gp(self.gpr_model, self.gpr_scaler, feature)[1]

    def _configure_active_acquisition(self, seed, event_count):
        self.gpr_sweep_seed = int(time.time_ns() % (2**32) if seed is None else seed)
        self.p1_sampler = TaskActiveEventSampler(
            self.gpr_sweep_seed, self.gpr_acquisition_strategy,
            self.gpr_sweep_position_limit_mm, self.gpr_sweep_increment_limit_mm,
            event_count, self.p1_time_budget_s, self.p1_candidate_count,
            self.gpr_sweep_settle_ms / 1000., self.gpr_speed_setting,
            self.gpr_acceleration_setting, self.p2_play_radii_mm)
        self.p1_last_selection = None
        self.p1_frozen_reference = (validate_reference_model(self, require_ref=True)
            if self.gpr_acquisition_strategy in ('task_active','variance','random') else None)
        reference = np.asarray(getattr(self,'p1_reference_state',self.current_axis_state),dtype=float)
        jref = self._p1_geometry_jacobian(reference).copy()
        jref[:3] *= .25
        jref[3:] *= math.radians(.5) * self.p1_task_depth_mm
        self.p1_sampler.geometry_reference = jref
        self.gpr_sweep_command_table = None
        self.gpr_sweep_phase_generator = 'task_active_event_v1'
        self.gpr_sweep_axis_rate_hz = np.zeros(4)
        self.gpr_sweep_carrier_phase = np.zeros(4)
        self.gpr_sweep_modulation_phase = np.zeros(4)
        self.gpr_sweep_coverage_cells = 0;self.gpr_sweep_coverage_fraction = 0.

    def _write_active_acquisition_metadata(self):
        payload = self.p1_sampler.diagnostics()
        payload.update({'generator': 'task_active_event_v1',
            'task_depth_mm': float(self.p1_task_depth_mm),
            'task_reference_state_mm': np.asarray(getattr(self,'p1_reference_state',
                                                         np.zeros(4))).tolist(),
            'position_limit_mm': float(self.gpr_sweep_position_limit_mm),
            'increment_limit_mm': float(self.gpr_sweep_increment_limit_mm),
            'candidate_count': int(self.p1_candidate_count),
            'gp_query_scope': 'shortlist_8' if self.gpr_acquisition_strategy=='task_active' else 'all_candidates',
            'gp_query_shortlist': 8 if self.gpr_acquisition_strategy=='task_active' else self.p1_candidate_count,
            'frozen_reference': self.p1_frozen_reference,
            'geometry_parameters': ['tip_x_mm', 'tip_y_mm', 'tip_z_mm', 'dz_mm'],
            'geometry_fixed_during_collection': True,
            'play_radii_mm': list(map(float, self.p2_play_radii_mm)),
            'calibration_version': self._gpr_calibration_signature(),
            'fixed_tool_reference': (self._fixed_tool_state_snapshot()
                if hasattr(self, '_fixed_tool_state_snapshot') else {'active': False}),
            'replay': 'seed plus committed CSV boundaries and decisions JSONL',
            'coverage_semantics': 'observed accepted command cells; no planned coverage claim'})
        with open(self.gpr_sweep_design_file, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)

    def _dispatch_next_active_command(self):
        sampler = self.p1_sampler
        choice, reason = sampler.propose(self.current_axis_state, time.monotonic(),
            self._p1_geometry_jacobian, self._p1_task_axis_jacobian,
            self._p1_predictive_variance,
            lambda q: self._gpr_visibility_cell(q) in self.sweep_blocked_visibility_cells)
        if choice is None:
            self.p1_acquisition_end_reason = reason
            if reason in ('command_budget', 'time_budget'):
                self._complete_gpr_sweep()
            else:
                self._record_gpr_session_manifest('aborted', 'active:' + reason)
                self.sweep_active=False;self.sweep_waiting_for_done=False
                self._update_experiment_button_text()
                self._set_experiment_status('主动采集停止 ' + reason)
            return
        # Record the decision before motion, so disk failure cannot produce an
        # untraceable acquisition command.
        serializable = {k:(v.tolist() if isinstance(v,np.ndarray) else v)
                        for k,v in choice.items()}
        serializable.update({'session_id': self.sweep_session_id,
            'boundary_before': int(self.sweep_boundary_counter),
            'query_monotonic': choice['query_monotonic'],
            'selection_elapsed_s': time.monotonic()-choice['query_monotonic']})
        path = os.path.splitext(self.gpr_pose_data_file)[0] + '_active_decisions.jsonl'
        try:
            with open(path,'a',encoding='utf-8') as stream:
                stream.write(json.dumps(serializable,ensure_ascii=False)+'\n')
        except OSError as exc:
            self._record_gpr_session_manifest('aborted','active_decision_write_failed')
            self.sweep_active=False;self._update_experiment_button_text()
            self._set_experiment_status('采集决策记录失败 '+str(exc));return
        self.p1_last_selection = choice
        if self._send_gpr_sweep_command(choice['target'],'sweep',True,
                                       self.gpr_sweep_increment_limit_mm):
            sampler.mark_sent(choice)
            self.sweep_trajectory_cursor += 1
            self._set_experiment_status(
                f'主动辨识 {sampler.sent}/{sampler.budget} 有效转换 {sampler.valid_transitions}')

    def _update_p1p2_after_csv(self, row):
        valid = bool(int(row['MeasurementValid']))
        pending = getattr(self,'p2_pending_motion',None)
        if pending is not None and int(row['BoundaryIndex'])>0:
            # CSV timestamps are the authoritative acquisition convention.
            pending['send_time'] = float(row['CommandSendMonoTime'])
            pending['done_time'] = float(row['CommandDoneMonoTime'])
        segment=int(row.get('SegmentId',0))
        role=str(row.get('EventRole','sweep'))
        if role!='sweep' or (getattr(self,'_p2_csv_segment',segment)!=segment):
            self._reset_physical_memory('acquisition_continuity_changed')
        self._p2_csv_segment=segment
        self._accept_physical_memory_boundary(valid and role=='sweep', row['BoundaryRecordMonoTime'])
        sampler = getattr(self,'p1_sampler',None)
        if getattr(self,'gpr_acquisition_strategy','legacy') == 'legacy' or sampler is None:return
        qc = np.array([row[k] for k in ('X1','Y1','X2','Y2')],dtype=float)
        qm = np.array([row[f'Act_q{k+1}'] for k in range(4)],dtype=float)
        sampler.observe(qc,qm,row['BoundaryRecordMonoTime'],valid,
                        self._p1_geometry_jacobian,row['CommandSendMonoTime'],
                        row['CommandDoneMonoTime'])
        self.gpr_sweep_coverage_cells = len(sampler.cells)
        self.gpr_sweep_coverage_fraction = len(sampler.cells) / float(6**4)
        try:self._write_active_acquisition_metadata()
        except OSError as exc:
            if hasattr(self.ui,'logTextEdit'):
                self.ui.logTextEdit.append('主动采集元数据更新失败 '+str(exc))


    def _resolve_module_resource_path(self, relative_path):
        """Support both standard Slicer Resources/UI and flat dev layouts."""
        standard_path = self.resourcePath(relative_path)
        if os.path.exists(standard_path):
            return standard_path
        module_dir = getattr(self, 'module_dir', None)
        if not module_dir:
            module_file = globals().get('__file__', 'module1.py')
            module_dir = os.path.dirname(os.path.abspath(module_file))
        for local_path in (os.path.join(module_dir, relative_path),
                           os.path.join(module_dir, os.path.basename(relative_path))):
            if os.path.exists(local_path):
                return local_path
        return standard_path

    def _ensure_experiment_data_dirs(self):
        os.makedirs(self.experiment_data_dir, exist_ok=True)
        os.makedirs(self.gpr_session_data_dir, exist_ok=True)
        os.makedirs(
            os.path.join(self.experiment_data_dir, 'ndi_dropout'),
            exist_ok=True,
        )

    @staticmethod
    def _ndi_dropout_motion_command_allowed(command, data_unavailable):
        """Only the hardware STOP command may pass during injected dropout."""
        normalized = str(command).strip().upper()
        return not bool(data_unavailable) or normalized == 'STOP'

    @staticmethod
    def _ndi_dropout_frame_decision(
        mode,
        requested_value,
        dropped_count,
        deadline_monotonic,
        receive_monotonic,
    ):
        """Return (suppress, completes_injection) for one new valid raw frame."""
        mode = str(mode).strip().lower()
        if mode == 'frames':
            requested_frames = max(1, int(requested_value))
            next_count = int(dropped_count) + 1
            return True, next_count >= requested_frames
        if mode == 'duration_ms':
            if not np.isfinite(deadline_monotonic):
                raise ValueError('duration dropout requires a finite deadline')
            suppress = float(receive_monotonic) < float(deadline_monotonic)
            return suppress, not suppress
        raise ValueError(f'unsupported NDI dropout mode: {mode}')

    @staticmethod
    def _ndi_dropout_event_fieldnames():
        return [
            'SchemaVersion', 'DropoutId', 'ExperimentSession', 'TrialIndex',
            'RunId', 'ControlMode', 'Mode', 'RequestedValue',
            'PlannedDroppedFrames', 'PlannedDuration_ms',
            'RequestWallTime', 'RequestMonoTime', 'DropoutStartWallTime',
            'DropoutStartMonoTime', 'DropoutEndWallTime',
            'DropoutEndMonoTime', 'RecoveryWallTime', 'RecoveryMonoTime',
            'SuppressionDuration_ms', 'ControllerDataGap_ms',
            'RecoveryLatency_ms', 'LastVisibleControllerFrameId',
            'FirstSuppressedRawFrameId', 'LastSuppressedRawFrameId',
            'RecoveryRawFrameId', 'ActualDroppedFrames',
            'BlockedMotionCommands', 'AcceptedMotionCommandsAfterLastValid',
            'StopAttempted', 'StopSendSucceeded', 'StopWallTime',
            'StopMonoTime', 'StopLatency_ms',
            'CompletionStatus', 'EndReason',
        ]

    @staticmethod
    def _ndi_dropout_frame_fieldnames():
        fields = [
            'SchemaVersion', 'DropoutId', 'ExperimentSession', 'TrialIndex',
            'HostWallTime', 'HostMonoTime', 'RawFrameId',
            'NdiDeviceTimestamp', 'TrackingQuality', 'Suppressed',
            'RecoveryFrame', 'ControllerFrameIdBefore',
        ]
        fields.extend(
            f'M{row}{column}' for row in range(4) for column in range(4)
        )
        return fields

    def _ndi_dropout_data_unavailable(self):
        return bool(
            getattr(self, 'ndi_dropout_active', False)
            or getattr(self, 'ndi_dropout_waiting_recovery', False)
        )

    def _ndi_dropout_run_id(self):
        context = getattr(self, 'active_control_experiment_context', None)
        if context:
            return str(context.get('run_id', ''))
        if getattr(self, 'sequence_motion_active', False):
            key = 'gpr' if self.sequence_use_gpr_compensation else 'open_loop'
            context = self.sequence_pass_context.get(key) or {}
            return str(context.get('run_id', ''))
        return ''

    def _update_ndi_dropout_ui(self, text=None):
        if hasattr(self.ui, 'injectNdiDropoutButton'):
            self.ui.injectNdiDropoutButton.enabled = not self._ndi_dropout_data_unavailable()
        if hasattr(self.ui, 'cancelNdiDropoutButton'):
            self.ui.cancelNdiDropoutButton.enabled = self._ndi_dropout_data_unavailable()
        if text is None:
            if self.ndi_dropout_active:
                text = (
                    f'正在注入丢帧：已屏蔽 '
                    f'{self.ndi_dropout_actual_dropped_frames} 帧原始 NDI 数据'
                )
            elif self.ndi_dropout_waiting_recovery:
                text = '丢帧屏蔽已结束，正在等待第一帧新的原始 NDI 数据恢复'
            else:
                text = '就绪：可进行软件注入的 NDI 完全丢帧实验'
        if hasattr(self.ui, 'ndiDropoutStatusLabel'):
            self.ui.ndiDropoutStatusLabel.text = str(text)

    def onInjectNdiDropoutButton(self):
        if self._ndi_dropout_data_unavailable():
            slicer.util.warningDisplay('NDI 丢帧注入仍在进行或等待恢复帧。')
            return
        if not self.tracker:
            slicer.util.warningDisplay('请先连接 NDI Tracker。')
            return
        if getattr(self, 'sweep_active', False):
            slicer.util.warningDisplay('GPR 训练数据采集期间不能注入丢帧。')
            return
        if any((
            getattr(self, 'waiting_for_calibration_move', False),
            getattr(self, 'waiting_for_calibration_return_home', False),
            getattr(self, 'waiting_for_dz_move', False),
        )):
            slicer.util.warningDisplay('标定运动期间不能注入丢帧。')
            return
        if not self._latest_ndi_frame_is_fresh():
            slicer.util.warningDisplay('开始注入前需要一个新鲜、有效的 NDI 帧。')
            return

        mode_text = '屏蔽帧数'
        mode_index = 0
        if hasattr(self.ui, 'ndiDropoutModeComboBox'):
            mode_text = str(self.ui.ndiDropoutModeComboBox.currentText)
            mode_index = int(self.ui.ndiDropoutModeComboBox.currentIndex)
        # The UI is localized; use the selected index rather than matching an
        # English label so duration-based dropout remains functional.
        mode = 'duration_ms' if mode_index == 1 else 'frames'
        value = 10
        if hasattr(self.ui, 'ndiDropoutValueSpinBox'):
            value = int(self.ui.ndiDropoutValueSpinBox.value)
        stop_threshold = 500
        if hasattr(self.ui, 'ndiDropoutStopSpinBox'):
            stop_threshold = int(self.ui.ndiDropoutStopSpinBox.value)

        context = self._experiment_context()
        now_wall = time.time()
        now_mono = time.monotonic()
        self.ndi_dropout_active = True
        self.ndi_dropout_waiting_recovery = False
        self.ndi_dropout_mode = mode
        self.ndi_dropout_requested_value = value
        self.ndi_dropout_requested_frames = value if mode == 'frames' else 0
        self.ndi_dropout_requested_duration_ms = (
            float(value) if mode == 'duration_ms' else 0.0
        )
        self.ndi_dropout_stop_threshold_ms = float(stop_threshold)
        self.ndi_dropout_deadline_monotonic = (
            now_mono + float(value) / 1000.0
            if mode == 'duration_ms' else np.nan
        )
        self.ndi_dropout_id = (
            f"{context['experiment_session']}_T{int(context['trial_index']):04d}_"
            f"dropout_{int(now_wall * 1000)}"
        )
        self.ndi_dropout_context = context
        self.ndi_dropout_context['run_id'] = self._ndi_dropout_run_id()
        if getattr(self, 'sequence_motion_active', False):
            active_mode = (
                'sequence_gpr'
                if self.sequence_use_gpr_compensation
                else 'sequence_open_loop'
            )
        elif getattr(self, 'control_active', False):
            active_mode = self.control_result_mode
        else:
            active_mode = getattr(self, 'control_mode', '')
        self.ndi_dropout_context['control_mode'] = str(active_mode)
        self.ndi_dropout_request_wall_time = now_wall
        self.ndi_dropout_request_monotonic = now_mono
        self.ndi_dropout_start_wall_time = now_wall
        self.ndi_dropout_start_monotonic = now_mono
        self.ndi_dropout_end_wall_time = np.nan
        self.ndi_dropout_end_monotonic = np.nan
        self.ndi_dropout_last_visible_frame_id = int(self.latest_ndi_frame_id)
        self.ndi_dropout_last_visible_receive_monotonic = float(
            self.latest_ndi_receive_monotonic
        )
        self.ndi_dropout_first_suppressed_frame_id = -1
        self.ndi_dropout_last_suppressed_frame_id = -1
        self.ndi_dropout_actual_dropped_frames = 0
        self.ndi_dropout_blocked_motion_commands = 0
        self.ndi_dropout_accepted_motion_commands = 0
        self.ndi_dropout_stop_issued = False
        self.ndi_dropout_stop_sent = False
        self.ndi_dropout_stop_wall_time = np.nan
        self.ndi_dropout_stop_monotonic = np.nan
        self.ndi_dropout_end_reason = ''
        self.ndi_dropout_event_logged = False
        if self.ndi_dropout_watchdog_timer:
            self.ndi_dropout_watchdog_timer.start()
        self._update_ndi_dropout_ui()
        mode_label = '持续时间（毫秒）' if mode == 'duration_ms' else '屏蔽帧数'
        self._set_experiment_status(
            f'NDI 丢帧实验 {self.ndi_dropout_id}：{mode_label}={value}'
        )
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                f'=== 开始软件注入式 NDI 完全丢帧：{mode_label}={value}，'
                f'STOP 阈值={stop_threshold} 毫秒 ==='
            )

    def onCancelNdiDropoutButton(self):
        if self.ndi_dropout_active:
            self._finish_ndi_dropout_suppression(
                time.time(), time.monotonic(), 'operator_cancel'
            )
            self._update_ndi_dropout_ui()
            return
        if self.ndi_dropout_waiting_recovery:
            self._update_ndi_dropout_ui(
                '正在等待第一帧新的有效原始 NDI 数据；缓存数据不能用于恢复'
            )

    def _finish_ndi_dropout_suppression(self, wall_time, monotonic_time, reason):
        if not self.ndi_dropout_active:
            return
        self.ndi_dropout_active = False
        self.ndi_dropout_waiting_recovery = True
        self.ndi_dropout_end_wall_time = float(wall_time)
        self.ndi_dropout_end_monotonic = float(monotonic_time)
        self.ndi_dropout_end_reason = str(reason)
        self._update_ndi_dropout_ui()

    def _write_ndi_dropout_frame(
        self,
        raw_transform_matrix,
        frame_id,
        ndi_timestamp,
        receive_wall_time,
        receive_monotonic,
        quality,
        suppressed,
        recovery_frame,
        controller_frame_before,
    ):
        self._ensure_experiment_data_dirs()
        path = os.path.join(
            self.experiment_data_dir, 'ndi_dropout', 'ndi_dropout_frames.csv'
        )
        context = self.ndi_dropout_context or {}
        row = {
            'SchemaVersion': 1,
            'DropoutId': self.ndi_dropout_id or '',
            'ExperimentSession': context.get('experiment_session', ''),
            'TrialIndex': context.get('trial_index', ''),
            'HostWallTime': float(receive_wall_time),
            'HostMonoTime': float(receive_monotonic),
            'RawFrameId': int(frame_id),
            'NdiDeviceTimestamp': float(ndi_timestamp),
            'TrackingQuality': float(quality),
            'Suppressed': int(bool(suppressed)),
            'RecoveryFrame': int(bool(recovery_frame)),
            'ControllerFrameIdBefore': int(controller_frame_before),
        }
        matrix = np.asarray(raw_transform_matrix, dtype=float).reshape(4, 4)
        for matrix_row in range(4):
            for matrix_column in range(4):
                row[f'M{matrix_row}{matrix_column}'] = float(
                    matrix[matrix_row, matrix_column]
                )
        exists = os.path.exists(path)
        with open(path, 'a', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(
                stream, fieldnames=self._ndi_dropout_frame_fieldnames()
            )
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    def _write_ndi_dropout_event(
        self,
        completion_status,
        recovery_frame_id=-1,
        recovery_wall_time=np.nan,
        recovery_monotonic=np.nan,
    ):
        if self.ndi_dropout_event_logged or not self.ndi_dropout_id:
            return
        self._ensure_experiment_data_dirs()
        path = os.path.join(
            self.experiment_data_dir, 'ndi_dropout', 'ndi_dropout_events.csv'
        )
        context = self.ndi_dropout_context or {}
        suppression_duration = (
            1000.0 * (
                float(self.ndi_dropout_end_monotonic)
                - float(self.ndi_dropout_start_monotonic)
            )
            if np.isfinite(self.ndi_dropout_end_monotonic)
            and np.isfinite(self.ndi_dropout_start_monotonic)
            else np.nan
        )
        controller_gap = (
            1000.0 * (
                float(recovery_monotonic)
                - float(self.ndi_dropout_last_visible_receive_monotonic)
            )
            if np.isfinite(recovery_monotonic)
            and np.isfinite(self.ndi_dropout_last_visible_receive_monotonic)
            else np.nan
        )
        recovery_latency = (
            1000.0 * (
                float(recovery_monotonic)
                - float(self.ndi_dropout_end_monotonic)
            )
            if np.isfinite(recovery_monotonic)
            and np.isfinite(self.ndi_dropout_end_monotonic)
            else np.nan
        )
        stop_latency = (
            1000.0 * (
                float(self.ndi_dropout_stop_monotonic)
                - float(self.ndi_dropout_start_monotonic)
            )
            if np.isfinite(self.ndi_dropout_stop_monotonic)
            and np.isfinite(self.ndi_dropout_start_monotonic)
            else np.nan
        )
        row = {
            'SchemaVersion': 1,
            'DropoutId': self.ndi_dropout_id,
            'ExperimentSession': context.get('experiment_session', ''),
            'TrialIndex': context.get('trial_index', ''),
            'RunId': context.get('run_id', ''),
            'ControlMode': context.get('control_mode', ''),
            'Mode': self.ndi_dropout_mode,
            'RequestedValue': self.ndi_dropout_requested_value,
            'PlannedDroppedFrames': self.ndi_dropout_requested_frames,
            'PlannedDuration_ms': self.ndi_dropout_requested_duration_ms,
            'RequestWallTime': self.ndi_dropout_request_wall_time,
            'RequestMonoTime': self.ndi_dropout_request_monotonic,
            'DropoutStartWallTime': self.ndi_dropout_start_wall_time,
            'DropoutStartMonoTime': self.ndi_dropout_start_monotonic,
            'DropoutEndWallTime': self.ndi_dropout_end_wall_time,
            'DropoutEndMonoTime': self.ndi_dropout_end_monotonic,
            'RecoveryWallTime': recovery_wall_time,
            'RecoveryMonoTime': recovery_monotonic,
            'SuppressionDuration_ms': suppression_duration,
            'ControllerDataGap_ms': controller_gap,
            'RecoveryLatency_ms': recovery_latency,
            'LastVisibleControllerFrameId': self.ndi_dropout_last_visible_frame_id,
            'FirstSuppressedRawFrameId': self.ndi_dropout_first_suppressed_frame_id,
            'LastSuppressedRawFrameId': self.ndi_dropout_last_suppressed_frame_id,
            'RecoveryRawFrameId': int(recovery_frame_id),
            'ActualDroppedFrames': self.ndi_dropout_actual_dropped_frames,
            'BlockedMotionCommands': self.ndi_dropout_blocked_motion_commands,
            'AcceptedMotionCommandsAfterLastValid': self.ndi_dropout_accepted_motion_commands,
            'StopAttempted': int(bool(self.ndi_dropout_stop_issued)),
            'StopSendSucceeded': int(bool(self.ndi_dropout_stop_sent)),
            'StopWallTime': self.ndi_dropout_stop_wall_time,
            'StopMonoTime': self.ndi_dropout_stop_monotonic,
            'StopLatency_ms': stop_latency,
            'CompletionStatus': str(completion_status),
            'EndReason': self.ndi_dropout_end_reason,
        }
        exists = os.path.exists(path)
        with open(path, 'a', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(
                stream, fieldnames=self._ndi_dropout_event_fieldnames()
            )
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        self.ndi_dropout_event_logged = True

    def _issue_ndi_dropout_stop(self):
        if self.ndi_dropout_stop_issued:
            return
        self.ndi_dropout_stop_issued = True
        self.ndi_dropout_stop_wall_time = time.time()
        self.ndi_dropout_stop_monotonic = time.monotonic()
        # Queue the hardware stop before any controller/sequence cleanup that
        # may write audit files.  STOP itself is always dispatched off the GUI
        # thread by send_serial_command().
        if self.serial_controller and self.serial_controller.connected:
            self.ndi_dropout_stop_sent = bool(self.send_serial_command('STOP'))
        if self.ndi_dropout_watchdog_timer:
            self.ndi_dropout_watchdog_timer.stop()
        if getattr(self, 'control_active', False):
            self.stop_feedback_control(hardware_stop=False)
        if self._sequence_busy():
            self._abort_target_sequence('NDI dropout safety stop', send_stop=False)
        if getattr(self, 'waiting_for_open_loop_done', False):
            self._clear_pending_open_loop(clear_event_history=True)
        self.is_motor_moving = False
        stop_status = (
            '已发送硬件 STOP'
            if self.ndi_dropout_stop_sent
            else '无法确认硬件 STOP 是否发送成功'
        )
        self._set_experiment_status(
            f'NDI 丢帧：{stop_status}；正在等待恢复'
        )
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                f'NDI 丢帧达到安全阈值：{stop_status}。'
            )

    def _enforce_ndi_dropout_stop_threshold(self):
        if not self._ndi_dropout_data_unavailable() or self.ndi_dropout_stop_issued:
            return
        if not np.isfinite(self.ndi_dropout_start_monotonic):
            return
        elapsed_ms = 1000.0 * (
            time.monotonic() - float(self.ndi_dropout_start_monotonic)
        )
        if elapsed_ms >= float(self.ndi_dropout_stop_threshold_ms):
            self._issue_ndi_dropout_stop()

    def _reset_ndi_runtime_after_dropout(self):
        self.ukf.reset_state()
        self.prev_delta_q_star = np.zeros(4)
        self.prev_delta_q_cmd = np.zeros(4)
        self.prev_prev_delta_q_cmd = np.zeros(4)
        self.prev_delta_q_cmd_smoothed = None
        self.prev_feedback_command_smoothed = None
        self.gpr_prev_q_m = None
        self.gpr_prev_prev_q_m = None
        self.gpr_current_ukf_state = None
        self.prev_q_reference = None
        self.pending_open_loop_q_m = None
        self.pending_open_loop_command = None
        self.pending_open_loop_uses_gpr = False
        self.sequence_pending_nominal_state = None
        self.sequence_pending_q_m = None
        self.sequence_pending_command = None
        self.sequence_pending_gpr_info = None
        self.last_control_ndi_frame_id = -1
        self.last_gpr_recorded_frame_id = -1
        self._reset_control_measurement_filter()
        self._reset_ray_stability_state()

    def _complete_ndi_dropout_recovery(
        self, frame_id, recovery_wall_time, recovery_monotonic
    ):
        self.ndi_dropout_active = False
        self.ndi_dropout_waiting_recovery = False
        if self.ndi_dropout_watchdog_timer:
            self.ndi_dropout_watchdog_timer.stop()
        self._reset_ndi_runtime_after_dropout()
        self._write_ndi_dropout_event(
            'recovered',
            recovery_frame_id=frame_id,
            recovery_wall_time=recovery_wall_time,
            recovery_monotonic=recovery_monotonic,
        )
        status = (
            'NDI 丢帧已恢复（已触发安全 STOP），请重新启动运动试验'
            if self.ndi_dropout_stop_issued
            else 'NDI 丢帧已恢复，控制器历史已冷启动'
        )
        self._update_ndi_dropout_ui(status)
        self._set_experiment_status(status)
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                f'NDI 恢复帧 {int(frame_id)} 已建立新边界；UKF 与 GPR 历史已重置。'
            )

    @staticmethod
    def _safe_file_token(value, fallback='item'):
        token = ''.join(
            character if (character.isalnum() or character in '-_') else '_'
            for character in str(value).strip()
        ).strip('_')
        return (token or fallback)[:64]

    @staticmethod
    def _parse_four_axis_state(text):
        normalized = str(text).translate(str.maketrans({
            ',': ' ', ';': ' ', '，': ' ', '；': ' ',
        }))
        tokens = normalized.split()
        if len(tokens) != 4:
            raise ValueError('必须输入 X1 Y1 X2 Y2 共 4 个数值。')
        values = np.asarray([float(token) for token in tokens], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError('四轴值必须全部为有限数。')
        return values

    @staticmethod
    def _compute_ukf_joint_comparison(
        raw_state, ukf_state, reference_state, prior_state=None
    ):
        raw_state = np.asarray(raw_state, dtype=float).reshape(4)
        ukf_state = np.asarray(ukf_state, dtype=float).reshape(4)
        reference_state = np.asarray(reference_state, dtype=float).reshape(4)
        prior_state = (
            np.full(4, np.nan) if prior_state is None
            else np.asarray(prior_state, dtype=float).reshape(4)
        )
        if not all(np.all(np.isfinite(values)) for values in (
            raw_state, ukf_state, reference_state
        )):
            raise ValueError('UKF 比较要求三组四轴值均为有限数。')

        raw_error = raw_state - reference_state
        ukf_error = ukf_state - reference_state
        prior_error = (
            prior_state - reference_state
            if np.all(np.isfinite(prior_state)) else np.full(4, np.nan)
        )
        raw_rmse = float(np.sqrt(np.mean(np.square(raw_error))))
        ukf_rmse = float(np.sqrt(np.mean(np.square(ukf_error))))
        prior_rmse = (
            float(np.sqrt(np.mean(np.square(prior_error))))
            if np.all(np.isfinite(prior_error)) else np.nan
        )
        improvement_percent = (
            float(100.0 * (1.0 - ukf_rmse / raw_rmse))
            if raw_rmse > np.finfo(float).eps else np.nan
        )
        return {
            'raw_state': raw_state.copy(),
            'prior_state': prior_state.copy(),
            'ukf_state': ukf_state.copy(),
            'reference_state': reference_state.copy(),
            'raw_error': raw_error,
            'prior_error': prior_error,
            'ukf_error': ukf_error,
            'raw_rmse': raw_rmse,
            'prior_rmse': prior_rmse,
            'ukf_rmse': ukf_rmse,
            'improvement_percent': improvement_percent,
            'posterior_improvement_vs_prior_percent': (
                float(100.0 * (1.0 - ukf_rmse / prior_rmse))
                if np.isfinite(prior_rmse)
                and prior_rmse > np.finfo(float).eps else np.nan
            ),
        }

    @staticmethod
    def _summarize_ukf_joint_comparisons(
        records, independent_truth_only=False, reference_source=None
    ):
        records = list(records or [])
        valid_rows = []
        for record in records:
            if (
                reference_source is not None
                and record.get('ReferenceSource') != reference_source
            ):
                continue
            if independent_truth_only and not bool(
                int(record.get('ReferenceIsIndependentTruth', 0) or 0)
            ):
                continue
            try:
                raw_error = float(record.get('RawError_mm', np.nan))
                ukf_error = float(record.get('UkfError_mm', np.nan))
            except (TypeError, ValueError):
                continue
            if np.isfinite(raw_error) and np.isfinite(ukf_error):
                valid_rows.append((record, raw_error, ukf_error))

        event_keys = {
            (
                str(record.get('RunId', '')),
                int(record.get('EventIndex', -1)),
                int(record.get('NdiFrameId', -1)),
            )
            for record, _, _ in valid_rows
        }
        if not valid_rows:
            return {
                'event_count': 0,
                'axis_sample_count': 0,
                'raw_rmse': np.nan,
                'ukf_rmse': np.nan,
                'improvement_percent': np.nan,
            }

        raw_errors = np.asarray([row[1] for row in valid_rows], dtype=float)
        ukf_errors = np.asarray([row[2] for row in valid_rows], dtype=float)
        raw_rmse = float(np.sqrt(np.mean(np.square(raw_errors))))
        ukf_rmse = float(np.sqrt(np.mean(np.square(ukf_errors))))
        improvement_percent = (
            float(100.0 * (1.0 - ukf_rmse / raw_rmse))
            if raw_rmse > np.finfo(float).eps else np.nan
        )
        return {
            'event_count': len(event_keys),
            'axis_sample_count': len(valid_rows),
            'raw_rmse': raw_rmse,
            'ukf_rmse': ukf_rmse,
            'improvement_percent': improvement_percent,
        }

    def _current_ukf_validation_reference(self,command_state_proxy):
        self._last_reference_evidence = None
        source=getattr(self,'ukf_reference_source','command_proxy')
        if source=='external_ground_truth':
            match=self._synced_axis_reference()
            if match is not None:return match['value'].copy(),'external_ground_truth',1
            return np.full(4,np.nan),'external_ground_truth',0
        if source=='external_manual':
            truth=getattr(self,'ukf_external_truth',None)
            if truth is not None and getattr(self,'ukf_external_truth_pending',False):
                value=np.asarray(truth,float).reshape(4)
                if np.isfinite(value).all():return value.copy(),'external_manual_unsynchronized',0
            return np.full(4,np.nan),'external_manual_unsynchronized',0
        proxy=np.asarray(command_state_proxy,float).reshape(4)
        return (proxy.copy() if np.isfinite(proxy).all() else np.full(4,np.nan)),'command_state_proxy',0

    def _record_ukf_joint_comparison(
        self, raw_state, prior_state, ukf_state, command_state_proxy,
        ndi_frame_id, mode
    ):
        raw_state = np.asarray(raw_state, dtype=float).reshape(4)
        prior_state = np.asarray(prior_state, dtype=float).reshape(4)
        ukf_state = np.asarray(ukf_state, dtype=float).reshape(4)
        reference, reference_source, is_independent_truth = (
            self._current_ukf_validation_reference(command_state_proxy)
        )
        reference_available = int(np.all(np.isfinite(reference)))
        if reference_available:
            comparison = self._compute_ukf_joint_comparison(
                raw_state, ukf_state, reference, prior_state=prior_state
            )
        else:
            comparison = {
                'raw_state': raw_state.copy(),
                'prior_state': prior_state.copy(),
                'ukf_state': ukf_state.copy(),
                'reference_state': np.full(4, np.nan),
                'raw_error': np.full(4, np.nan),
                'prior_error': np.full(4, np.nan),
                'ukf_error': np.full(4, np.nan),
                'raw_rmse': np.nan,
                'prior_rmse': np.nan,
                'ukf_rmse': np.nan,
                'improvement_percent': np.nan,
                'posterior_improvement_vs_prior_percent': np.nan,
            }

        context = (
            self.active_control_experiment_context
            if self.active_control_experiment_context is not None
            else self._experiment_context()
        )
        wall_time = time.time()
        event_index = int(getattr(self, 'control_iteration_counter', 0))
        frame_snapshot = getattr(self, '_control_frame_snapshot', None) or {}
        frame_clock = frame_snapshot.get('clock_fields') or {}
        reference_evidence = (getattr(self, '_last_reference_evidence', None) or {}) if is_independent_truth else {}
        event_rows = []
        axis_names = ('X1', 'Y1', 'X2', 'Y2')
        for axis, axis_name in enumerate(axis_names):
            event_rows.append({
                'SchemaVersion': 2,
                'ExperimentSession': context['experiment_session'],
                'TrialIndex': context['trial_index'],
                'RunId': context.get('run_id', ''),
                'Mode': str(mode),
                'EventIndex': event_index,
                'NdiFrameId': int(ndi_frame_id),
                'HostWallTime': wall_time,
                'HostMonoTime': time.monotonic(),
                'NdiReceiveMonoTime': frame_snapshot.get('receive_monotonic',np.nan),
                'NdiCaptureHostMonoTime': frame_clock.get('capture_host_s',np.nan),
                'NdiCaptureLowerMonoTime': frame_clock.get('lower_host_s',np.nan),
                'NdiCaptureUpperMonoTime': frame_clock.get('upper_host_s',np.nan),
                'NdiClockMappingDigest': frame_clock.get('mapping_digest',''),
                'NdiClockEvidencePath': frame_snapshot.get('clock_evidence_path',''),
                'NdiClockEvidenceSHA256': frame_snapshot.get('clock_evidence_sha256',''),
                'ReferenceSyncError_s': getattr(self,'_last_reference_time_error_s',np.nan) if is_independent_truth else np.nan,
                'ReferenceCaptureMonoTime': reference_evidence.get('reference_time',np.nan),
                'ReferenceTimeUncertainty_s': reference_evidence.get('time_uncertainty_s',np.nan),
                'ReferencePositionUncertainty_mm': reference_evidence.get('position_uncertainty_mm',np.nan),
                'ReferenceClockMappingDigest': reference_evidence.get('clock_mapping_digest',''),
                'ReferenceClockEvidencePath': reference_evidence.get('clock_evidence_path',''),
                'ReferenceClockEvidenceSHA256': reference_evidence.get('clock_evidence_sha256',''),
                'ReferenceSourceSHA256': reference_evidence.get('reference_source_sha256',''),
                'ReferenceSource': reference_source,
                'ReferenceAvailable': reference_available,
                'ReferenceIsIndependentTruth': int(is_independent_truth),
                'Axis': axis_name,
                'RawJoint_mm': float(comparison['raw_state'][axis]),
                'UkfPriorJoint_mm': float(comparison['prior_state'][axis]),
                'UkfJoint_mm': float(comparison['ukf_state'][axis]),
                'ReferenceJoint_mm': float(
                    comparison['reference_state'][axis]
                ),
                'RawError_mm': float(comparison['raw_error'][axis]),
                'UkfPriorError_mm': float(comparison['prior_error'][axis]),
                'UkfError_mm': float(comparison['ukf_error'][axis]),
                'RawAbsError_mm': float(abs(comparison['raw_error'][axis])),
                'UkfPriorAbsError_mm': float(abs(comparison['prior_error'][axis])),
                'UkfAbsError_mm': float(abs(comparison['ukf_error'][axis])),
            })
        self.ukf_joint_comparison_records.extend(event_rows)

        # An entered ground-truth vector is valid for exactly the next
        # estimator event, preventing a stale manual value being reused.
        if is_independent_truth or reference_source == 'external_manual_unsynchronized':
            self.ukf_external_truth_pending = False
        self._update_ukf_comparison_ui(comparison, reference_source)
        comparison.update({
            'reference_source': reference_source,
            'reference_available': reference_available,
            'reference_is_independent_truth': int(is_independent_truth),
        })
        return comparison

    def _record_ukf_diagnostic_event(self, measured_state, ndi_frame_id, mode):
        """Record a complete UKF predict/update snapshot, including rejections."""
        measured_state = np.asarray(measured_state, dtype=float).reshape(4)
        prior = np.asarray(
            getattr(self.ukf, 'last_prior_state', np.full(12, np.nan)),
            dtype=float,
        ).reshape(12)
        posterior = np.asarray(
            getattr(self.ukf, 'last_posterior_state', np.full(12, np.nan)),
            dtype=float,
        ).reshape(12)
        prior_cov = np.asarray(
            getattr(self.ukf, 'last_prior_covariance', np.full((12, 12), np.nan)),
            dtype=float,
        ).reshape(12, 12)
        posterior_cov = np.asarray(
            getattr(self.ukf, 'last_posterior_covariance', np.full((12, 12), np.nan)),
            dtype=float,
        ).reshape(12, 12)
        measurement = np.asarray(
            getattr(self.ukf, 'last_measurement', np.full(6, np.nan)),
            dtype=float,
        ).reshape(6)
        predicted_measurement = np.asarray(
            getattr(self.ukf, 'last_predicted_measurement', np.full(6, np.nan)),
            dtype=float,
        ).reshape(6)
        innovation = np.asarray(
            getattr(self.ukf, 'last_innovation', np.full(6, np.nan)),
            dtype=float,
        ).reshape(6)
        innovation_cov = np.asarray(
            getattr(self.ukf, 'last_innovation_covariance', np.full((6, 6), np.nan)),
            dtype=float,
        ).reshape(6, 6)
        gain = np.asarray(
            getattr(self.ukf, 'last_kalman_gain', np.full((12, 6), np.nan)),
            dtype=float,
        ).reshape(12, 6)
        correction = np.asarray(
            getattr(self.ukf, 'last_state_correction', np.full(12, np.nan)),
            dtype=float,
        ).reshape(12)
        context = (
            self.active_control_experiment_context
            if self.active_control_experiment_context is not None
            else self._experiment_context()
        )
        prior_joint_residual = measured_state - prior[0:4]
        posterior_joint_residual = measured_state - posterior[0:4]
        record = {
            'SchemaVersion': 1,
            'ExperimentSession': context['experiment_session'],
            'TrialIndex': context['trial_index'],
            'RunId': context.get('run_id', ''),
            'Mode': str(mode),
            'EventIndex': int(getattr(self, 'control_iteration_counter', 0)),
            'NdiFrameId': int(ndi_frame_id),
            'HostWallTime': time.time(),
            'UpdateAccepted': int(bool(getattr(
                self.ukf, 'last_update_accepted', False
            ))),
            'InnovationMahalanobis': float(getattr(
                self.ukf, 'last_innovation_mahalanobis', np.nan
            )),
            'InnovationGateThreshold': float(getattr(
                self.ukf, 'innovation_gate_threshold', np.nan
            )),
            'PriorToMeasuredJointRmse_mm': float(np.sqrt(np.mean(
                np.square(prior_joint_residual)
            ))),
            'PosteriorToMeasuredJointRmse_mm': float(np.sqrt(np.mean(
                np.square(posterior_joint_residual)
            ))),
            'StateCorrectionNorm_mm': float(np.linalg.norm(correction[0:4])),
            'InnovationPositionNorm_mm': float(np.linalg.norm(innovation[0:3])),
            'InnovationDirectionNorm': float(np.linalg.norm(innovation[3:6])),
        }
        for axis in range(4):
            record.update({
                f'MeasuredAxis_{axis + 1}': float(measured_state[axis]),
                f'PriorAxis_{axis + 1}': float(prior[axis]),
                f'PosteriorAxis_{axis + 1}': float(posterior[axis]),
                f'PriorJointResidual_{axis + 1}': float(
                    prior_joint_residual[axis]
                ),
                f'PosteriorJointResidual_{axis + 1}': float(
                    posterior_joint_residual[axis]
                ),
                f'StateCorrection_{axis + 1}': float(correction[axis]),
                f'PriorStd_{axis + 1}': float(np.sqrt(max(
                    prior_cov[axis, axis], 0.0
                ))),
                f'PosteriorStd_{axis + 1}': float(np.sqrt(max(
                    posterior_cov[axis, axis], 0.0
                ))),
            })
            for covariance_axis in range(4):
                record[
                    f'PriorCovAxis{axis + 1}_Axis{covariance_axis + 1}'
                ] = float(prior_cov[axis, covariance_axis])
                record[
                    f'PosteriorCovAxis{axis + 1}_Axis{covariance_axis + 1}'
                ] = float(posterior_cov[axis, covariance_axis])
        state_labels = tuple(
            [f'QCurrent{axis + 1}' for axis in range(4)]
            + [f'QPrevious{axis + 1}' for axis in range(4)]
            + [f'UPrevious{axis + 1}' for axis in range(4)]
        )
        for state_axis, state_label in enumerate(state_labels):
            record.update({
                f'PriorState_{state_label}': float(prior[state_axis]),
                f'PosteriorState_{state_label}': float(posterior[state_axis]),
                f'StateCorrection_{state_label}': float(correction[state_axis]),
                f'PriorStd_{state_label}': float(np.sqrt(max(
                    prior_cov[state_axis, state_axis], 0.0
                ))),
                f'PosteriorStd_{state_label}': float(np.sqrt(max(
                    posterior_cov[state_axis, state_axis], 0.0
                ))),
            })
        measurement_labels = (
            'StartX_mm', 'StartY_mm', 'StartZ_mm',
            'DirectionX', 'DirectionY', 'DirectionZ',
        )
        measurement_noise = np.asarray(self.ukf.R, dtype=float).reshape(6, 6)
        for measurement_axis, label in enumerate(measurement_labels):
            innovation_variance = float(
                innovation_cov[measurement_axis, measurement_axis]
            )
            normalized_innovation = (
                float(innovation[measurement_axis] / np.sqrt(innovation_variance))
                if np.isfinite(innovation_variance)
                and innovation_variance > 0.0 else np.nan
            )
            record.update({
                f'Measurement_{label}': float(measurement[measurement_axis]),
                f'PredictedMeasurement_{label}': float(
                    predicted_measurement[measurement_axis]
                ),
                f'Innovation_{label}': float(innovation[measurement_axis]),
                f'NormalizedInnovation_{label}': normalized_innovation,
                f'InnovationVariance_{label}': innovation_variance,
                f'MeasurementNoiseVariance_{label}': float(
                    measurement_noise[measurement_axis, measurement_axis]
                ),
            })
            for covariance_axis, covariance_label in enumerate(
                measurement_labels
            ):
                record[
                    f'InnovationCovariance_{label}_{covariance_label}'
                ] = float(innovation_cov[measurement_axis, covariance_axis])
            for state_axis, state_label in enumerate(state_labels):
                record[f'KalmanGain_{state_label}_{label}'] = float(
                    gain[state_axis, measurement_axis]
                )
        self.ukf_diagnostic_records.append(record)
        return record

    def _update_ukf_comparison_ui(self, comparison=None, reference_source=None):
        if not hasattr(self, 'ui'):
            return
        records = getattr(self, 'ukf_joint_comparison_records', [])
        if hasattr(self.ui, 'ukfComparisonTableWidget'):
            table = self.ui.ukfComparisonTableWidget
            axis_names = ('X1', 'Y1', 'X2', 'Y2')
            values = None if comparison is None else (
                comparison['raw_state'], comparison['ukf_state'],
                comparison['reference_state'], comparison['raw_error'],
                comparison['ukf_error'],
            )
            for row, axis_name in enumerate(axis_names):
                table.setItem(row, 0, qt.QTableWidgetItem(axis_name))
                for column in range(1, 6):
                    value = (
                        np.nan if values is None
                        else float(values[column - 1][row])
                    )
                    text_value = (
                        f'{value:.4f}' if np.isfinite(value) else '--'
                    )
                    table.setItem(
                        row, column, qt.QTableWidgetItem(text_value)
                    )

        if not hasattr(self.ui, 'ukfComparisonSummaryLabel'):
            return
        source = reference_source or (
            'external_ground_truth'
            if getattr(self, 'ukf_reference_source', 'command_proxy')
            == 'external_ground_truth' else 'command_state_proxy'
        )
        if source == 'external_ground_truth':
            summary = self._summarize_ukf_joint_comparisons(
                records, independent_truth_only=True
            )
            if summary['event_count'] == 0:
                text_value = (
                    '已准备下一事件的外部独立真值。'
                    if getattr(self, 'ukf_external_truth_pending', False)
                    else '外部独立真值尚未应用；当前事件不计算 UKF 验真指标。'
                )
            else:
                improvement = summary['improvement_percent']
                improvement_text = (
                    f'{improvement:.2f}%'
                    if np.isfinite(improvement) else '不可定义'
                )
                pending_text = (
                    '；已准备下一事件真值'
                    if getattr(self, 'ukf_external_truth_pending', False)
                    else '；下一事件前需重新应用同步真值'
                )
                text_value = (
                    f"独立真值事件 {summary['event_count']}；"
                    f"未滤波 RMSE={summary['raw_rmse']:.4f} mm，"
                    f"UKF RMSE={summary['ukf_rmse']:.4f} mm，"
                    f"改善率={improvement_text}{pending_text}"
                )
        else:
            summary = self._summarize_ukf_joint_comparisons(
                records, reference_source='command_state_proxy'
            )
            if summary['event_count'] == 0:
                text_value = '命令状态代理（非真值）；尚无 UKF 状态比较数据。'
            else:
                improvement = summary['improvement_percent']
                improvement_text = (
                    f'{improvement:.2f}%'
                    if np.isfinite(improvement) else '不可定义'
                )
                text_value = (
                    f"命令状态代理（非真值）；事件 {summary['event_count']}；"
                    f"未滤波 RMSE={summary['raw_rmse']:.4f} mm，"
                    f"UKF RMSE={summary['ukf_rmse']:.4f} mm，"
                    f"相对代理改善率={improvement_text}。"
                )
        self.ui.ukfComparisonSummaryLabel.setText(text_value)

    def onUkfReferenceSourceChanged(self,index):
        source=('command_proxy','external_manual','external_ground_truth')[min(max(int(index),0),2)]
        self.ukf_reference_source=source
        if hasattr(self.ui,'ukfExternalTruthEdit'):self.ui.ukfExternalTruthEdit.setEnabled(index==1)
        if hasattr(self.ui,'applyUkfExternalTruthButton'):self.ui.applyUkfExternalTruthButton.setEnabled(index==1)
        self._update_ukf_comparison_ui(reference_source='external_ground_truth' if index==2 else 'command_state_proxy')

    def onApplyUkfExternalTruthButton(self):
        try:
            truth = self._parse_four_axis_state(
                self.ui.ukfExternalTruthEdit.text
            )
        except (TypeError, ValueError) as exc:
            slicer.util.warningDisplay(f'外部真值格式错误：{exc}')
            return
        self.ukf_external_truth = truth.copy()
        self.ukf_external_truth_pending = True
        self.ukf_external_truth_applied_wall_time = time.time()
        self.ukf_reference_source = 'external_manual'
        if hasattr(self.ui, 'ukfReferenceSourceComboBox'):
            self.ui.ukfReferenceSourceComboBox.setCurrentIndex(1)
        self._update_ukf_comparison_ui(reference_source='external_ground_truth')
        if hasattr(self.ui, 'logTextEdit'):
            values = ' '.join(f'{value:.4f}' for value in truth)
            self.ui.logTextEdit.append(
                f'已应用下一控制事件的手动参考（未同步，不计独立验真）：{values} mm'
            )

    def onExportUkfComparisonButton(self):
        path = self._export_ukf_joint_comparison(
            getattr(self, 'ukf_joint_comparison_records', []),
            mode=getattr(self, 'control_result_mode', 'ukf'),
            context=getattr(self, 'active_control_experiment_context', None),
        )
        if path is None:
            slicer.util.warningDisplay('当前没有可导出的 UKF 关节比较数据。')

    def _export_ukf_joint_comparison(self, records, mode=None, context=None):
        records = list(records or [])
        if not records:
            return None
        self._ensure_experiment_data_dirs()
        first = records[0]
        context = dict(context or {
            'experiment_session': first.get('ExperimentSession', 'session'),
            'trial_index': first.get('TrialIndex', 0),
            'run_id': first.get('RunId', ''),
        })
        mode = str(mode or first.get('Mode', 'ukf'))
        run_token = context.get('run_id') or context.get(
            'experiment_session', 'session'
        )
        filename = (
            f'ukf_joint_comparison_{self._safe_file_token(mode)}_'
            f'{self._safe_file_token(run_token)}.csv'
        )
        path = os.path.join(self.experiment_data_dir, filename)
        fieldnames = [
            'SchemaVersion', 'ExperimentSession', 'TrialIndex', 'RunId',
            'Mode', 'EventIndex', 'NdiFrameId', 'HostWallTime', 'HostMonoTime',
            'NdiReceiveMonoTime', 'NdiCaptureHostMonoTime', 'NdiCaptureLowerMonoTime',
            'NdiCaptureUpperMonoTime', 'NdiClockMappingDigest', 'NdiClockEvidencePath',
            'NdiClockEvidenceSHA256', 'ReferenceSyncError_s', 'ReferenceCaptureMonoTime',
            'ReferenceTimeUncertainty_s', 'ReferencePositionUncertainty_mm',
            'ReferenceClockMappingDigest', 'ReferenceClockEvidencePath',
            'ReferenceClockEvidenceSHA256', 'ReferenceSourceSHA256',
            'ReferenceSource', 'ReferenceAvailable',
            'ReferenceIsIndependentTruth', 'Axis', 'RawJoint_mm',
            'UkfPriorJoint_mm', 'UkfJoint_mm', 'ReferenceJoint_mm',
            'RawError_mm', 'UkfPriorError_mm', 'UkfError_mm',
            'RawAbsError_mm', 'UkfPriorAbsError_mm', 'UkfAbsError_mm',
        ]
        with open(path, 'w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        self.last_ukf_comparison_export_path = path
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(f'UKF 关节比较：{path}')
        return path

    def _export_ukf_diagnostics(self, records, mode=None, context=None):
        records = list(records or [])
        if not records:
            return None
        self._ensure_experiment_data_dirs()
        first = records[0]
        context = dict(context or {
            'experiment_session': first.get('ExperimentSession', 'session'),
            'trial_index': first.get('TrialIndex', 0),
            'run_id': first.get('RunId', ''),
        })
        mode = str(mode or first.get('Mode', 'ukf'))
        run_token = context.get('run_id') or context.get(
            'experiment_session', 'session'
        )
        filename = (
            f'ukf_diagnostics_{self._safe_file_token(mode)}_'
            f'{self._safe_file_token(run_token)}.csv'
        )
        path = os.path.join(self.experiment_data_dir, filename)
        fieldnames = list(records[0].keys())
        with open(path, 'w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(f'UKF diagnostic trace: {path}')
            nis_values = np.asarray([
                float(record.get('InnovationMahalanobis', np.nan))
                for record in records
            ], dtype=float)
            nis_values = nis_values[np.isfinite(nis_values)]
            accepted_count = sum(
                int(record.get('UpdateAccepted', 0) or 0)
                for record in records
            )
            prior_rmse_values = np.asarray([
                float(record.get('PriorToMeasuredJointRmse_mm', np.nan))
                for record in records
            ], dtype=float)
            posterior_rmse_values = np.asarray([
                float(record.get('PosteriorToMeasuredJointRmse_mm', np.nan))
                for record in records
            ], dtype=float)
            prior_rmse_values = prior_rmse_values[
                np.isfinite(prior_rmse_values)
            ]
            posterior_rmse_values = posterior_rmse_values[
                np.isfinite(posterior_rmse_values)
            ]
            self.ui.logTextEdit.append(
                'UKF diagnostic summary: '
                f'events={len(records)}, accepted={accepted_count}, '
                f'NIS mean={np.mean(nis_values) if len(nis_values) else np.nan:.4f}, '
                f'NIS median={np.median(nis_values) if len(nis_values) else np.nan:.4f}, '
                'prior/measured RMSE mean='
                f'{np.mean(prior_rmse_values) if len(prior_rmse_values) else np.nan:.4f} mm, '
                'posterior/measured RMSE mean='
                f'{np.mean(posterior_rmse_values) if len(posterior_rmse_values) else np.nan:.4f} mm.'
            )
        return path

    def _initialize_experiment_ui(self):
        self._ensure_experiment_data_dirs()
        self._ensure_attempt_journal()
        if hasattr(self.ui, 'experimentSessionEdit'):
            self.ui.experimentSessionEdit.setText(self.experiment_session_id)
        if hasattr(self.ui, 'experimentTrialSpinBox'):
            self.ui.experimentTrialSpinBox.setValue(self.experiment_trial_index)
        if hasattr(self.ui, 'gprEventCountSpinBox'):
            self.ui.gprEventCountSpinBox.setValue(self.gpr_sweep_event_count)
        if hasattr(self.ui, 'ukfReferenceSourceComboBox'):
            self.ui.ukfReferenceSourceComboBox.setCurrentIndex(
                1 if self.ukf_reference_source == 'external_ground_truth' else 0
            )
        self.onUkfReferenceSourceChanged(
            1 if self.ukf_reference_source == 'external_ground_truth' else 0
        )
        self._update_gpr_selection_label()
        self._set_experiment_status('就绪：刚性头模')
        self._update_experiment_button_text()
        self._update_ndi_dropout_ui()

    def _experiment_is_busy(self):
        return bool(
            getattr(getattr(self, 'run_lifecycle', None), 'busy', False)
            or getattr(self, '_analysis_busy', False)
            or getattr(self, '_pose_sampler_active', False)
            or getattr(self, 'pending_final_result', None) is not None
            or getattr(self, '_audit_start_event_id', None) is not None
            or getattr(getattr(self, 'serial_controller', None), 'active_motion_id', None) is not None
            or getattr(self, 'waiting_for_calibration_move', False)
            or getattr(self, 'waiting_for_calibration_return_home', False)
            or getattr(self, 'waiting_for_dz_move', False)
            or getattr(self, 'calibration_in_progress', False)
            or getattr(self, 'sweep_active', False)
            or getattr(self, 'control_active', False)
            or getattr(self, 'is_motor_moving', False)
            or getattr(self, 'waiting_for_open_loop_done', False)
            or self._ndi_dropout_data_unavailable()
            or self._sequence_busy()
        )

    def _guard_runtime_mutation(self, action):
        if self._experiment_is_busy():
            if self._settle_stale_lifecycle('guard_retry'):
                return True
            slicer.util.warningDisplay(str(action) + '：请等待当前运行、采样和保存结束。')
            return False
        return True

    def _stale_lifecycle_reason(self):
        """Return the non-IDLE phase when every real busy flag is already clear.

        A completed trial leaves the lifecycle in EXPORTING and only the journal
        poll returns it to IDLE. If that poll never matches (timed-out write or a
        cleared context), every guarded action stays blocked while STOP cannot
        help because the attempt has already ended.
        """
        blockers = (
            bool(getattr(self, 'control_active', False)),
            bool(getattr(self, 'sweep_active', False)),
            bool(getattr(self, 'is_motor_moving', False)),
            bool(getattr(self, 'waiting_for_open_loop_done', False)),
            bool(getattr(self, 'calibration_in_progress', False)),
            bool(getattr(self, '_analysis_busy', False)),
            bool(getattr(self, '_pose_sampler_active', False)),
            getattr(self, 'pending_final_result', None) is not None,
            getattr(self, '_audit_start_event_id', None) is not None,
            getattr(getattr(self, 'serial_controller', None), 'active_motion_id', None) is not None,
            self._sequence_busy(),
            self._ndi_dropout_data_unavailable(),
        )
        if any(blockers):
            return None
        phase = str(getattr(getattr(self, 'run_lifecycle', None), 'phase', 'IDLE'))
        return None if phase in ('IDLE', 'FAULT', 'RESYNC_REQUIRED') else phase

    def _settle_stale_lifecycle(self, reason='stale_phase'):
        """Force IDLE only when nothing is actually running any more."""
        phase = self._stale_lifecycle_reason()
        if phase is None:
            return False
        self._set_run_phase('IDLE', reason=reason)
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(f'已清除残留状态 {phase} → IDLE（{reason}）')
        return True

    def _set_run_phase(self, phase, reason=''):
        if not hasattr(self, 'run_lifecycle'):
            self.run_lifecycle = RunLifecycle()
        self.run_lifecycle.transition(phase, reason)
        # Existing flags remain compatibility projections for the feedback run.
        if phase in ('FINAL_SAMPLING', 'EXPORTING', 'STOPPING', 'FAULT', 'RESYNC_REQUIRED', 'IDLE'):
            self.control_active = False

    def _ensure_attempt_journal(self):
        if getattr(self, 'attempt_journal', None) is None:
            self.attempt_journal = AttemptJournal(os.path.join(
                self.experiment_data_dir, 'attempt_events_v2.jsonl'))
        if getattr(self, 'audit_timer', None) is None:
            self.audit_timer = qt.QTimer()
            self.audit_timer.setInterval(20)
            self.audit_timer.timeout.connect(self._poll_attempt_journal)
            self.audit_timer.start()

    def _audit_event(self, event_type, **fields):
        context = getattr(self, '_audit_run_context', None)
        if not context:
            return None
        try:
            self._ensure_attempt_journal()
            if event_type == 'attempt_start':
                atomic_json(os.path.join(self.experiment_data_dir, 'current_run.json'),
                            dict(context, ClockDomain='host_monotonic', HostMonoTime=time.monotonic()))
            return self.attempt_journal.append(event_type, context['run_id'], **fields)
        except Exception as exc:
            self._run_data_valid = False
            if not getattr(self, '_audit_abort_scheduled', False):
                self._audit_abort_scheduled = True
                qt.QTimer.singleShot(0, lambda error=str(exc): self._fail_audited_run(error))
            return None

    def _fail_audited_run(self, reason):
        context = getattr(self, '_audit_run_context', None) or {}
        run_id = context.get('run_id')
        if run_id and getattr(self, '_audit_fault_handled_run_id', None) == run_id:
            self._set_run_phase('FAULT', str(reason))
            return
        self._audit_fault_handled_run_id = run_id
        self._audit_start_action = None
        self._audit_start_event_id = None
        self._run_data_valid = False
        self.run_lifecycle.invalidate()
        controller = getattr(self, 'serial_controller', None)
        if controller is not None and controller.connected:
            # Bypass journal recursion: STOP must still be queued when disk fails.
            controller.send('STOP')
        self.pending_final_result = None
        self.control_active = False
        self.control_waiting_for_done = False
        self.pending_command_state = None
        self.sweep_active = False
        self.sweep_waiting_for_done = False
        self.sequence_motion_active = False
        self.waiting_for_sequence_move = False
        self.sequence_waiting_for_fresh_ndi = False
        self.waiting_for_calibration_move = False
        self.waiting_for_calibration_return_home = False
        self.waiting_for_dz_move = False
        self.calibration_in_progress = False
        self._open_loop_final_pending = False
        self.is_motor_moving = False
        for name in ('control_timer', 'goto_debounce_timer', 'sequence_sample_timer'):
            timer = getattr(self, name, None)
            if timer is not None:
                timer.stop()
        self._settling_transaction = None
        self._clear_pending_open_loop(clear_event_history=True)
        ukf = getattr(self, 'ukf', None)
        if ukf is not None:
            ukf.reset_state()
        self._end_control_attempt('export_failed', str(reason))
        self._set_run_phase('FAULT', str(reason))
        self._set_experiment_status('日志写入失败，该次数据无效：' + str(reason))

    def _begin_control_attempt(self):
        self.run_lifecycle.invalidate()
        self._audit_run_context = dict(self.active_control_experiment_context)
        self._audit_run_context.update(FormalTargetAttempt=True, AttemptPurpose='target_execution')
        self._attempt_ended_run_id = None
        self._control_summary_written = False
        self._run_data_valid = True
        self._audit_abort_scheduled = False
        self._audit_fault_handled_run_id = None
        self._trajectory_samples = []
        self._final_measurement_metadata = {}
        self._audit_attempt_kind = 'feedback'
        self._paper_arm_watchdog()
        self._audit_start_action = None
        self._set_run_phase('PREPARING')
        with open(os.path.join(self.module_dir, 'module1.py'), 'rb') as source:
            source_hash = hashlib.sha256(source.read()).hexdigest()
        self._audit_run_context['control_profile_digest'] = getattr(self, 'control_profile_digest', '')
        self._audit_start_event_id = self._audit_event(
            'attempt_start', Context=self._audit_run_context,
            Target={k: np.asarray(v).tolist() for k, v in self.target_pose_world.items()},
            Group=self.control_result_mode,
            AttemptKind='feedback',
            ControlProfile=getattr(self, 'control_profile_snapshot', {}),
            ConfigDigest=getattr(self, 'control_profile_digest', ''),
            SourceSHA256=source_hash, SourceFiles=release_sources(self.module_dir),
            ControlTask='continuous_head_follow' if getattr(self, 'head_follow_active', False) else 'single_alignment',
            HeadFollowConfig=getattr(self, '_head_follow_config', None) if getattr(self, 'head_follow_active', False) else None,
            HeadFollowConfigDigest=getattr(self, '_head_follow_config_digest', '') if getattr(self, 'head_follow_active', False) else '',
            HeadFollowInitialState='TRACKING' if getattr(self, 'head_follow_active', False) else None,
        )
        if self._audit_start_event_id is None:
            self.stop_feedback_control(hardware_stop=False)
            return False
        return True

    def _gate_motion_attempt(self, resume, command='GOTO'):
        """Return None to send now, or True/False for a deferred/rejected send.

        The serial adapter supplies an immutable command/plan closure. The
        caller may prepare its waiting flags while persistence is in progress.
        """
        context = getattr(self, '_audit_run_context', None)
        if context and self._attempt_ended_run_id != context.get('run_id'):
            if self._audit_start_event_id is not None:
                return False  # only one deferred motion may await the start
            return None
        self._ensure_attempt_journal()
        self.run_lifecycle.invalidate()
        command_kind = str(command).strip().split()[0].upper()
        self._audit_attempt_kind = (
            'setup' if command_kind == 'HOME' else
            'sweep' if getattr(self, 'sweep_active', False) else
            'path' if self._sequence_busy() else
            'calibration' if (getattr(self, 'waiting_for_calibration_move', False)
                              or getattr(self, 'waiting_for_dz_move', False)
                              or getattr(self, 'calibration_in_progress', False)) else
            'motion' if getattr(self, '_target_motion_dispatch_pending', False) else 'setup')
        self._audit_run_context = dict(self._experiment_context())
        self._audit_run_context.update(
            FormalTargetAttempt=self._audit_attempt_kind == 'motion',
            AttemptPurpose=('target_execution' if self._audit_attempt_kind == 'motion'
                            else 'preparation' if self._audit_attempt_kind == 'setup'
                            else self._audit_attempt_kind),
            SetupCommand=command_kind if self._audit_attempt_kind == 'setup' else None)
        if self._audit_attempt_kind == 'path':
            path_key='gpr' if self.sequence_use_gpr_compensation else 'open_loop'
            self._audit_run_context.update(self.sequence_pass_context.get(path_key) or {})
        if not self._audit_run_context.get('run_id'):
            self._audit_run_context['run_id'] = (
                self._audit_run_context['experiment_session'] + '_' + self._audit_attempt_kind + '_'
                + str(time.time_ns()))
        if self._audit_attempt_kind == 'sweep':
            self._audit_run_context['data_session_id'] = str(self.sweep_session_id)
        self._attempt_ended_run_id = None
        self._run_data_valid = True
        self._audit_abort_scheduled = False
        self._audit_fault_handled_run_id = None
        self._control_summary_written = False
        self._audit_start_action = resume
        self._set_run_phase('PREPARING')
        self._paper_arm_watchdog()
        self._audit_start_event_id = self._audit_event(
            'attempt_start', AttemptKind=self._audit_attempt_kind,
            Context=self._audit_run_context, Group=str(command).split()[0],
            Target=({k:np.asarray(v).tolist() for k,v in self.target_pose_world.items()}
                    if getattr(self,'target_pose_world',None) is not None and self._audit_attempt_kind=='motion' else None),
            SourceFiles=release_sources(self.module_dir),
            ConfigDigest=getattr(self, 'control_profile_digest', ''),
        )
        return self._audit_start_event_id is not None

    def _audit_transport_boundary(self):
        if (getattr(self, '_audit_attempt_kind', '') in ('motion', 'setup')
                and not getattr(self, 'waiting_for_open_loop_done', False)
                and not getattr(self, '_open_loop_final_pending', False)):
            self._end_control_attempt('complete', 'qualified motion boundary')

    def _finish_open_loop_accuracy(self,token):
        if token!=self.run_lifecycle.token or not getattr(self,'_open_loop_final_pending',False):return
        now=time.monotonic();context=getattr(self,'_audit_run_context',None) or self._experiment_context()
        pending=getattr(self,'_open_loop_endpoint',None)
        if pending is None or pending['run_id']!=context.get('run_id'):
            count=max(1,int(self.final_error_sample_count))
            sampler=FinalSampler(token,now,now+max(1.,count*float(self.final_error_sample_interval_ms)/1000.*3),count)
            pending={'run_id':context.get('run_id'),'sampler':sampler};self._open_loop_endpoint=pending
        sampler=pending['sampler']
        if not self.is_motor_moving and self._latest_ndi_frame_is_fresh():
            frame=int(self.latest_ndi_frame_id);receive=float(self.latest_ndi_receive_monotonic)
            sampler.offer(frame,receive,now,self._measure_surface_error_once(),
                          quality=float(self.latest_ndi_quality),device_time=float(self.latest_ndi_timestamp))
        if not sampler.finished(now):
            qt.QTimer.singleShot(max(1,int(self.final_error_sample_interval_ms)),lambda:self._finish_open_loop_accuracy(token));return
        measurement=sampler.result();self._final_measurement_metadata=measurement
        self._audit_event('FinalMeasurement',**measurement)
        valid=bool(measurement['FinalMeasurementValid']);status='complete' if valid else 'tracking_lost';reason='' if valid else 'insufficient fresh final samples'
        try:
            self._ensure_experiment_data_dirs()
            output=os.path.join(self.experiment_data_dir,'open_loop_results_v2.csv')
            row={'schema_version':2,'RunId':context.get('run_id',''),'ExperimentSession':context.get('experiment_session',''),
                 'TrialIndex':context.get('trial_index',''),'Mode':str(self.control_mode),
                 'CalibrationVersion':context.get('calibration_version',''),'GprModelVersion':context.get('gpr_model_version',''),
                 'MeasurementPolicy':'raw_endpoint_mean_v1','FinalMeasurementValid':int(valid),
                 'ValidFinalSamples':measurement['ValidFinalSamples'],'RequestedFinalSamples':measurement['RequestedFinalSamples'],
                 'SurfaceIntersectionErrorNDI_mm':measurement['MeasuredFinalError'],'AxisAngleNDI_deg':measurement['MeasuredFinalAngle'],
                 'FinalWithinTolerance':int(valid and measurement['MeasuredFinalError']<=self.control_tolerance_pos
                                          and measurement['MeasuredFinalAngle']<=self.control_tolerance_ang),
                 'DataValidity':int(bool(self._run_data_valid)),'CompletionStatus':status,'FrameIds':json.dumps(measurement['FrameIds'])}
            exists=os.path.exists(output)
            with open(output,'a',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(row))
                if not exists:writer.writeheader()
                writer.writerow(row);stream.flush();os.fsync(stream.fileno())
            self._analysis_status('开环正式终点评价已保存：'+output)
        except Exception as exc:self._run_data_valid=False;status,reason='export_failed',str(exc)
        self._open_loop_final_pending=False;self._open_loop_endpoint=None
        self._end_control_attempt(status,reason,measurement)

    def _poll_attempt_journal(self):
        journal = getattr(self, 'attempt_journal', None)
        if journal is None:
            return
        for result in journal.poll():
            if not result.get('ok'):
                self._fail_audited_run(result.get('error', 'journal failure'))
                continue
            if result.get('EventId') == getattr(self, '_audit_start_event_id', None):
                self._audit_start_event_id = None
                action = getattr(self, '_audit_start_action', None)
                self._audit_start_action = None
                if action is not None and self._attempt_ended_run_id is None:
                    self._set_run_phase('RUNNING')
                    if not action():
                        self._end_control_attempt('serial_failed', 'deferred command rejected')
                    continue
                if (self.control_active and self._attempt_ended_run_id is None
                        and result.get('RunId') == self._audit_run_context.get('run_id')):
                    self.control_start_monotonic = time.monotonic()
                    if getattr(self, 'head_follow_active', False):
                        self._head_follow_started = self.control_start_monotonic
                    self._set_run_phase('RUNNING')
                    self.control_timer.start()
            if (result.get('Event') == 'attempt_end'
                    and self._audit_run_context
                    and result.get('RunId') == self._audit_run_context.get('run_id')):
                phase = self.run_lifecycle.phase
                if phase not in ('FAULT', 'RESYNC_REQUIRED'):
                    self._set_run_phase('IDLE')
                    action = getattr(self, '_after_attempt_end_action', None)
                    self._after_attempt_end_action = None
                    if action is not None:
                        qt.QTimer.singleShot(0, action)

    def _record_trajectory_sample(self, point):
        self._trajectory_samples.append({
            'HostMonoTime': time.monotonic(),
            'NdiFrameId': int(getattr(self, 'latest_ndi_frame_id', -1)),
            'DeviceTime': (float(self.latest_ndi_timestamp)
                           if np.isfinite(getattr(self, 'latest_ndi_timestamp', np.nan)) else None),
            'Valid': True, 'Coordinate': 'RAS', 'FilteredForDisplay': True,
            'Position': np.asarray(point, dtype=float).tolist(),
        })

    def _end_control_attempt(self, status, reason='', final_measurement=None):
        context = getattr(self, '_audit_run_context', None)
        if not context or self._attempt_ended_run_id == context.get('run_id'):
            return
        self._attempt_ended_run_id = context['run_id']
        self._paper_cancel_watchdog(context['run_id'])
        try:
            self._finish_continuous_head_follow(status, reason)
        except Exception as error:
            self._run_data_valid = False
            status, reason = 'export_failed', str(error)
        self._audit_start_event_id = None
        self.run_lifecycle.invalidate()
        measurement = dict(final_measurement or {
            'FinalMeasurementValid': False, 'ValidFinalSamples': 0,
            'MeasuredFinalError': None, 'MeasuredFinalAngle': None,
            'FallbackReason': str(reason or status),
        })
        self._final_measurement_metadata = measurement
        if getattr(self, '_audit_attempt_kind', 'feedback') == 'feedback' and not self._control_summary_written:
            try:
                self.record_control_result(
                    self.control_result_mode, measurement.get('MeasuredFinalError'),
                    measurement.get('MeasuredFinalAngle'), self._feedback_elapsed_time(),
                    context=context, completion_status=status,
                )
            except Exception as exc:
                self._run_data_valid = False
                status, reason = 'export_failed', str(exc)
        self._audit_event('attempt_end', CompletionStatus=str(status),
                          FailureReason=str(reason), DataValidity=bool(self._run_data_valid),
                          FinalWithinTolerance=bool(
                              measurement.get('FinalMeasurementValid') and
                              measurement.get('MeasuredFinalError', np.inf) <= self.control_tolerance_pos and
                              measurement.get('MeasuredFinalAngle', np.inf) <= self.control_tolerance_ang),
                          **measurement)
        if getattr(self, '_audit_attempt_kind', 'feedback') == 'feedback':
            try:
                self._append_manual_trial_row(status, reason, measurement, context)
            except Exception as exc:
                if hasattr(self.ui, 'logTextEdit'):
                    self.ui.logTextEdit.append(f'manual_trials.csv 写入失败：{exc}')
        if self.run_lifecycle.phase not in ('FAULT', 'RESYNC_REQUIRED'):
            self._set_run_phase('EXPORTING')
        # The journal poll normally returns the phase to IDLE; if that write is
        # lost, settle it here so HOME/STOP never dead-lock.
        qt.QTimer.singleShot(3000, lambda: self._settle_stale_lifecycle('export_idle_fallback'))

    def _cancel_final_sampling(self, reason='cancelled'):
        pending = getattr(self, 'pending_final_result', None)
        if pending is not None:
            self.pending_final_result = None
            self.run_lifecycle.invalidate()
            self._end_control_attempt(getattr(self, 'control_failure_status', 'aborted'), reason)

    def _experiment_context(self):
        session_id = self.experiment_session_id
        if hasattr(self.ui, 'experimentSessionEdit'):
            entered = str(self.ui.experimentSessionEdit.text).strip()
            if entered:
                session_id = self._safe_file_token(entered, session_id)
                self.experiment_session_id = session_id
                if entered != session_id:
                    self.ui.experimentSessionEdit.setText(session_id)
        trial_index = int(self.experiment_trial_index)
        if hasattr(self.ui, 'experimentTrialSpinBox'):
            trial_index = int(self.ui.experimentTrialSpinBox.value)
            self.experiment_trial_index = trial_index
        return {
            'experiment_session': session_id,
            'trial_index': trial_index,
            'head_model': 'Head',
            'study_variant':str(self.ui.studyVariantEdit.text).strip() if hasattr(self.ui,'studyVariantEdit') else '',
            **self._paper_context_fields(),
            'feedback_state_source':self._runtime_control_profile().feedback_state_source,
            'p2_ablation':getattr(self,'p2_ablation','none'),
            'measurement_policy':str(getattr(self,'gpr_measurement_policy','raw_single_v1')),
            'acquisition_continuation_policy': (
                'fixed_legacy_collect_then_filter_v1'
                if getattr(self, 'sweep_active', False) and self._ordinary_legacy_sweep_collection()
                else 'tracking_required'),
            'fixed_tool_reference': (self._fixed_tool_state_snapshot()
                if hasattr(self, '_fixed_tool_state_snapshot') else {'active': False}),
            'target_id': str((getattr(self,'_active_plan_entry',None) or {}).get('TargetId','manual')),
            'planned_method': str((getattr(self,'_active_plan_entry',None) or {}).get('Method','manual')),
            'calibration_version': (
                self._gpr_calibration_signature()
                if self.base_to_tip_is_calibrated and self.world_to_base_matrix
                else 'not_calibrated'
            ),
            'gpr_model_version': self._gpr_model_signature(),
            'gpr_model_sha256':getattr(self,'_loaded_model_sha256','') if self.is_gpr_trained else '',
            'gpr_model_fit_wall_seconds':getattr(self,'gpr_model_fit_wall_seconds',None),
        }

    def _gpr_model_signature(self, force_refresh=False):
        # Runtime provenance always describes the deserialized bytes, even if the
        # file is later edited or removed. Motion checks file identity separately.
        loaded = getattr(self, '_loaded_model_sha256', '')
        if self.is_gpr_trained and loaded:
            return loaded[:16]
        if not os.path.exists(self.gpr_model_file):
            self.gpr_model_signature_cache = None
            self.gpr_model_signature_cache_key = None
            return 'none'
        try:
            stat = os.stat(self.gpr_model_file)
            cache_key = (
                os.path.normcase(os.path.abspath(self.gpr_model_file)),
                int(stat.st_size),
                int(getattr(stat, 'st_mtime_ns', int(stat.st_mtime * 1e9))),
            )
        except OSError:
            return 'unreadable'
        cached = getattr(self, 'gpr_model_signature_cache', None)
        cached_key = getattr(self, 'gpr_model_signature_cache_key', None)
        if not force_refresh and cached and cached_key == cache_key:
            return str(cached)
        digest = hashlib.sha256()
        try:
            with open(self.gpr_model_file, 'rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            signature = digest.hexdigest()[:16]
            self.gpr_model_signature_cache = signature
            self.gpr_model_signature_cache_key = cache_key
            return signature
        except OSError:
            return 'unreadable'

    def _set_experiment_status(self, text):
        if hasattr(self.ui, 'experimentStatusLabel'):
            self.ui.experimentStatusLabel.text = str(text)

    def _update_experiment_button_text(self):
        if hasattr(self.ui, 'startSweepButton'):
            self.ui.startSweepButton.text = (
                '停止辨识采集'
                if getattr(self, 'sweep_active', False)
                else '开始辨识采集'
            )
        if hasattr(self.ui, 'autoTuneButton'):
            dls_active = (
                self.control_active and self.control_mode == 'dls'
                and not self.control_use_gpr
            )
            self.ui.autoTuneButton.text = (
                '停止 DLS 试验'
                if dls_active
                else '开始 DLS 试验'
            )
            self.ui.autoTuneButton.setEnabled(
                not self.control_active or dls_active
            )
        if hasattr(self.ui, 'ukfButton'):
            ukf_active = (
                self.control_active and self.control_mode == 'ukf'
                and not self.control_use_gpr
            )
            self.ui.ukfButton.text = (
                '停止 UKF 反馈'
                if ukf_active
                else '开始 UKF 反馈试验'
            )
            self.ui.ukfButton.setEnabled(
                not self.control_active or ukf_active
            )
        if hasattr(self.ui, 'lqrButton'):
            lqr_active = (
                self.control_active and self.control_mode == 'lqr'
                and not self.control_use_gpr
            )
            self.ui.lqrButton.text = (
                '停止 LQR 反馈'
                if lqr_active
                else '开始 LQR 反馈试验'
            )
            self.ui.lqrButton.setEnabled(
                not self.control_active or lqr_active
            )
        if hasattr(self.ui, 'ukfGprButton'):
            ukf_gpr_active = (
                self.control_active and self.control_mode == 'ukf'
                and self.control_use_gpr
            )
            self.ui.ukfGprButton.text = (
                '停止 UKF + GPR 试验'
                if ukf_gpr_active
                else '开始 UKF + GPR 试验'
            )
            self.ui.ukfGprButton.setEnabled(
                not self.control_active or ukf_gpr_active
            )
        if hasattr(self.ui, 'lqrGprButton'):
            lqr_gpr_active = (
                self.control_active and self.control_mode == 'lqr'
                and self.control_use_gpr
            )
            self.ui.lqrGprButton.text = (
                '停止 LQR + GPR 试验'
                if lqr_gpr_active
                else '开始 LQR + GPR 试验'
            )
            self.ui.lqrGprButton.setEnabled(
                not self.control_active or lqr_gpr_active
            )

        self._update_head_follow_ui()

    def _reset_sequence_experiment_results(self):
        self._invalidate_sequence_measurements()
        self.sequence_path_records = {'open_loop': [], 'gpr': []}
        self.sequence_endpoint_records = {'open_loop': [], 'gpr': []}
        self.sequence_pass_context = {'open_loop': None, 'gpr': None}
        self.sequence_exported_files = {'open_loop': None, 'gpr': None}
        self.sequence_comparison_exported_path = None

    def onNewExperimentSessionButton(self):
        if self._experiment_is_busy():
            slicer.util.warningDisplay('请先停止当前运动或实验。')
            return
        # _experiment_context() may already have read an edited name during a
        # readiness check. Compare with the last explicitly created session,
        # rather than that mutable context, so the operator's edit survives.
        entered = (str(self.ui.experimentSessionEdit.text).strip()
                   if hasattr(self.ui, 'experimentSessionEdit') else '')
        requested = self._safe_file_token(entered, '') if entered else ''
        previous = getattr(self, '_last_new_experiment_session_id',
                           self.experiment_session_id)
        if requested and requested != previous:
            self.experiment_session_id = requested
        else:
            self.experiment_session_id = (
                time.strftime('HP_%Y%m%d_%H%M%S') + f'_{time.time_ns()}'
            )
        self._last_new_experiment_session_id = self.experiment_session_id
        self.experiment_trial_index = 1
        if hasattr(self.ui, 'experimentSessionEdit'):
            self.ui.experimentSessionEdit.setText(self.experiment_session_id)
        if hasattr(self.ui, 'experimentTrialSpinBox'):
            self.ui.experimentTrialSpinBox.setValue(1)
        self._reset_sequence_experiment_results()
        self._set_experiment_status(
            f'已新建实验会话：{self.experiment_session_id}，试验 1'
        )

    def onNextExperimentTrialButton(self):
        if self._experiment_is_busy():
            slicer.util.warningDisplay('请先停止当前运动或实验。')
            return
        context = self._experiment_context()
        self.experiment_trial_index = int(context['trial_index']) + 1
        if hasattr(self.ui, 'experimentTrialSpinBox'):
            self.ui.experimentTrialSpinBox.setValue(self.experiment_trial_index)
        self._reset_sequence_experiment_results()
        self._set_experiment_status(
            f"会话 {context['experiment_session']}：试验 "
            f'{self.experiment_trial_index}'
        )

    def onStopExperimentButton(self):
        self.onCancelAnalysisJobButton()
        self._pose_sampler_active = False
        # Emergency hardware action comes first; bookkeeping and exports must
        # not delay the STOP request.
        if self.serial_controller and self.serial_controller.connected:
            self.send_serial_command('STOP')
        self._cancel_final_sampling('operator STOP')
        stopped = False
        if self._ndi_dropout_data_unavailable():
            if self.ndi_dropout_active:
                self._finish_ndi_dropout_suppression(
                    time.time(), time.monotonic(), 'operator_stop'
                )
            self._write_ndi_dropout_event('operator_stop_without_recovery')
            self.ndi_dropout_active = False
            self.ndi_dropout_waiting_recovery = False
            if self.ndi_dropout_watchdog_timer:
                self.ndi_dropout_watchdog_timer.stop()
            self._update_ndi_dropout_ui()
            stopped = True
        if getattr(self, 'sweep_active', False):
            self._record_gpr_session_manifest('aborted', 'operator_stop')
            self.sweep_active = False
            self.sweep_waiting_for_done = False
            stopped = True
        if self._sequence_busy():
            self._abort_target_sequence('用户停止实验', send_stop=False)
            stopped = True
        if getattr(self, 'control_active', False):
            self.stop_feedback_control(hardware_stop=False)
            stopped = True
        if getattr(self, 'waiting_for_open_loop_done', False):
            self._clear_pending_open_loop(clear_event_history=True)
            stopped = True
        self.is_motor_moving = False
        self._update_experiment_button_text()
        self._set_experiment_status(
            '已由操作者停止实验' if stopped else '当前没有正在运行的实验'
        )

    def initialize_ndi_to_world_transform(self):
        # Use the exact 45-degree coefficient.  The former rounded value 0.707
        # made this matrix slightly non-orthogonal and created a constant
        # ~0.996 degree false rotation RMS in every averaged boundary.
        half_sqrt = 1.0 / math.sqrt(2.0)
        self.T_Ref_to_W.SetElement(0, 0, 0.0)
        self.T_Ref_to_W.SetElement(0, 1, -1.0)
        self.T_Ref_to_W.SetElement(0, 2, 0.0)
        self.T_Ref_to_W.SetElement(0, 3, 0.0)
        self.T_Ref_to_W.SetElement(1, 0, -half_sqrt)
        self.T_Ref_to_W.SetElement(1, 1, 0.0)
        self.T_Ref_to_W.SetElement(1, 2, -half_sqrt)
        self.T_Ref_to_W.SetElement(1, 3, 0.0)
        self.T_Ref_to_W.SetElement(2, 0, half_sqrt)
        self.T_Ref_to_W.SetElement(2, 1, 0.0)
        self.T_Ref_to_W.SetElement(2, 2, -half_sqrt)
        self.T_Ref_to_W.SetElement(2, 3, 0.0)
        self.T_Ref_to_W.SetElement(3, 0, 0.0)
        self.T_Ref_to_W.SetElement(3, 1, 0.0)
        self.T_Ref_to_W.SetElement(3, 2, 0.0)
        self.T_Ref_to_W.SetElement(3, 3, 1.0)

    def forward_kinematics(self, axis_state):
        if not self.is_calibrated or not self.base_to_tip_is_calibrated:
            return np.zeros(6)

        x1, y1, x2, y2 = axis_state
        T_CD = calculateT_CD(x1, y1, x2, y2)

        translation1 = np.eye(4)
        translation1[:3, 3] = [x2, y2, 0]

        tool_matrix_vtk = self.base_to_tip_calibration
        translation2_base_to_tip = np.array([
            [tool_matrix_vtk.GetElement(r, c) for c in range(4)] for r in range(4)
        ])

        translation2_platform_to_tip = translation2_base_to_tip.copy()
        composite_matrix_base = translation1 @ T_CD @ translation2_platform_to_tip
        pos_base = composite_matrix_base[:3, 3]

        dir_base_raw = np.array([x1 - x2, y1 - y2, -dz])
        norm = np.linalg.norm(dir_base_raw)
        dir_base = dir_base_raw / norm if norm > 1e-6 else np.array([0.0, 0.0, -1.0])

        pos_world = self.convert_point_base_to_world(pos_base)
        dir_world = self.convert_vector_base_to_world(dir_base)

        return np.concatenate([pos_world, dir_world])

    def vtk_to_numpy(self, vtk_mat):
        """辅助函数：将 VTK 4x4 矩阵转换为 Numpy 4x4 数组"""
        np_mat = np.eye(4)
        for r in range(4):
            for c in range(4):
                np_mat[r, c] = vtk_mat.GetElement(r, c)
        return np_mat

    def forward_kinematics_matrix(self, axis_state):
        """
        正向运动学 (FK) - 返回完整的 4x4 世界坐标系变换矩阵
        Output: T_World_to_Tip (4x4 Numpy Array)
        """
        if not self.is_calibrated or not self.base_to_tip_is_calibrated:
            return np.eye(4)

        x1, y1, x2, y2 = axis_state

        T_CD = calculateT_CD(x1, y1, x2, y2)

        translation1 = np.eye(4)
        translation1[:3, 3] = [x2, y2, 0]

        T_Platform_to_Tip = self.vtk_to_numpy(self.base_to_tip_calibration)

        T_Tip_in_Base = translation1 @ T_CD @ T_Platform_to_Tip

        if self.world_to_base_matrix:
            T_World_to_Base = self.vtk_to_numpy(self.world_to_base_matrix)
            T_Tip_in_World = T_World_to_Base @ T_Tip_in_Base
        else:
            T_Tip_in_World = T_Tip_in_Base

        return T_Tip_in_World

    def get_measured_upper_state(self,samples=3):
        """
        从 NDI 末端矩阵反推导向管(Upper Platform)的实际位姿
        """
        # 1. 获取 NDI 读数
        world_to_tip_vtk = self.get_averaged_world_to_tip_transform(samples=samples, delay_ms=5)
        if world_to_tip_vtk is None:
            return None, None

        T_World_to_Tip = self.vtk_to_numpy(world_to_tip_vtk)
        T_Platform_to_Tip = self.vtk_to_numpy(self.base_to_tip_calibration)

        try:
            T_Tip_to_Platform = np.linalg.inv(T_Platform_to_Tip)
        except np.linalg.LinAlgError:
            return None, None

        # T_World_Platform = T_World_Tip * T_Tip_Platform
        T_World_to_Platform = T_World_to_Tip @ T_Tip_to_Platform

        # 5. 提取位置和方向
        P_act = T_World_to_Platform[:3, 3]

        D_act = -1.0 * T_World_to_Platform[:3, 2]

        # 归一化
        norm = np.linalg.norm(D_act)
        if norm > 1e-6:
            D_act /= norm

        return P_act, D_act

    def forward_kinematics_upper(self, axis_state):
        """
        导向管(Upper Platform)的理论正运动学
        用于计算雅可比矩阵
        """
        if not self.world_to_base_matrix:
            return np.eye(4)

        x1, y1, x2, y2 = axis_state

        # 1. 机构运动学 (Base -> Platform)
        T_CD = calculateT_CD(x1, y1, x2, y2)
        translation1 = np.eye(4)
        translation1[:3, 3] = [x2, y2, 0]

        T_Platform_in_Base = translation1 @ T_CD

        # 2. 转换到世界坐标系
        T_World_to_Base = self.vtk_to_numpy(self.world_to_base_matrix)
        T_Platform_in_World = T_World_to_Base @ T_Platform_in_Base

        return T_Platform_in_World

    def calculate_pose_error(self, T_actual, T_theoretical):
        """
        计算两个位姿矩阵之间的误差
        Input: 4x4 Numpy Arrays
        Output: pos_error (mm), rot_error (degrees)
        """
        # 1. 位置误差 (欧氏距离)
        pos_act = T_actual[:3, 3]
        pos_theo = T_theoretical[:3, 3]
        pos_error = np.linalg.norm(pos_act - pos_theo)

        # 2. 旋转误差 (Geodesic Distance on SO(3))
        R_act = T_actual[:3, :3]
        R_theo = T_theoretical[:3, :3]

        # 计算相对旋转矩阵 R_diff = R_act * R_theo^T
        R_diff = R_act @ R_theo.T

        # 计算 Trace(R_diff)
        tr = np.trace(R_diff)

        # 这里的 clip 是为了防止数值误差导致 acos 输入超出 [-1, 1]
        theta_rad = np.arccos(np.clip((tr - 1) / 2.0, -1.0, 1.0))
        rot_error_deg = np.degrees(theta_rad)

        return pos_error, rot_error_deg

    def compute_jacobian(self, axis_state):
        J = np.zeros((6, 4))
        delta = 1e-5
        for i in range(4):
            x_plus = axis_state.copy()
            x_plus[i] += delta
            f_plus = self.forward_kinematics(x_plus)
            x_minus = axis_state.copy()
            x_minus[i] -= delta
            f_minus = self.forward_kinematics(x_minus)
            J[:, i] = (f_plus - f_minus) / (2 * delta)
        return J

    def _transform_direction_world_to_ras(self, direction_world, mat_world_to_ras=None):
        """将 World 坐标系中的方向向量转换到 RAS 坐标系，并保持单位化。"""
        if mat_world_to_ras is None:
            mat_world_to_ras = self.get_world_to_ras_matrix()

        rot = np.eye(3)
        for r in range(3):
            for c in range(3):
                rot[r, c] = mat_world_to_ras.GetElement(r, c)

        direction_ras = rot @ np.asarray(direction_world, dtype=float)
        norm = np.linalg.norm(direction_ras)
        if norm > 1e-8:
            direction_ras /= norm
        return direction_ras

    def get_surface_task_from_state(self, axis_state, mat_world_to_ras=None):
        """
        根据关节状态，计算与反馈控制完全一致的任务空间量：
        [头模表面交点(RAS, 3), 光轴方向(RAS, 3)]。
        """
        if mat_world_to_ras is None:
            mat_world_to_ras = self.get_world_to_ras_matrix()

        T_platform_world = self.forward_kinematics_upper(axis_state)
        ray_start_world = T_platform_world[:3, 3]
        ray_dir_world = -1.0 * T_platform_world[:3, 2]

        norm = np.linalg.norm(ray_dir_world)
        if norm <= 1e-8:
            return None
        ray_dir_world = ray_dir_world / norm

        hit_pos_ras_raw, _ = self._intersect_skull(ray_start_world, ray_dir_world)
        if hit_pos_ras_raw is None:
            return None

        ray_dir_ras = self._transform_direction_world_to_ras(ray_dir_world, mat_world_to_ras)
        return np.concatenate([hit_pos_ras_raw, ray_dir_ras])

    def compute_surface_task_jacobian(self, axis_state, mat_world_to_ras=None, delta=None):
        """
        在“表面交点 + 方向”这一真实控制任务空间内计算数值雅可比。
        这是修复“位置误差下降但角度误差上升”的关键：
        误差和雅可比必须描述同一个物理对象。
        """
        if delta is None:
            delta = self.surface_fd_delta

        axis_state = np.asarray(axis_state, dtype=float).copy()
        task_0 = self.get_surface_task_from_state(axis_state, mat_world_to_ras)
        if task_0 is None:
            return None

        J = np.zeros((6, 4))
        for i in range(4):
            x_plus = axis_state.copy()
            x_plus[i] += delta
            task_plus = self.get_surface_task_from_state(x_plus, mat_world_to_ras)

            x_minus = axis_state.copy()
            x_minus[i] -= delta
            task_minus = self.get_surface_task_from_state(x_minus, mat_world_to_ras)

            if task_plus is not None and task_minus is not None:
                J[:, i] = (task_plus - task_minus) / (2.0 * delta)
            elif task_plus is not None:
                J[:, i] = (task_plus - task_0) / delta
            elif task_minus is not None:
                J[:, i] = (task_0 - task_minus) / delta
            else:
                return None

        return J

    def _dls_pinv(self, J, damping):
        """带阻尼的广义逆，适用于欠定/超定和接近奇异的情形。"""
        if J is None:
            return None

        rows = J.shape[0]
        try:
            return J.T @ np.linalg.inv(J @ J.T + np.eye(rows) * (damping ** 2))
        except np.linalg.LinAlgError:
            return np.linalg.pinv(J)

    def solve_surface_control_step(self, J_surface, err_pos, err_dir_vec, pos_err_mag):
        """
        分层控制律：
        1. 主任务优先消除头模表面落点误差；
        2. 再在位置任务的零空间中尽可能减小方向误差，避免“位置好了、角度更差”。

        注意：这里方向误差必须使用“方向向量差”，而不能直接用叉乘结果，
        因为 J_surface[3:6, :] 描述的是“方向向量本身的变化率”，两者必须同表述。
        """
        J_pos = J_surface[0:3, :]
        J_dir = J_surface[3:6, :]

        J_pos_pinv = self._dls_pinv(J_pos, self.surface_pos_damping)
        if J_pos_pinv is None:
            return np.zeros(4)

        # 主任务：先收敛表面落点
        dq_pos = -J_pos_pinv @ err_pos

        # 零空间投影：副任务的方向修正尽量不破坏已完成的位置修正
        N = np.eye(4) - J_pos_pinv @ J_pos
        J_dir_eff = J_dir @ N

        if pos_err_mag >= self.surface_angle_priority_distance:
            ang_weight = self.surface_ang_weight_far
        else:
            ratio = 1.0 - (pos_err_mag / max(self.surface_angle_priority_distance, 1e-6))
            ratio = np.clip(ratio, 0.0, 1.0)
            ang_weight = self.surface_ang_weight_far + ratio * (self.surface_ang_weight_near - self.surface_ang_weight_far)

        # The position correction changes the direction task.  Compensate that
        # first-order change before solving the projected secondary task.
        direction_residual = err_dir_vec * ang_weight + J_dir @ dq_pos
        J_dir_eff_pinv = self._dls_pinv(J_dir_eff, self.surface_ang_damping)
        if J_dir_eff_pinv is None:
            dq_dir = np.zeros(4)
        else:
            dq_dir = -N @ (J_dir_eff_pinv @ direction_residual)

        return dq_pos + dq_dir

    @staticmethod
    def _feedback_mode_key(mode, use_gpr):
        return f'{mode}_gpr' if use_gpr else str(mode)

    @staticmethod
    def _head_follow_rigid_pose_valid(value):
        try:
            a = np.asarray(value, dtype=float)
            return bool(a.shape == (4, 4) and np.all(np.isfinite(a))
                        and np.allclose(a[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
                        and np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-3, rtol=0)
                        and abs(np.linalg.det(a[:3, :3]) - 1.) < 1e-3)
        except (ValueError, TypeError, np.linalg.LinAlgError):
            return False

    def _head_follow_observation(self):
        return dict(
            now=time.monotonic(),
            head_id=int(getattr(self, 'latest_head_frame_id', -1)),
            head_time=float(getattr(self, 'latest_head_receive_monotonic', np.nan)),
            probe_id=int(getattr(self, 'latest_ndi_frame_id', -1)),
            probe_time=float(getattr(self, 'latest_ndi_receive_monotonic', np.nan)),
            head_valid=bool(getattr(self, 'head_tracking_registered', False)
                            and getattr(self, 'head_tracking_visible', False)
                            and getattr(self, 'head_missing_detection_counter', 0) == 0
                            and self._head_follow_rigid_pose_valid(self.latest_filtered_head_matrix)),
            probe_valid=bool(self.tracker is not None and self._latest_ndi_frame_is_fresh()
                             and self._head_follow_rigid_pose_valid(getattr(self, 'latest_raw_ndi_matrix', None))),
            moving=bool(getattr(self, 'is_motor_moving', False)
                        or getattr(getattr(self, 'serial_controller', None), 'active_motion_id', None) is not None),
        )

    def _prepare_continuous_head_follow(self):
        if getattr(self.run_lifecycle, 'phase', '') in ('FAULT', 'RESYNC_REQUIRED'):
            raise ValueError('请先完成 HOME 重同步，再启动持续跟随。')
        if not getattr(self, 'home_pressed', False):
            raise ValueError('请先执行 HOME 并等待回零完成，再启动持续跟随。')
        if not getattr(self, 'head_tracking_registered', False):
            raise ValueError('请先在参考位姿绑定头骨反光球组。')
        line = self.vector_line_node or slicer.mrmlScene.GetFirstNodeByName('TargetVectorLine')
        if line is None or line.GetNumberOfControlPoints() != 2:
            raise ValueError('请先建立含两个点的目标直线，点和方向将随头模移动。')
        self._bind_markup_node_to_head_motion(line)
        head = slicer.mrmlScene.GetFirstNodeByName('Head')
        if head.GetTransformNodeID() != self.head_motion_transform_node.GetID():
            raise ValueError('Head 未连接到当前头模运动变换。')
        factor = float(self.ui.headFollowResumeFactorSpinBox.value)
        duration = float(self.ui.headFollowDurationSpinBox.value)
        policy = ContinuousHeadFollowPolicy(self.control_tolerance_pos, self.control_tolerance_ang,
                                           resume_factor=factor)
        if not math.isfinite(duration) or duration < 0:
            raise ValueError('持续跟随时限必须为非负有限数。')
        if policy.observe_tracking(**self._head_follow_observation()) != 'ready':
            raise ValueError('头部与工具均需可见，并有时间接近的新鲜位姿。')
        points = []
        for index in (0, 1):
            point = [0., 0., 0.]
            line.GetNthControlPointPosition(index, point)
            points.append(np.asarray(point, dtype=float))
        if not np.all(np.isfinite(points)) or np.linalg.norm(points[1] - points[0]) < 1e-6:
            raise ValueError('目标直线无效。')
        motion_vtk = vtk.vtkMatrix4x4()
        self.head_motion_transform_node.GetMatrixTransformToWorld(motion_vtk)
        motion = self.vtk_to_numpy(motion_vtk)
        world_points = [np.asarray(self.convert_point_ras_to_world((motion @ np.r_[p,1.])[:3]),float) for p in points]
        frozen = self._normalize_target_pose(world_points[0],world_points[1]-world_points[0])
        frame_mode = ('head_attached','frozen_world')[int(self.ui.headFollowFrameCombo.currentIndex)] if hasattr(self.ui,'headFollowFrameCombo') else 'head_attached'
        return dict(policy=policy, duration_s=duration, target_node=line,
                    target_frame_mode=frame_mode, frozen_world_pose=frozen,
                    analysis_protocol=dict(max_gap_s=float(self.ui.studyMaxGapSpin.value),lag_length_mm=float(self.ui.studyLagWeightSpin.value),
                        lag_max_s=float(self.ui.studyLagMaxSpin.value),recovery_dwell_s=float(self.ui.studyRecoveryDwellSpin.value)) if hasattr(self.ui,'studyMaxGapSpin') else dict(max_gap_s=.3,lag_length_mm=100.,lag_max_s=2.,recovery_dwell_s=.3),
                    follow_behavior=('continuous','one_shot_monitor')[int(self.ui.headFollowBehaviorCombo.currentIndex)] if hasattr(self.ui,'headFollowBehaviorCombo') else 'continuous',
                    local_points=np.asarray(points), head_node_id=head.GetID(),
                    motion_node_id=self.head_motion_transform_node.GetID(),
                    calibration_signature=self._gpr_calibration_signature(),
                    reference_to_ras=self._reference_to_ras_array().copy(),
                    marker_binding=np.asarray(self.head_model_to_marker_matrix, dtype=float).copy(),
                    connection_epoch=int(self.serial_controller.connection_epoch))

    def onContinuousHeadFollowButton(self, checked=False):
        if getattr(self, 'head_follow_active', False):
            self._stop_continuous_head_follow('user_stopped', '操作者停止持续跟随')
            return
        if self._experiment_is_busy():
            slicer.util.warningDisplay('请先等待当前运动、采样和保存结束。')
            return
        index = int(self.ui.headFollowModeComboBox.currentIndex)
        if index not in (0, 1, 2):
            slicer.util.warningDisplay('持续跟随模式无效。')
            return
        self.control_mode, self.control_use_gpr = (('dls', False), ('ukf', False), ('ukf', True))[index]
        self.start_feedback_control(continuous=True)

    def _start_continuous_head_follow(self, prepared):
        self._head_follow_plan = prepared
        self._head_follow_policy = prepared['policy']
        self._head_follow_started = time.monotonic()
        self._head_follow_last_sample_time = -np.inf
        self._head_follow_last_sample_pair = None
        self._head_follow_last_ui_state = None
        self._head_follow_position_sq = self._head_follow_angle_sq = 0.
        self._head_follow_position_max = self._head_follow_angle_max = 0.
        self._head_follow_valid_samples = self._head_follow_invalid_samples = 0
        self._head_follow_within_samples = 0
        self._head_follow_finalizing = False
        self._head_follow_one_shot_latched = False
        self._head_follow_last_stop_reason = None
        self._head_follow_target_was_locked = bool(prepared['target_node'].GetLocked())
        self._head_follow_ui_enabled = {name: bool(getattr(self.ui, name).enabled)
            for name in ('vector1Edit', 'vector2Edit', 'pickTargetPosButton', 'clearTargetPickerButton',
                         'pickTargetSequenceButton', 'newExperimentSessionButton', 'nextExperimentTrialButton')
            if hasattr(self.ui, name)}
        self._head_follow_sample_stream = None
        self._head_follow_log_document = None
        self._ensure_experiment_data_dirs()
        token = self._safe_file_token(self.active_control_experiment_context['run_id'])
        path = os.path.join(self.experiment_data_dir, 'head_follow_samples_v1_' + token + '.csv')
        stream = open(path, 'x', encoding='utf-8', newline='')
        self._head_follow_sample_path = path
        self._head_follow_sample_stream = stream
        try:
            fields = ['schema_version', 'RunId', 'HostMonoTime', 'Elapsed_s', 'State',
                      'HeadFrameId', 'ProbeFrameId', 'HeadReceiveMono', 'ProbeReceiveMono',
                      'MeasurementValid', 'MeasurementReason', 'TargetValid', 'SurfaceErrorNDI_mm', 'AxisAngleNDI_deg', 'WithinTolerance',
                      'TargetWorldX', 'TargetWorldY', 'TargetWorldZ',
                      'DirectionWorldX', 'DirectionWorldY', 'DirectionWorldZ']
            fields += ['OutstandingMotion','PlannedDuration_s','PositionTolerance_mm','AngleTolerance_deg','TargetFrameMode','StudyVariant','ControlProfileDigest','FollowBehavior','IntegrationMaxGapS','LagLengthMm','LagMaxS','RecoveryDwellS']
            fields += [prefix+a for prefix in ('ControlTargetWorld','ControlDirectionWorld','EntryWorld','GuideOriginWorld','GuideDirectionWorld') for a in 'XYZ']
            fields += ['HeadLocalToRAS_' + str(i) + str(j) for i in range(4) for j in range(4)]
            self._head_follow_sample_writer = csv.DictWriter(stream, fieldnames=fields)
            self._head_follow_sample_writer.writeheader()
            stream.flush()
            prepared['target_node'].SetLocked(True)
            config = dict(self._head_follow_policy.snapshot, duration_s=prepared['duration_s'],
                          target_local_points=prepared['local_points'].tolist(),
                          calibration_signature=prepared['calibration_signature'],
                          control_mode=self.control_mode, use_gpr=bool(self.control_use_gpr),
                          target_frame_mode=prepared.get('target_frame_mode','head_attached'),
                          follow_behavior=prepared.get('follow_behavior','continuous'),
                          analysis_protocol=prepared.get('analysis_protocol',dict(max_gap_s=.3,lag_length_mm=100.,lag_max_s=2.,recovery_dwell_s=.3)),
                          frozen_world_pose=[a.tolist() for a in prepared.get('frozen_world_pose',[])],
                          study_variant=self.active_control_experiment_context.get('study_variant',''),
                          telemetry_interval_s=0.1, history_tail_limit=2000, head_pose_filter_frames=3)
            self._head_follow_config = config
            self._head_follow_config_digest = hashlib.sha256(
                json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()
            self.head_follow_active = True
            log = getattr(self.ui, 'logTextEdit', None)
            if log is not None:
                document = log.document() if callable(log.document) else log.document
                self._head_follow_log_document = document
                limit = document.maximumBlockCount
                self._head_follow_old_log_limit = int(limit() if callable(limit) else limit)
                document.setMaximumBlockCount(5000)
            self._update_head_follow_ui()
        except Exception:
            stream.close()
            self._head_follow_sample_stream = None
            prepared['target_node'].SetLocked(self._head_follow_target_was_locked)
            self.head_follow_active = False
            self._update_head_follow_ui()
            raise

    def _head_follow_geometry_unchanged(self):
        plan = self._head_follow_plan
        head = slicer.mrmlScene.GetFirstNodeByName('Head')
        node = plan['target_node']
        current_points = []
        for index in (0, 1):
            point = [0., 0., 0.]
            node.GetNthControlPointPosition(index, point)
            current_points.append(point)
        return bool(self.serial_controller and self.serial_controller.connected
                    and int(self.serial_controller.connection_epoch) == plan['connection_epoch']
                    and np.allclose(current_points, plan['local_points'], atol=1e-8, rtol=0)
                    and head and head.GetID() == plan['head_node_id']
                    and self.head_motion_transform_node
                    and self.head_motion_transform_node.GetID() == plan['motion_node_id']
                    and head.GetTransformNodeID() == plan['motion_node_id']
                    and node.GetTransformNodeID() == plan['motion_node_id']
                    and node.GetNumberOfControlPoints() == 2
                    and self._gpr_calibration_signature() == plan['calibration_signature']
                    and self.head_tracking_registered
                    and np.array_equal(self.head_model_to_marker_matrix, plan['marker_binding'])
                    and np.array_equal(self._reference_to_ras_array(), plan['reference_to_ras']))

    def _refresh_continuous_head_follow_target(self):
        plan = self._head_follow_plan
        matrix = vtk.vtkMatrix4x4()
        self.head_motion_transform_node.GetMatrixTransformToWorld(matrix)
        motion = self.vtk_to_numpy(matrix)
        if not self._head_follow_rigid_pose_valid(motion):
            raise ValueError('头模运动变换不是有效刚体变换')
        points = [(motion @ np.r_[p, 1.])[:3] for p in plan['local_points']]
        world = [np.asarray(self.convert_point_ras_to_world(p), dtype=float) for p in points]
        pose = self._normalize_target_pose(world[0], world[1] - world[0])
        if plan.get('target_frame_mode') == 'frozen_world':
            pose = tuple(np.asarray(v,float).copy() for v in plan['frozen_world_pose'])
        if pose is None:
            raise ValueError('移动后的目标点或方向无效')
        base_point, base_direction = self.convert_vectors_to_base_coordinates(*pose)
        q_target = IK_checked(base_point, base_direction)
        # Same absolute box as _project_command_increment; do not silently clip an unreachable target.
        if np.max(np.abs(q_target)) > float(self.control_travel_limit_mm) + 1e-6:
            raise ValueError('移动后的目标超出当前冻结的四轴软件行程范围')
        self.target_pose_world = {'pos': pose[0].copy(), 'dir': pose[1].copy()}
        return motion

    def _head_follow_ready(self):
        if not getattr(self, 'head_follow_active', False):
            return False
        try:
            if not self._head_follow_geometry_unchanged():
                self._stop_continuous_head_follow('geometry_changed', '标定、绑定、场景或串口已改变')
                return False
            observation = self._head_follow_observation()
            action = self._head_follow_policy.observe_tracking(**observation)
            if action.startswith('abort'):
                self._stop_continuous_head_follow('tracking_lost',
                    '运动期间跟踪失效' if action == 'abort_in_motion' else '跟踪恢复等待超时')
                return False
            if action == 'pause':
                self._reset_control_measurement_filter()
                self._reset_ray_stability_state()
                self._update_head_follow_ui()
                return False
            if action == 'resume':
                self._reset_control_measurement_filter()
                self._reset_ray_stability_state()
                self.ukf.reset_state()
                self._reset_physical_memory('head_follow_tracking_resumed')
                self.gpr_prev_q_m = self.gpr_prev_prev_q_m = self.prev_q_reference = None
                self.prev_delta_q_cmd = np.zeros(4)
                self.prev_prev_delta_q_cmd = np.zeros(4)
                self.prev_feedback_command_smoothed = self.prev_delta_q_cmd_smoothed = None
                self.last_control_ndi_frame_id = -1
            self._refresh_continuous_head_follow_target()
            self._update_head_follow_ui()
            return True
        except Exception as error:
            # A deleted/invalid MRML object must also stop an in-flight follow run.
            self._stop_continuous_head_follow('target_invalid', str(error))
            return False

    def _head_follow_watchdog_tick(self):
        if not getattr(self, 'head_follow_active', False):
            return
        ready = self._head_follow_ready()
        if not getattr(self, 'head_follow_active', False):
            return
        if getattr(self, '_audit_start_event_id', None) is not None:
            return  # No measurement/command is attributed to an unacknowledged attempt.
        duration = self._head_follow_plan['duration_s']
        if duration > 0 and time.monotonic() - self._head_follow_started >= duration:
            self._stop_continuous_head_follow('duration_complete', '达到预设持续跟随时长')
            return
        try:
            now = time.monotonic()
            pair = (int(self.latest_head_frame_id), int(self.latest_ndi_frame_id))
            if (now - self._head_follow_last_sample_time < 0.1
                    or (ready and pair == self._head_follow_last_sample_pair)):
                return
            self._head_follow_last_sample_time = now
            self._head_follow_last_sample_pair = pair
            evaluation_pose = self._head_follow_evaluation_pose() if ready else None
            measured = self._measure_surface_error_once(evaluation_pose) if ready else None
            valid = bool(measured is not None and all(np.isfinite(float(x)) and float(x) >= 0 for x in measured))
            position, angle = measured if valid else (None, None)
            within = bool(valid and position <= self.control_tolerance_pos and angle <= self.control_tolerance_ang)
            if valid:
                self._head_follow_valid_samples += 1
                self._head_follow_within_samples += int(within)
                self._head_follow_position_sq += position ** 2
                self._head_follow_angle_sq += angle ** 2
                self._head_follow_position_max = max(self._head_follow_position_max, position)
                self._head_follow_angle_max = max(self._head_follow_angle_max, angle)
            else:
                self._head_follow_invalid_samples += 1
            matrix = vtk.vtkMatrix4x4()
            self.head_motion_transform_node.GetMatrixTransformToWorld(matrix)
            motion = self.vtk_to_numpy(matrix)
            row = dict(schema_version=1, RunId=self.active_control_experiment_context['run_id'],
                       HostMonoTime=now, Elapsed_s=max(0., now - self._head_follow_started),
                       State=self._head_follow_policy.state, HeadFrameId=pair[0], ProbeFrameId=pair[1],
                       HeadReceiveMono=self.latest_head_receive_monotonic,
                       ProbeReceiveMono=self.latest_ndi_receive_monotonic,
                       MeasurementValid=int(valid), TargetValid=int(ready),
                       MeasurementReason='' if valid else ('no_valid_surface_measurement' if ready else 'tracking_unavailable'),
                       SurfaceErrorNDI_mm=position,
                       AxisAngleNDI_deg=angle, WithinTolerance=int(within),
                       OutstandingMotion=int(bool(getattr(self,'is_motor_moving',False) or getattr(self,'control_waiting_for_done',False))),
                       PlannedDuration_s=self._head_follow_plan['duration_s'],
                       PositionTolerance_mm=self.control_tolerance_pos, AngleTolerance_deg=self.control_tolerance_ang,
                       TargetFrameMode=self._head_follow_plan.get('target_frame_mode','head_attached'),
                       StudyVariant=self.active_control_experiment_context.get('study_variant',''),
                       ControlProfileDigest=getattr(self,'control_profile_digest',''),
                       FollowBehavior=self._head_follow_plan.get('follow_behavior','continuous'))
            protocol=self._head_follow_config.get('analysis_protocol',{}) if hasattr(self,'_head_follow_config') else {}
            row.update(IntegrationMaxGapS=protocol.get('max_gap_s',.3),LagLengthMm=protocol.get('lag_length_mm',100.),
                       LagMaxS=protocol.get('lag_max_s',2.),RecoveryDwellS=protocol.get('recovery_dwell_s',.3))
            geometry = self._head_follow_measured_geometry() if ready else {}
            for prefix, values in [('TargetWorld', evaluation_pose['pos'] if evaluation_pose else np.zeros(3)),
                                   ('DirectionWorld', evaluation_pose['dir'] if evaluation_pose else np.zeros(3)),
                                   ('ControlTargetWorld', self.target_pose_world['pos']),
                                   ('ControlDirectionWorld', self.target_pose_world['dir']),
                                   ('EntryWorld', geometry.get('entry',np.full(3,np.nan))),
                                   ('GuideOriginWorld', geometry.get('origin',np.full(3,np.nan))),
                                   ('GuideDirectionWorld', geometry.get('direction',np.full(3,np.nan)))]:
                row.update({prefix + axis: float(value) if ready else None
                            for axis, value in zip('XYZ', values)})
            row.update({'HeadLocalToRAS_' + str(i) + str(j): float(motion[i, j])
                        for i in range(4) for j in range(4)})
            self._head_follow_sample_writer.writerow(row)
            self._head_follow_sample_stream.flush()
        except Exception as error:
            self._run_data_valid = False
            self._stop_continuous_head_follow('export_failed', '跟随测量记录失败：' + str(error))

    def _head_follow_error_action(self, raw_position, raw_angle, filtered_position, filtered_angle):
        if getattr(self,'_head_follow_one_shot_latched',False):
            self._head_follow_policy.state='MONITORING'
            self._update_head_follow_ui()
            return 'monitor'
        action = self._head_follow_policy.error_action(
            max(raw_position, filtered_position), max(raw_angle, filtered_angle),
            (int(self.latest_head_frame_id), int(self.latest_ndi_frame_id)))
        if (getattr(self,'_head_follow_plan',{}).get('follow_behavior')=='one_shot_monitor' and action=='hold'):
            self._head_follow_one_shot_latched=True
            self._head_follow_policy.state='MONITORING'
            action='monitor'
        self._update_head_follow_ui()
        return action

    def _update_head_follow_ui(self):
        active = bool(getattr(self, 'head_follow_active', False))
        policy = getattr(self, '_head_follow_policy', None)
        state = policy.state if active and policy else 'IDLE'
        texts = {'IDLE': '未启动', 'TRACKING': '正在跟随调整',
                 'HOLDING': '已对准，持续监测', 'MONITORING':'一次对准完成 仅监测不再调整', 'WAITING_TRACKING': '跟踪暂停，等待新鲜位姿'}
        if hasattr(self.ui, 'continuousHeadFollowButton'):
            self.ui.continuousHeadFollowButton.text = '停止持续跟随' if active else '开始持续跟随'
            self.ui.continuousHeadFollowButton.enabled = active or not self._experiment_is_busy()
        if hasattr(self.ui, 'headFollowStatusLabel'):
            stopped = getattr(self, '_head_follow_last_stop_reason', None)
            self.ui.headFollowStatusLabel.text = (
                '已停止：' + stopped + '；恢复前请 HOME' if not active and stopped else texts[state])
        for name in ('headFollowModeComboBox', 'headFollowResumeFactorSpinBox', 'headFollowDurationSpinBox', 'headFollowFrameCombo', 'headFollowBehaviorCombo','studyMaxGapSpin','studyLagWeightSpin','studyLagMaxSpin','studyRecoveryDwellSpin'):
            if hasattr(self.ui, name):getattr(self.ui, name).enabled = not active
        if active:
            for name in ('autoTuneButton', 'ukfButton', 'ukfGprButton', 'lqrButton', 'lqrGprButton'):
                if hasattr(self.ui, name):getattr(self.ui, name).enabled = False
        for name, previous in getattr(self, '_head_follow_ui_enabled', {}).items():
            if hasattr(self.ui, name):getattr(self.ui, name).enabled = False if active else previous
        if active and state != getattr(self, '_head_follow_last_ui_state', None):
            self._head_follow_last_ui_state = state
            context = getattr(self, '_audit_run_context', None) or {}
            active_context = getattr(self, 'active_control_experiment_context', None) or {}
            if (context.get('run_id') == active_context.get('run_id')
                    and active_context.get('run_id')
                    and getattr(self, '_attempt_ended_run_id', None) is None):
                self._audit_event('HeadFollowState', State=state)

    def _stop_continuous_head_follow(self, status, reason):
        if not getattr(self, 'head_follow_active', False):
            return
        self.control_failure_status = str(status)
        self.control_failure_reason = str(reason)
        self.stop_feedback_control(hardware_stop=True)

    def _finish_continuous_head_follow(self, status, reason):
        if not getattr(self, 'head_follow_active', False) or getattr(self, '_head_follow_finalizing', False):
            return
        self._head_follow_finalizing = True
        self._head_follow_last_stop_reason = str(reason or status)
        self.head_follow_active = False
        if getattr(self, 'head_follow_timer', None):self.head_follow_timer.stop()
        policy = self._head_follow_policy
        stream = getattr(self, '_head_follow_sample_stream', None)
        try:
            if stream is not None:
                stream.flush()
                os.fsync(stream.fileno())
            n = self._head_follow_valid_samples
            context = dict(self.active_control_experiment_context or self._audit_run_context)
            row = dict(schema_version=1, RunId=context['run_id'],
                       ExperimentSession=context['experiment_session'], TrialIndex=context['trial_index'],
                       Mode=self.control_result_mode, CompletionStatus=str(status), FailureReason=str(reason),
                       Duration_s=max(0., time.monotonic() - self._head_follow_started),
                       ValidSamples=n, InvalidSamples=self._head_follow_invalid_samples,
                       ValidSampleWithinRatio=self._head_follow_within_samples / n if n else None,
                       SurfaceRMSE_NDI_mm=math.sqrt(self._head_follow_position_sq / n) if n else None,
                       AngleRMSE_NDI_deg=math.sqrt(self._head_follow_angle_sq / n) if n else None,
                       SurfaceMax_NDI_mm=self._head_follow_position_max if n else None,
                       AngleMax_NDI_deg=self._head_follow_angle_max if n else None,
                       HoldEpisodes=policy.hold_episodes, ResumeEpisodes=policy.resume_episodes,
                       PauseEpisodes=policy.pause_episodes, DataValidity=int(self._run_data_valid),
                       CalibrationVersion=context.get('calibration_version', ''),
                       GprModelVersion=context.get('gpr_model_version', ''),
                       ControlProfileDigest=getattr(self, 'control_profile_digest', ''),
                       HeadFollowConfigDigest=self._head_follow_config_digest,
                       SamplesFile=os.path.basename(self._head_follow_sample_path), ReferenceIsIndependentTruth=0)
            path = os.path.join(self.experiment_data_dir, 'head_follow_summary_v1.csv')
            exists = os.path.exists(path) and os.path.getsize(path) > 0
            if exists:
                with open(path, encoding='utf-8', newline='') as check:
                    if next(csv.reader(check), []) != list(row):
                        raise ValueError('持续跟随汇总表头不一致，原文件保留')
            with open(path, 'a', encoding='utf-8', newline='') as output:
                writer = csv.DictWriter(output, fieldnames=list(row))
                if not exists:writer.writeheader()
                writer.writerow(row)
                output.flush()
                os.fsync(output.fileno())
            self._audit_event('HeadFollowSummary', **row)
        finally:
            if stream is not None:stream.close()
            self._head_follow_sample_stream = None
            document = getattr(self, '_head_follow_log_document', None)
            if document is not None:
                document.setMaximumBlockCount(self._head_follow_old_log_limit)
                self._head_follow_log_document = None
            node = self._head_follow_plan.get('target_node')
            if node is not None:node.SetLocked(self._head_follow_target_was_locked)
            self._update_head_follow_ui()

    def _handle_feedback_mode_button(self, mode, use_gpr):
        if getattr(self, 'head_follow_active', False):
            slicer.util.warningDisplay('请先停止持续跟随，再启动一次性反馈试验。')
            return False
        requested_key = self._feedback_mode_key(mode, use_gpr)
        active_key = self._feedback_mode_key(
            getattr(self, 'control_mode', 'dls'),
            bool(getattr(self, 'control_use_gpr', False)),
        )
        if self.control_active:
            if requested_key != active_key:
                slicer.util.warningDisplay(
                    '已有其他反馈试验正在运行；请先用当前模式按钮或 STOP 停止。'
                )
                return False
            self.stop_feedback_control(hardware_stop=True)
            return True

        self.control_mode = str(mode)
        self.control_use_gpr = bool(use_gpr)
        self.start_feedback_control()
        self._update_experiment_button_text()
        return bool(self.control_active)

    @staticmethod
    def _normalize_target_pose(position, direction):
        try:
            position = np.asarray(position, dtype=float).reshape(-1)
            direction = np.asarray(direction, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            return None
        if position.size != 3 or direction.size != 3:
            return None
        if not np.all(np.isfinite(position)) or not np.all(np.isfinite(direction)):
            return None
        direction_norm = float(np.linalg.norm(direction))
        if not np.isfinite(direction_norm) or direction_norm <= 1e-6:
            return None
        return position.copy(), direction / direction_norm

    def onToggleFeedbackControl(self):
        return self._handle_feedback_mode_button('dls', False)

    # ---------------------------------------------------------------
    # 手动单点试验：选点（或手填）后直接按 A/B/C 三个按钮之一
    # ---------------------------------------------------------------
    def onManualPickButton(self):
        """复用画线选点：第 1 点为入点，两点连线为方向。"""
        return self.onPickTargetPosButton()

    def _manual_trial_target(self):
        """返回 (pos, dir) 或 None；优先标记线，其次两个输入框。"""
        line = getattr(self, 'vector_line_node', None)
        if line is not None and line.GetNumberOfControlPoints() >= 2:
            p1_ras = self._get_markup_point_world(line, 0)
            p2_ras = self._get_markup_point_world(line, 1)
            p1 = self.convert_point_ras_to_world(p1_ras)
            p2 = self.convert_point_ras_to_world(p2_ras)
            direction = np.asarray(p2, float) - np.asarray(p1, float)
            norm = float(np.linalg.norm(direction))
            if np.isfinite(norm) and norm > 1e-8:
                return np.asarray(p1, float), direction / norm
        return self._normalize_target_pose(
            self.parse_vector(self.ui.vector1Edit.text.strip()),
            self.parse_vector(self.ui.vector2Edit.text.strip()),
        )

    def _start_manual_trial(self, mode, use_gpr, label):
        if self.control_active:
            self.stop_feedback_control(hardware_stop=False)
            return
        pose = self._manual_trial_target()
        if pose is None:
            slicer.util.warningDisplay('请先选点或填写目标点与方向（方向不能为零向量）。')
            return
        self.control_mode, self.control_use_gpr = mode, bool(use_gpr)
        self._manual_trial_label = str(label)
        self.target_pose_world = {'pos': np.asarray(pose[0], float),
                                  'dir': np.asarray(pose[1], float)}
        if hasattr(self.ui, 'manualTrialStatusLabel'):
            self.ui.manualTrialStatusLabel.text = (
                f'手动 {label}：目标 ({pose[0][0]:.2f}, {pose[0][1]:.2f}, {pose[0][2]:.2f}) mm')
        self.start_feedback_control(continuous=False)

    def onManualTrialDlsButton(self):
        return self._start_manual_trial('dls', False, 'A:DLS')

    def onManualTrialUkfButton(self):
        return self._start_manual_trial('ukf', False, 'B:UKF')

    def onManualTrialUkfGprButton(self):
        return self._start_manual_trial('ukf', True, 'C:UKF+GPR')

    def _manual_trials_csv_path(self):
        self._ensure_experiment_data_dirs()
        return os.path.join(self.experiment_data_dir, 'manual_trials.csv')

    def _append_manual_trial_row(self, status, reason, measurement, context):
        """每次手动单点试验结束追加一行；字段与论文指标一一对应。"""
        path = self._manual_trials_csv_path()
        fields = ['Time', 'ExperimentSession', 'TrialIndex', 'RunId', 'ManualMethod',
                  'ControlMode', 'FeedbackType', 'TargetX_mm', 'TargetY_mm', 'TargetZ_mm',
                  'DirX', 'DirY', 'DirZ', 'PosError_mm', 'AngleError_deg',
                  'WithinTolerance', 'FinalMeasurementValid', 'ValidFinalSamples',
                  'CompletionStatus', 'FallbackReason', 'CalibrationVersion',
                  'GprModelVersion', 'ConditionSignature', 'MeasurementPolicy']
        pose = getattr(self, 'target_pose_world', None) or {}
        pos = pose.get('pos')
        direction = pose.get('dir')
        valid = bool(measurement.get('FinalMeasurementValid', False))
        raw_pos = measurement.get('MeasuredFinalError')
        raw_ang = measurement.get('MeasuredFinalAngle')
        finite = lambda value: value is not None and np.isfinite(float(value))
        pos_err = float(raw_pos) if valid and finite(raw_pos) else None
        ang_err = float(raw_ang) if valid and finite(raw_ang) else None
        within = bool(pos_err is not None and ang_err is not None
                      and pos_err <= float(self.control_tolerance_pos)
                      and ang_err <= float(self.control_tolerance_ang))
        condition = getattr(self, 'gpr_training_condition_signature', None) or (
            self.gpr_speed_setting, self.gpr_acceleration_setting, self.gpr_load_condition)
        row = {
            'Time': time.strftime('%Y-%m-%d %H:%M:%S'),
            'ExperimentSession': context.get('experiment_session', ''),
            'TrialIndex': context.get('trial_index', ''),
            'RunId': context.get('run_id', ''),
            'ManualMethod': getattr(self, '_manual_trial_label', ''),
            'ControlMode': str(getattr(self, 'control_result_mode', '')),
            'FeedbackType': str(getattr(self, 'control_result_mode', '')).upper(),
            'TargetX_mm': None if pos is None else float(pos[0]),
            'TargetY_mm': None if pos is None else float(pos[1]),
            'TargetZ_mm': None if pos is None else float(pos[2]),
            'DirX': None if direction is None else float(direction[0]),
            'DirY': None if direction is None else float(direction[1]),
            'DirZ': None if direction is None else float(direction[2]),
            'PosError_mm': pos_err, 'AngleError_deg': ang_err,
            'WithinTolerance': int(within),
            'FinalMeasurementValid': int(valid),
            'ValidFinalSamples': int(measurement.get('ValidFinalSamples', 0)),
            'CompletionStatus': str(status),
            'FallbackReason': str(measurement.get('FallbackReason', reason or '')),
            'CalibrationVersion': context.get('calibration_version', ''),
            'GprModelVersion': context.get('gpr_model_version', ''),
            'ConditionSignature': '-'.join(str(v) for v in condition),
            'MeasurementPolicy': str(getattr(self, 'gpr_measurement_policy', '')),
        }
        new_file = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, 'a', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        if hasattr(self.ui, 'manualTrialStatusLabel'):
            shown = (f'{pos_err:.3f} mm / {ang_err:.3f}°' if pos_err is not None else '缺测')
            self.ui.manualTrialStatusLabel.text = (
                f'手动 {getattr(self, "_manual_trial_label", "")}: {shown}'
                f'（{"容差内" if within else "超差"}）→ manual_trials.csv')
        return row

    def onUkfFeedbackButton(self):
        return self._handle_feedback_mode_button('ukf', False)

    def onLqrFeedbackButton(self):
        return self._handle_feedback_mode_button('lqr', False)

    def onUkfGprFeedbackButton(self):
        return self._handle_feedback_mode_button('ukf', True)

    def onLqrGprFeedbackButton(self):
        return self._handle_feedback_mode_button('lqr', True)

    def start_feedback_control(self, continuous=False):
        if not self._guard_runtime_mutation('启动反馈'):
            return
        try:
            self._paper_preflight_guidance(str(self.control_mode) + ('_gpr' if self.control_use_gpr else ''))
        except (ValueError, OSError) as error:
            slicer.util.warningDisplay('实验协议未满足：' + str(error)); return
        self._read_measurement_policy()
        self.control_failure_status = 'aborted'
        self.control_failure_reason = ''
        if hasattr(self, 'p2FullTransitionCheck'):
            self.gpr_use_full_transition = bool(self.p2FullTransitionCheck.checked)
        if not self.tracker: slicer.util.warningDisplay("请连接 NDI Tracker"); return
        if not self.serial_controller or not self.serial_controller.connected:
            slicer.util.warningDisplay("请连接串口")
            return
        if self._ndi_dropout_data_unavailable():
            slicer.util.warningDisplay('NDI 丢帧尚未恢复，不能启动反馈试验。')
            return
        if not self._latest_ndi_frame_is_fresh():
            slicer.util.warningDisplay(
                '当前没有新鲜 NDI 帧；请确认刚体可见后重新启动反馈试验。'
            )
            return
        head = slicer.mrmlScene.GetFirstNodeByName('Head')
        if head is None or head.GetPolyData() is None:
            slicer.util.warningDisplay("请先加载名称为 Head 的刚性头模。")
            return
        if (
            getattr(self, 'sweep_active', False)
            or getattr(self, 'is_motor_moving', False)
            or getattr(self, 'waiting_for_open_loop_done', False)
            or self._sequence_busy()
        ):
            slicer.util.warningDisplay("当前仍有运动或扫频任务，不能启动反馈控制。")
            return
        if not self.is_calibrated or not self.base_to_tip_is_calibrated:
            slicer.util.warningDisplay("请先完成所有标定");
            return
        try:
            requested_profile = self._build_control_profile(read_controls=True)
        except ValueError as exc:
            slicer.util.warningDisplay(f'学习通道配置无效：{exc}')
            return
        if requested_profile.uses_prediction and not self._require_gpr_compensation_model(
            f'{self.control_mode.upper()} + GPR feedback trial'
        ):
            return

        if self.control_mode == "lqr":
            lqr_radius = float(
                getattr(self, 'lqr_runtime_closed_loop_radius', np.inf)
            )
            if not np.isfinite(lqr_radius) or lqr_radius >= 1.0:
                slicer.util.warningDisplay(
                    "LQR 实际混合反馈闭环不稳定或增益无效，未启动控制。"
                )
                return

        follow_plan = None
        if continuous:
            try:
                follow_plan = self._prepare_continuous_head_follow()
            except (ValueError, AttributeError, TypeError) as error:
                slicer.util.warningDisplay(str(error))
                return
        target_pose = None
        if (
            self.vector_line_node is not None
            and self.vector_line_node.GetNumberOfControlPoints() >= 2
            and self.target_pose_world is not None
        ):
            target_pose = self._normalize_target_pose(
                self.target_pose_world.get('pos'),
                self.target_pose_world.get('dir'),
            )
        if target_pose is None:
            p_vec = self.parse_vector(self.ui.vector1Edit.text.strip())
            d_vec = self.parse_vector(self.ui.vector2Edit.text.strip())
            target_pose = self._normalize_target_pose(p_vec, d_vec)
        if target_pose is None:
            slicer.util.warningDisplay(
                "目标点和方向必须各含 3 个有限数，且方向不能为零向量。"
            )
            return

        target_pos, target_dir = target_pose
        self.target_pose_world = {'pos': target_pos, 'dir': target_dir}

        self.control_profile = requested_profile
        self.control_profile_digest = requested_profile.digest
        self.control_profile_snapshot = requested_profile.snapshot
        self.control_iteration_counter = 0
        self.max_control_iterations = (self.max_control_iterations if getattr(self,"_study_protocol",None) is not None else 1000)
        self.success_count = 0
        self.brake_success_count = 0
        self.success_threshold = (self.success_threshold if getattr(self,"_study_protocol",None) is not None else 3)
        self.pending_final_result = None

        self.control_result_mode = (
            f'{self.control_mode}_gpr'
            if self.control_use_gpr and self.control_mode in ('ukf', 'lqr')
            else self.control_mode
        )
        if continuous:
            self.control_result_mode += '_head_follow'
        curve_name = f"Trajectory_{self.control_result_mode.upper()}"
        curve_node = slicer.mrmlScene.GetFirstNodeByName(curve_name)
        if curve_node:
            curve_node.RemoveAllControlPoints()

        self.ukf.reset_state()
        self.ukf_consecutive_rejections = 0
        self.prev_delta_q_star = np.zeros(4)
        self.prev_delta_q_cmd = np.zeros(4)
        self.prev_prev_delta_q_cmd = np.zeros(4)
        self.prev_delta_q_cmd_smoothed = None
        self.prev_feedback_command_smoothed = None
        self._paper_initialize_runtime_memory()
        self.gpr_prev_q_m = None
        self.gpr_prev_prev_q_m = None
        self.prev_q_reference = None
        self.gpr_current_ukf_state = None
        self.control_waiting_for_done = False
        self.pending_command_state = None
        self.control_command_send_monotonic = np.nan
        self.control_command_done_monotonic = np.nan
        self.last_control_ndi_frame_id = -1
        self.initial_error_mag = None
        self.is_first_loop = True
        self._reset_control_measurement_filter()
        self._reset_ray_stability_state()

        self.trajectory_points=[]
        self.command_increment_history = []
        self.control_event_records = []
        self.ukf_joint_comparison_records = []
        self.ukf_diagnostic_records = []
        self.last_ukf_comparison_export_path = None
        self._update_ukf_comparison_ui()
        if self.control_timer:
            interval_ms = getattr(self.control_timer, 'interval', 100)
            if callable(interval_ms):
                interval_ms = interval_ms()
            self.control_sample_period_s = float(interval_ms) / 1000.0
        else:
            self.control_sample_period_s = 0.1
        self.control_start_time = time.time()
        self.control_start_monotonic = time.monotonic()

        curve_node = slicer.mrmlScene.GetFirstNodeByName(
            f"Trajectory_{self.control_result_mode.upper()}"
        )
        if curve_node:
            curve_node.RemoveAllControlPoints()

        self.control_active = True
        self.active_control_experiment_context = self._experiment_context()
        self.active_control_experiment_context['run_id'] = (
            f"{self.active_control_experiment_context['experiment_session']}_"
            f"T{int(self.active_control_experiment_context['trial_index']):04d}_"
            f"{self.control_result_mode}_{int(time.time() * 1000)}"
        )
        if continuous:
            try:
                self._start_continuous_head_follow(follow_plan)
            except Exception as error:
                self.control_active = False
                self.active_control_experiment_context = None
                slicer.util.errorDisplay('持续跟随未启动：' + str(error))
                self._update_experiment_button_text()
                return
        # The first command is gated by a durable attempt_start acknowledgement.
        try:
            began = self._begin_control_attempt()
        except Exception as error:
            if not continuous:
                raise
            self._run_data_valid = False
            self._stop_continuous_head_follow('export_failed', '启动审计失败：' + str(error))
            return
        if not began:
            return
        if continuous:
            for name in ('trajectory_points', 'command_increment_history', 'control_event_records',
                         'ukf_joint_comparison_records', 'ukf_diagnostic_records', '_trajectory_samples'):
                setattr(self, name, deque(getattr(self, name), maxlen=2000))
            if self.head_follow_timer is None:
                self.head_follow_timer = qt.QTimer()
                self.head_follow_timer.setInterval(50)
                self.head_follow_timer.timeout.connect(self._head_follow_watchdog_tick)
            self.head_follow_timer.start()
        self._set_experiment_status(
            f"{self.control_result_mode.upper()} 反馈试验进行中："
            f"{self.active_control_experiment_context['experiment_session']} / "
            f"{self.active_control_experiment_context['trial_index']}"
        )
        self._update_experiment_button_text()
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                f"\n=== {self.control_result_mode.upper()} 反馈控制已启动 ==="
            )
            self.ui.logTextEdit.append(
                f'ControlProfile {self.control_profile_digest}: '
                + json.dumps(self.control_profile_snapshot, ensure_ascii=False, sort_keys=True)
            )
            if self.control_mode == 'ukf' and self.control_use_gpr:
                self.ui.logTextEdit.append(
                    '[UKF+GPR] 自适应可信补偿已启用：零命令偏置消除；'
                    '可信残差可按置信度采用 0–100%；补偿范数不超过 '
                    f'{100.0 * self.ukf_gpr_max_relative_authority:.0f}% '
                    'UKF 名义命令；禁止轴命令反向；超过 '
                    f'{self.gpr_training_max_increment:.3f} mm/轴时退回纯 UKF。'
                )
            elif self.control_mode == 'lqr' and self.control_use_gpr:
                self.ui.logTextEdit.append(
                    '[LQR+GPR] 保留原有保守近场调度，并启用零命令偏置消除'
                    '与训练步长范围保护。'
                )

    def stop_feedback_control(self, hardware_stop=False):
        was_active = bool(getattr(self, 'control_active', False))
        if hardware_stop:
            self._defer_attempt_end = True
            try:
                if self.serial_controller and self.serial_controller.connected:
                    self.send_serial_command('STOP')
            finally:
                self._defer_attempt_end = False
            self._cancel_final_sampling('hardware STOP')
        self.control_active = False
        if self.control_timer:
            self.control_timer.stop()
        self._reset_control_measurement_filter()
        self._reset_ray_stability_state()
        self.is_motor_moving = False
        self.prev_delta_q_cmd = np.zeros(4)
        self.prev_prev_delta_q_cmd = np.zeros(4)
        self.prev_delta_q_cmd_smoothed = None
        self.prev_feedback_command_smoothed = None
        self._reset_physical_memory("feedback_run_stop")
        self.gpr_prev_q_m = None
        self.gpr_prev_prev_q_m = None
        self.prev_q_reference = None
        self.ukf_consecutive_rejections = 0
        self.control_waiting_for_done = False
        self.pending_command_state = None
        self.control_command_send_monotonic = np.nan
        self.control_command_done_monotonic = np.nan
        self.control_start_monotonic = np.nan
        self.last_control_ndi_frame_id = -1

        self._update_experiment_button_text()

        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append("=== 反馈控制已停止 ===")
            if hardware_stop:
                self.ui.logTextEdit.append("=== 已发送硬件 STOP 以抑制停机拖尾 ===")
        if self.pending_final_result is None:
            context = (
                dict(self.active_control_experiment_context)
                if self.active_control_experiment_context is not None
                else self._experiment_context()
            )
            try:
                self._export_control_event_trace(self.control_result_mode,
                                                 getattr(self, 'control_event_records', []), context)
                self._export_ukf_joint_comparison(getattr(self, 'ukf_joint_comparison_records', []),
                                                 mode=self.control_result_mode, context=context)
                self._export_ukf_diagnostics(getattr(self, 'ukf_diagnostic_records', []),
                                             mode=self.control_result_mode, context=context)
            except Exception as exc:
                self._run_data_valid = False
                self.control_failure_status = 'export_failed'
                self.control_failure_reason = str(exc)
                self._audit_event('ExportFailed', FailureReason=str(exc))
            if was_active or (getattr(self, '_audit_attempt_kind', '') == 'feedback'):
                self._end_control_attempt(getattr(self, 'control_failure_status', 'aborted'),
                                          getattr(self, 'control_failure_reason', 'feedback stopped'))
            self.active_control_experiment_context = None
            self._set_experiment_status('反馈试验已停止')

    def _measure_surface_error_once(self, target_pose=None):
        """基于当前停稳后的测量值计算一次表面误差与角度误差。"""
        if self.target_pose_world is None or not self.base_to_tip_is_calibrated:
            return None

        mat_world_to_ras = self.get_world_to_ras_matrix()
        target_pose = self.target_pose_world if target_pose is None else target_pose
        p_tgt_world = target_pose['pos']
        d_tgt_world = target_pose['dir']

        p_tgt_ras = np.array(mat_world_to_ras.MultiplyPoint([*p_tgt_world, 1.0])[:3])
        p_plus_d_ras = np.array(mat_world_to_ras.MultiplyPoint([*(p_tgt_world + d_tgt_world), 1.0])[:3])
        d_tgt_ras = p_plus_d_ras - p_tgt_ras
        if np.linalg.norm(d_tgt_ras) > 1e-6:
            d_tgt_ras /= np.linalg.norm(d_tgt_ras)

        # A single fresh cache snapshot; the QTimer collector owns averaging.
        world_to_tip_vtk = self.calculate_latest_raw_world_to_tip_transform()
        if not world_to_tip_vtk:
            return None

        t_act_world = self.vtk_to_numpy(world_to_tip_vtk)
        t_platform_to_tip = self.vtk_to_numpy(self.base_to_tip_calibration)
        try:
            t_platform_act_world = t_act_world @ np.linalg.inv(t_platform_to_tip)
            ray_start_world = t_platform_act_world[:3, 3]
            ray_dir_world = -1.0 * t_platform_act_world[:3, 2]
        except Exception:
            return None

        if np.linalg.norm(ray_dir_world) > 1e-6:
            ray_dir_world /= np.linalg.norm(ray_dir_world)

        hit_pos_ras, _ = self._intersect_skull(ray_start_world, ray_dir_world)
        if hit_pos_ras is None:
            return None

        ray_dir_ras = self._transform_direction_world_to_ras(ray_dir_world, mat_world_to_ras)
        target_sign = 1.0 if np.dot(ray_dir_ras, d_tgt_ras) >= 0.0 else -1.0
        d_tgt_ras_aligned = target_sign * d_tgt_ras

        pos_err_mag = np.linalg.norm(hit_pos_ras - p_tgt_ras)
        dot_product = np.clip(
            np.dot(ray_dir_ras, d_tgt_ras_aligned), -1.0, 1.0
        )
        ang_error = np.degrees(np.arccos(dot_product))
        if ang_error > 90.0:
            ang_error = 180.0 - ang_error

        return pos_err_mag, ang_error

    def _finalize_control_result_after_stop(self, run_token=None):
        """Consume at most one distinct frame per callback, without re-entry."""
        pending = self.pending_final_result
        if pending is None:
            return
        token = pending['run_token'] if run_token is None else run_token
        if token != self.run_lifecycle.token or token != pending['run_token']:
            return
        now = time.monotonic()
        sampler = pending['sampler']
        if now < sampler.start:
            qt.QTimer.singleShot(max(1, int((sampler.start - now) * 1000) + 1),
                                 lambda t=token: self._finalize_control_result_after_stop(t))
            return
        self._set_run_phase('FINAL_SAMPLING')
        if not self.is_motor_moving and self._latest_ndi_frame_is_fresh():
            frame_id = int(getattr(self, 'latest_ndi_frame_id', -1))
            receive_time = float(getattr(self, 'latest_ndi_receive_monotonic', np.nan))
            if frame_id not in sampler.frame_ids and receive_time >= sampler.start:
                measure = self._measure_surface_error_once()
                sampler.offer(frame_id, receive_time, now, measure,
                              quality=float(getattr(self, 'latest_ndi_quality', np.nan)),
                              device_time=(float(self.latest_ndi_timestamp)
                                           if np.isfinite(getattr(self, 'latest_ndi_timestamp', np.nan)) else None))
        if not sampler.finished(now):
            qt.QTimer.singleShot(max(1, int(self.final_error_sample_interval_ms)),
                                 lambda t=token: self._finalize_control_result_after_stop(t))
            return
        measurement = sampler.result()
        measurement.update(FallbackError=pending['fallback_pos_err'],
                           FallbackAngle=pending['fallback_ang_err'],
                           FallbackReason='' if sampler.samples else 'no fresh valid final frame')
        self._final_measurement_metadata = measurement
        self._audit_event('FinalMeasurement', **measurement)
        self._set_run_phase('EXPORTING')
        status = pending.get('completion_status', 'unknown')
        reason = ''
        try:
            metrics = self._compute_feedback_metrics(
                pending.get('trajectory_points', []), pending.get('command_increment_history', []),
                pending.get('control_sample_period_s', 0.1), pending.get('control_event_records', []))
            self.visualize_and_save_trajectory(pending['mode'], pending['trajectory_points'],
                                              context=pending.get('experiment_context'))
            self._export_control_event_trace(pending['mode'], pending.get('control_event_records', []),
                                             pending.get('experiment_context'))
            self._export_ukf_joint_comparison(pending.get('ukf_joint_comparison_records', []),
                                             mode=pending['mode'], context=pending.get('experiment_context'))
            self._export_ukf_diagnostics(pending.get('ukf_diagnostic_records', []),
                                         mode=pending['mode'], context=pending.get('experiment_context'))
            self.record_control_result(
                pending['mode'], measurement['MeasuredFinalError'], measurement['MeasuredFinalAngle'],
                pending['convergence_time'], metrics=metrics,
                context=pending.get('experiment_context'), completion_status=status)
        except Exception as exc:
            status, reason = 'export_failed', str(exc)
            self._run_data_valid = False
            self._set_experiment_status('导出失败：' + reason)
        self._end_control_attempt(status, reason, measurement)
        self.pending_final_result = None
        self.active_control_experiment_context = None
        if self.serial_controller and self.serial_controller.connected:
            self.send_serial_command('STOP')
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                '最终测量 N=' + str(measurement['ValidFinalSamples']) + ': ' +
                (f"{measurement['MeasuredFinalError']:.3f} mm, {measurement['MeasuredFinalAngle']:.3f}°"
                 if measurement['FinalMeasurementValid'] else '无有效终点（回退值仅供诊断）'))
        self._set_experiment_status('反馈试验结束：' + status)

    def _schedule_final_result_collection(
        self,
        mode,
        pos_err_mag,
        ang_error,
        convergence_time,
        log_prefix,
        completion_status,
    ):
        """停止闭环后，等待停稳并延时采集多次最终误差。"""
        token = self.run_lifecycle.invalidate()
        sampling_start = time.monotonic() + float(self.final_error_settle_ms) / 1000.0
        self._set_run_phase('SETTLING')
        self.pending_final_result = {
            'run_token': token,
            'sampler': FinalSampler(token, sampling_start,
                                    sampling_start + max(1.0, float(self.final_error_sample_count) *
                                                         float(self.final_error_sample_interval_ms) / 1000.0 * 3),
                                    max(1, int(self.final_error_sample_count))),
            'mode': mode,
            'fallback_pos_err': pos_err_mag,
            'fallback_ang_err': ang_error,
            'convergence_time': convergence_time,
            'trajectory_points': list(self.trajectory_points),
            'command_increment_history': [np.array(x, dtype=float).copy() for x in self.command_increment_history],
            'control_event_records': [dict(record) for record in self.control_event_records],
            'ukf_joint_comparison_records': [
                dict(record) for record in self.ukf_joint_comparison_records
            ],
            'ukf_diagnostic_records': [
                dict(record) for record in self.ukf_diagnostic_records
            ],
            'control_sample_period_s': float(getattr(self, 'control_sample_period_s', 0.1)),
            'log_prefix': log_prefix,
            'completion_status': str(completion_status),
            'experiment_context': (
                dict(self.active_control_experiment_context)
                if self.active_control_experiment_context is not None
                else self._experiment_context()
            ),
        }
        # The command which triggered convergence has already returned
        # ``GOTO DONE``.  Keep driver enable active during final NDI samples so
        # gravity/backlash cannot move the mechanism after convergence.
        self.stop_feedback_control(hardware_stop=False)
        qt.QTimer.singleShot(self.final_error_settle_ms,
                             lambda t=token: self._finalize_control_result_after_stop(t))

    def _build_control_profile(self, read_controls=False):
        """Snapshot all five learning channels once, before a trial starts."""
        enabled = bool(getattr(self, 'control_use_gpr', False))
        names = ('state_mean', 'process_covariance', 'feedforward',
                 'feedforward_confidence', 'feedback_gain_schedule')
        channels = {name: enabled for name in names}
        if read_controls and enabled:
            for name, checkbox in getattr(self, 'learningChannelChecks', {}).items():
                channels[name] = bool(checkbox.checked)
        propagation = bool(getattr(self, 'gpr_use_full_transition', False))
        if read_controls and hasattr(self, 'p2FullTransitionCheck'):
            propagation = bool(self.p2FullTransitionCheck.checked)
        return ControlProfile(
            **channels,
            propagation_mode='full_residual' if propagation else 'zero_reference_proxy',
            fixed_feedforward_weight=float(self.learningFixedWeightSpin.value)
                if read_controls and hasattr(self, 'learningFixedWeightSpin') else 1.0,
            fixed_feedback_gain=float(self.learningFixedGainSpin.value)
                if read_controls and hasattr(self, 'learningFixedGainSpin') else 1.0,
            control_gain=float(self.control_gain),
            raw_blend=float(self.ukf_raw_blend),
            gain_floor=float(self.ukf_gain_floor),
            gain_scale=float(self.ukf_gain_scale),
            residual_clip_mm=float(self.ukf_gpr_residual_clip_mm),
            max_relative_authority=float(self.ukf_gpr_max_relative_authority),
            uncertainty_ref=float(self.gpr_ff_uncertainty_ref),
            training_increment_limit=float(self.gpr_training_max_increment),
            zero_bias=bool(self.ukf_gpr_zero_bias_enabled),
            prevent_axis_reversal=bool(self.ukf_gpr_prevent_axis_reversal),
            lqr_ff_max=float(self.lqr_ff_max),
            lqr_residual_clip_mm=float(self.lqr_disturbance_clip),
            mode=str(self.control_mode),
            measurement_policy=str(self.gpr_measurement_policy),
            feedback_state_source=('posterior','measured')[int(self.ui.feedbackStateSourceCombo.currentIndex)]
                if read_controls and hasattr(self.ui,'feedbackStateSourceCombo') else 'posterior',
        )

    def _runtime_control_profile(self):
        profile = getattr(self, 'control_profile', None)
        return profile if profile is not None else self._build_control_profile()

    def _predict_control_event(self, q_measured, increment, command_state):
        """Query a candidate without adopting its statistics or mutating memory."""
        profile = self._runtime_control_profile()
        zero = np.zeros(4)
        result = {
            'prediction_valid': False,
            'raw_residual_mean': zero.copy(), 'raw_residual_var': zero.copy(),
            'zero_residual_mean': zero.copy(), 'zero_residual_var': zero.copy(),
            'residual_mean': zero.copy(), 'residual_var': zero.copy(),
        }
        if (not self.is_gpr_trained or self.gpr_model is None
                or self.gpr_scaler is None or not self._event_model_history_ready()):
            return dict(result, fallback='no_event_model')
        if np.max(np.abs(increment)) > profile.training_increment_limit + 1e-9:
            return dict(result, fallback='outside_training_increment')

        def query(candidate):
            prediction = self._predict_raw_event_residual(
                q_measured, candidate, command_state=command_state)
            if len(prediction) > 2 and not bool(prediction[2]):
                raise ValueError('model prediction marked invalid')
            mean = np.asarray(prediction[0], dtype=float).reshape(4)
            variance = np.asarray(prediction[1], dtype=float).reshape(4)
            if (not np.all(np.isfinite(mean)) or not np.all(np.isfinite(variance))
                    or np.any(variance < 0)):
                raise ValueError('invalid model mean/variance')
            return mean, variance

        try:
            mean, variance = query(increment)
            zero_mean, zero_variance = query(zero) if profile.zero_bias else (zero, zero)
        except Exception as exc:
            return dict(result, fallback='prediction_invalid', fallback_detail=str(exc))
        return dict(result, prediction_valid=True, fallback=None,
                    raw_residual_mean=mean, raw_residual_var=variance,
                    zero_residual_mean=zero_mean, zero_residual_var=zero_variance,
                    residual_mean=mean - zero_mean,
                    residual_var=variance + zero_variance)

    def _apply_control_event_prediction(self, increment, event_info):
        """The only learning-statistics entry point to the actual UKF call."""
        mean, variance = self._runtime_control_profile().adopted_statistics(event_info)
        self.ukf.predict_event(increment, mean, variance)
        return mean, variance

    def _compute_ukf_nominal_command(
        self,
        delta_q_star,
        q_reference,
        zeta_posterior,
        combined_error,
        state_confidence=1.0,
        q_measured=None,
    ):
        """Return the UKF posterior feedback command and its audit terms."""
        delta_q_star = np.asarray(delta_q_star, dtype=float).reshape(4)
        q_reference = np.asarray(q_reference, dtype=float).reshape(4)
        zeta_posterior = np.asarray(zeta_posterior, dtype=float).reshape(12)
        if not all(
            np.all(np.isfinite(value))
            for value in (delta_q_star, q_reference, zeta_posterior)
        ) or not np.isfinite(float(combined_error)):
            raise ValueError("UKF feedback input contains non-finite values")

        profile = self._runtime_control_profile()
        feedback_state = zeta_posterior[0:4]
        if profile.feedback_state_source == 'measured':
            if q_measured is None: raise ValueError('Matched feedback requires current raw reconstructed axis state')
            feedback_state=np.asarray(q_measured,float).reshape(4)
            if not np.isfinite(feedback_state).all():raise ValueError('Invalid measured feedback state')
        state_correction = q_reference - feedback_state
        near_target_schedule = (
            1.0
            if combined_error > 2.0
            else max(profile.gain_floor, float(combined_error) / 2.0)
        )
        confidence = float(state_confidence)
        if not np.isfinite(confidence):
            confidence = 0.0
        confidence = float(np.clip(confidence, 0.0, 1.0))
        confidence_speed_scale = 1.0 + (
            max(profile.gain_scale, 1.0) - 1.0
        ) * confidence
        gain_schedule = (
            near_target_schedule * confidence_speed_scale
            if profile.feedback_gain_schedule else profile.fixed_feedback_gain
        )
        geometry_component = (
            profile.control_gain
            * gain_schedule
            * profile.raw_blend
            * delta_q_star
        )
        ukf_feedback_component = (
            profile.control_gain
            * gain_schedule
            * (1.0 - profile.raw_blend)
            * state_correction
        )
        nominal_command = geometry_component + ukf_feedback_component

        command_scale = 1.0
        reversal_metric = float(np.dot(delta_q_star, self.prev_delta_q_star))
        if (
            combined_error < self.ukf_overshoot_error_threshold
            and reversal_metric < 0.0
        ):
            command_scale *= float(self.ukf_reversal_damping)

        if combined_error < self.ukf_overshoot_error_threshold:
            guard_step = (
                np.max(np.abs(state_correction)) * self.ukf_step_guard_ratio
            )
            proposed_step = np.max(np.abs(nominal_command)) * command_scale
            if guard_step > 1e-6 and proposed_step > guard_step:
                command_scale *= guard_step / proposed_step

        geometry_component *= command_scale
        ukf_feedback_component *= command_scale
        nominal_command = geometry_component + ukf_feedback_component
        if not np.all(np.isfinite(nominal_command)):
            raise ValueError("UKF feedback produced non-finite command")
        return nominal_command, {
            'state_correction': state_correction,
            'geometry_component': geometry_component,
            'ukf_feedback_component': ukf_feedback_component,
            'lqr_feedback_component': np.zeros(4),
            'lqr_state': np.full(12, np.nan),
            'ukf_gain_multiplier': gain_schedule * command_scale,
            'ukf_schedule_multiplier': gain_schedule,
            'ukf_guard_multiplier': command_scale,
        }

    def _update_feedback_convergence(self, success_condition, brake_condition):
        """Advance consecutive-frame convergence counters for one new frame."""
        self.success_count = (
            self.success_count + 1 if bool(success_condition) else 0
        )
        self.brake_success_count = (
            self.brake_success_count + 1 if bool(brake_condition) else 0
        )
        if self.success_count >= self.success_threshold:
            return 'success'
        if self.brake_success_count >= self.brake_success_threshold:
            return 'brake'
        if success_condition or brake_condition:
            return 'confirming'
        return None

    def _feedback_elapsed_time(self):
        """Return elapsed control time from a clock immune to wall-time jumps."""
        started = float(getattr(self, 'control_start_monotonic', np.nan))
        if np.isfinite(started):
            return max(0.0, time.monotonic() - started)
        return max(
            0.0,
            time.time() - float(getattr(self, 'control_start_time', time.time())),
        )

    def _compute_lqr_nominal_command(
        self,
        delta_q_star,
        q_reference,
        previous_reference,
        zeta_posterior,
        previous_command,
        position_error_mm,
    ):
        """Return far-field LQR plus a live-measurement terminal correction."""
        delta_q_star = np.asarray(delta_q_star, dtype=float).reshape(4)
        q_reference = np.asarray(q_reference, dtype=float).reshape(4)
        previous_reference = np.asarray(previous_reference, dtype=float).reshape(4)
        zeta_posterior = np.asarray(zeta_posterior, dtype=float).reshape(12)
        previous_command = np.asarray(previous_command, dtype=float).reshape(4)
        position_error_mm = float(position_error_mm)
        gain = np.asarray(self.LQR_K_12, dtype=float)
        if gain.shape != (4, 12) or not np.all(np.isfinite(gain)):
            raise ValueError("LQR gain is invalid")

        error_current = q_reference - zeta_posterior[0:4]
        error_previous = previous_reference - zeta_posterior[4:8]
        lqr_state = np.concatenate([
            error_current,
            error_previous,
            previous_command,
        ])
        raw_blend = float(np.clip(self.lqr_raw_blend, 0.0, 1.0))
        base_geometry_component = (
            raw_blend * float(self.control_gain) * delta_q_star
        )
        base_lqr_component = (
            (1.0 - raw_blend)
            * (-gain @ lqr_state)
            * float(self.lqr_gain_scale)
        )
        blend_start = float(self.lqr_terminal_blend_start_mm)
        blend_full = float(self.lqr_terminal_blend_full_mm)
        if not np.isfinite(position_error_mm):
            terminal_blend = 0.0
        elif blend_start <= blend_full:
            terminal_blend = float(position_error_mm <= blend_full)
        else:
            terminal_blend = float(np.clip(
                (blend_start - position_error_mm) / (blend_start - blend_full),
                0.0,
                1.0,
            ))
        terminal_gain = float(np.clip(self.lqr_terminal_gain, 0.0, 1.0))
        terminal_component = terminal_gain * delta_q_star
        geometry_component = (
            (1.0 - terminal_blend) * base_geometry_component
            + terminal_blend * terminal_component
        )
        lqr_feedback_component = (
            (1.0 - terminal_blend) * base_lqr_component
        )
        nominal_command = geometry_component + lqr_feedback_component
        if not np.all(np.isfinite(nominal_command)):
            raise ValueError("LQR feedback produced non-finite command")
        return nominal_command, {
            'state_correction': error_current,
            'geometry_component': geometry_component,
            'ukf_feedback_component': np.zeros(4),
            'lqr_feedback_component': lqr_feedback_component,
            'lqr_state': lqr_state,
            'ukf_gain_multiplier': np.nan,
            'lqr_terminal_blend': terminal_blend,
            'lqr_terminal_gain': terminal_gain,
            'lqr_observer_disagreement_norm': float(np.linalg.norm(
                delta_q_star - error_current
            )),
        }

    def _precompute_augmented_lqr(self):
        """12D command-event LQR for [error_i, error_{i-1}, u_{i-1}]."""
        A_sys = np.zeros((12, 12))
        # e_{k+1}=e_k-u_k; the history states are shifted at each event.
        A_sys[0:4, 0:4] = np.eye(4)
        A_sys[4:8, 0:4] = np.eye(4)
        B_sys = np.zeros((12, 4))
        B_sys[0:4, 0:4] = -np.eye(4)
        B_sys[8:12, 0:4] = np.eye(4)

        # Cost: x'Qx + u'R u + (u-u_prev)' S (u-u_prev).
        # The cross term is essential: without it, u_prev is not coupled to
        # the optimal command and the nominal 12-D gain collapses to 4-D.
        Q = np.zeros((12, 12))
        Q[0:4, 0:4] = np.eye(4) * 100.0
        Q[4:8, 4:8] = np.eye(4) * 5.0
        rate_weight = max(float(getattr(self, 'lqr_rate_weight', 5.0)), 0.0)
        Q[8:12, 8:12] = np.eye(4) * rate_weight
        R = np.eye(4) * (10.0 + rate_weight)
        N = np.zeros((12, 4))
        N[8:12, :] = -np.eye(4) * rate_weight

        try:
            P = Q.copy()
            converged = False
            for _ in range(500):
                H = R + B_sys.T @ P @ B_sys
                G = B_sys.T @ P @ A_sys + N.T
                K_temp = np.linalg.solve(H, G)
                P_next = A_sys.T @ P @ A_sys + Q - (
                    A_sys.T @ P @ B_sys + N
                ) @ K_temp
                P_next = (P_next + P_next.T) / 2.0
                if np.max(np.abs(P_next - P)) < 1e-9:
                    P = P_next
                    converged = True
                    break
                P = P_next

            if not converged:
                raise RuntimeError("LQR Riccati iteration did not converge")

            H = R + B_sys.T @ P @ B_sys
            self.LQR_K_12 = np.linalg.solve(
                H, B_sys.T @ P @ A_sys + N.T
            )
            self.LQR_A = A_sys
            self.LQR_B = B_sys
            self.LQR_P = P
            self.lqr_closed_loop_radius = float(
                np.max(np.abs(np.linalg.eigvals(A_sys - B_sys @ self.LQR_K_12)))
            )
            riccati_rhs = A_sys.T @ P @ A_sys + Q - (
                A_sys.T @ P @ B_sys + N
            ) @ np.linalg.solve(H, B_sys.T @ P @ A_sys + N.T)
            self.lqr_riccati_residual_max = float(
                np.max(np.abs(P - riccati_rhs))
            )

            # The deployed controller blends a proportional geometry command
            # with -Kx. Validate that exact fixed blend, not only A-BK.
            error_selector = np.zeros((4, 12))
            error_selector[:, 0:4] = np.eye(4)
            raw_blend = float(np.clip(getattr(self, 'lqr_raw_blend', 0.0), 0.0, 1.0))
            geometry_gain = raw_blend * float(getattr(self, 'control_gain', 0.3))
            lqr_gain = (
                (1.0 - raw_blend)
                * float(getattr(self, 'lqr_gain_scale', 0.65))
            )
            self.LQR_runtime_F = (
                geometry_gain * error_selector - lqr_gain * self.LQR_K_12
            )
            self.lqr_runtime_closed_loop_radius = float(
                np.max(np.abs(np.linalg.eigvals(A_sys + B_sys @ self.LQR_runtime_F)))
            )
            if (
                not np.isfinite(self.lqr_closed_loop_radius)
                or not np.isfinite(self.lqr_runtime_closed_loop_radius)
                or self.lqr_runtime_closed_loop_radius >= 1.0
            ):
                raise ValueError("unstable configured LQR feedback blend")
            print(
                "=== LQR gain ready: rate-aware 12-state model, "
                f"nominal radius={self.lqr_closed_loop_radius:.4f}, "
                f"runtime radius={self.lqr_runtime_closed_loop_radius:.4f}, "
                f"Riccati residual={self.lqr_riccati_residual_max:.3e} ==="
            )
        except Exception as e:
            print(f"LQR initialization failed: {e}")
            self.LQR_K_12 = np.zeros((4, 12))
            self.LQR_A = A_sys
            self.LQR_B = B_sys
            self.LQR_P = Q
            self.LQR_runtime_F = np.zeros((4, 12))
            self.lqr_riccati_residual_max = np.inf
            self.lqr_closed_loop_radius = np.inf
            self.lqr_runtime_closed_loop_radius = np.inf

    def set_next_gpr_sweep_seed(self, seed):
        """Use one recorded uint32 seed for the next sweep, then clear it."""
        seed = int(seed)
        if seed < 0 or seed > np.iinfo(np.uint32).max:
            raise ValueError('GPR sweep seed must be in [0, 4294967295]')
        self.gpr_sweep_seed_override = seed

    def _gpr_sweep_fast_fraction(self):
        """Per-axis fast-half fraction of the v3 carrier (0.25 = triangle)."""
        fast = np.asarray(
            getattr(
                self,
                'gpr_sweep_shape_fast_fraction',
                np.array([0.25, 0.225, 0.20, 0.175], dtype=float),
            ),
            dtype=float,
        ).reshape(4)
        return np.clip(fast, 0.05, 0.25)

    def _gpr_sweep_times(self, count):
        """Virtual time of every command in the sweep, including the ramp."""
        count = max(int(count), 1)
        return (
            np.arange(1, count + 1, dtype=float)
            * float(self.gpr_sweep_virtual_dt)
        )

    def _sweep_targets_for_design(self, times, axis_rate_hz, axis_phase_rad):
        """Vectorized v3 nominal path used online and during the design search."""
        return gpr_sweep_v3_targets(
            times,
            axis_rate_hz,
            axis_phase_rad,
            self._gpr_sweep_fast_fraction(),
            float(self.gpr_sweep_position_limit_mm),
            float(self.gpr_sweep_ramp_virtual_s),
        )

    def _score_gpr_sweep_design(
        self, axis_rate_hz, axis_phase_rad, count, command_table=None
    ):
        """Coverage / combination / command-richness score of one design."""
        if command_table is not None:
            targets = np.asarray(command_table, dtype=float).reshape(-1, 4)
        else:
            times = self._gpr_sweep_times(count)
            targets = self._sweep_targets_for_design(
                times, axis_rate_hz, axis_phase_rad
            )
        metrics = gpr_sweep_v3_metrics(
            targets,
            float(self.gpr_sweep_position_limit_mm),
            int(self.gpr_sweep_coverage_bins_per_axis),
            float(self.gpr_sweep_increment_limit_mm),
        )
        return gpr_sweep_v3_score(metrics), metrics

    def _configure_gpr_sweep_random_phase(self, seed=None, event_count=None):
        """Search one reproducible v3 sweep design for the requested commands.

        The search is deterministic for a given seed, command count and
        generator version, so the ``SweepSeed`` stored with every CSV row is
        enough to regenerate the exact nominal path of a recorded session.
        """
        if seed is None:
            seed = int.from_bytes(os.urandom(4), byteorder='little', signed=False)
        seed = int(seed)
        if seed < 0 or seed > np.iinfo(np.uint32).max:
            raise ValueError('GPR sweep seed must be in [0, 4294967295]')
        event_count = max(int(event_count or self.gpr_sweep_event_count), 1)
        self.gpr_sweep_seed = seed
        design = gpr_sweep_v3_design(
            seed,
            event_count,
            self._gpr_sweep_fast_fraction(),
            float(self.gpr_sweep_position_limit_mm),
            float(self.gpr_sweep_increment_limit_mm),
            float(self.gpr_sweep_virtual_dt),
            float(self.gpr_sweep_ramp_virtual_s),
            int(self.gpr_sweep_coverage_bins_per_axis),
            screen_candidates=int(self.gpr_sweep_phase_candidate_count),
            shortlist_size=int(self.gpr_sweep_shortlist_size),
            refine_rounds=int(self.gpr_sweep_refine_rounds),
            refine_budget=int(self.gpr_sweep_refine_budget),
            rate_fraction_low=float(self.gpr_sweep_rate_fraction_low),
            min_stage_rate_gap_hz=float(
                self.gpr_sweep_min_stage_rate_gap_hz
            ),
            fill_fraction=float(self.gpr_sweep_fill_fraction),
            fill_dither=int(self.gpr_sweep_fill_dither),
        )
        rate_hz = np.asarray(design['rates_hz'], dtype=float).reshape(4)
        phase_rad = np.asarray(design['phases_rad'], dtype=float).reshape(4)
        if not gpr_sweep_v3_stage_rate_gap_is_valid(
            rate_hz, self.gpr_sweep_min_stage_rate_gap_hz
        ):
            raise ValueError(
                'generated GPR sweep violates the minimum stage-rate gap'
            )
        self.gpr_sweep_axis_rate_hz = rate_hz
        self.gpr_sweep_carrier_phase = phase_rad
        # v3 has no phase-modulation term; keep the field zeroed so the CSV
        # replay columns stay valid for legacy readers.
        self.gpr_sweep_modulation_phase = np.zeros(4)
        # The nominal path is stored as an explicit per-event table: the search
        # above, the extra gap-filling tour and any future trajectory family all
        # reduce to one row per command event, and the acquisition loop simply
        # looks the row up by event index.
        self.gpr_sweep_command_table = np.asarray(
            design['command_table'], dtype=float
        ).reshape(-1, 4)
        self.gpr_sweep_coverage_commands = int(design['coverage_commands'])
        fill = dict(design.get('fill', {}))
        self.gpr_sweep_fill_events = int(fill.get('tour_events', 0))
        self.gpr_sweep_fill_cells = int(fill.get('filled_cells', 0))
        self.gpr_sweep_fill_missing_cells = int(fill.get('missing_cells', 0))
        self.gpr_sweep_stage_rate_gap_hz = [
            float(value) for value in design.get('stage_rate_gap_hz', [0.0, 0.0])
        ]
        # Re-evaluate the stored table, so the recorded metrics always describe
        # exactly the path the sweep commands (including the filling tour).
        _, metrics = self._score_gpr_sweep_design(
            rate_hz, phase_rad, event_count, self.gpr_sweep_command_table
        )
        self.gpr_sweep_selected_candidate = int(design['selected_candidate'])
        self.gpr_sweep_coverage_cells = int(metrics['cells'])
        self.gpr_sweep_coverage_total_cells = int(metrics['cells_total'])
        self.gpr_sweep_coverage_fraction = float(metrics['coverage_fraction'])
        self.gpr_sweep_max_abs_correlation = float(
            metrics['max_abs_axis_correlation']
        )
        self.gpr_sweep_combination_cells = int(metrics['combination_cells'])
        self.gpr_sweep_combination_total = int(metrics['combination_total'])
        self.gpr_sweep_quadrant_cells = int(metrics['quadrant_cells'])
        self.gpr_sweep_quadrant_total = int(metrics['quadrant_total'])
        self.gpr_sweep_command_cells = int(metrics['command_cells'])
        self.gpr_sweep_command_total = int(metrics['command_total'])
        self.gpr_sweep_command_bands = list(metrics['command_bands'])
        self.gpr_sweep_step_max_mm = float(metrics['step_max_mm'])
        self.gpr_sweep_step_mean_mm = float(metrics['step_mean_mm'])
        self.gpr_sweep_reversal_counts = np.asarray(
            metrics['reversal_counts'], dtype=int
        ).reshape(4)
        return seed

    def _write_gpr_sweep_design_metadata(self):
        if self._paper_write_event_design():
            return
        if getattr(self, 'p1_sampler', None) is not None:
            self._write_active_acquisition_metadata()
            return
        """Write one sidecar file sufficient to reproduce the nominal path."""
        metadata = {
            'AcquisitionContinuationPolicy': (
                'fixed_legacy_collect_then_filter_v1'
                if self._ordinary_legacy_sweep_collection() else 'tracking_required'),
            'SessionId': self.sweep_session_id,
            'SweepPhaseGenerator': self.gpr_sweep_phase_generator,
            'SweepSeed': int(self.gpr_sweep_seed),
            'RequestedCommands': int(self.gpr_sweep_event_count),
            'VirtualDt': float(self.gpr_sweep_virtual_dt),
            'PositionLimitMm': float(self.gpr_sweep_position_limit_mm),
            'IncrementLimitMm': float(self.gpr_sweep_increment_limit_mm),
            'RampVirtualSeconds': float(self.gpr_sweep_ramp_virtual_s),
            # v3 carrier description (rates and shape are the actual design).
            'AxisRateHz': np.asarray(
                self.gpr_sweep_axis_rate_hz, dtype=float
            ).tolist(),
            'AxisFastFraction': self._gpr_sweep_fast_fraction().tolist(),
            'AxisRateCapHz': [
                gpr_sweep_v3_rate_cap_hz(
                    fast,
                    float(self.gpr_sweep_increment_limit_mm),
                    float(self.gpr_sweep_position_limit_mm),
                    float(self.gpr_sweep_virtual_dt),
                )
                for fast in self._gpr_sweep_fast_fraction()
            ],
            'WaveShape': 'piecewise_linear_uniform_marginal_seesaw',
            'CoverageCommands': int(self.gpr_sweep_coverage_commands),
            'StageRateGapHz': [
                float(value) for value in self.gpr_sweep_stage_rate_gap_hz
            ],
            'MinStageRateGapHz': float(self.gpr_sweep_min_stage_rate_gap_hz),
            'MaxConsecutiveInvalidBoundaries': int(
                self.gpr_sweep_max_consecutive_invalid_boundaries
            ),
            'MaxInvalidBoundaryFraction': float(
                self.gpr_sweep_max_invalid_fraction
            ),
            'InvalidFractionMinBoundaries': int(
                self.gpr_sweep_invalid_fraction_min_boundaries
            ),
            'StaleFramePatienceMs': int(self.gpr_sweep_stale_frame_patience_ms),
            'BoundaryMeasurementTimeoutMs': int(
                self.gpr_boundary_measurement_timeout_ms
            ),
            'PostCommandSettleMs': int(self.gpr_sweep_settle_ms),
            'BoundaryAverageTargetFrames': int(
                self.gpr_boundary_average_frames
            ),
            'BoundaryAverageMinFraction': float(
                self.gpr_boundary_average_min_fraction
            ),
            'BoundaryAverageTimeoutMs': int(
                self.gpr_boundary_average_timeout_ms
            ),
            'BoundaryAverageMaxTranslationRmsMm': float(
                self.gpr_boundary_average_max_translation_rms_mm
            ),
            'BoundaryAverageMaxRotationRmsDeg': float(
                self.gpr_boundary_average_max_rotation_rms_deg
            ),
            'BoundaryAverageMaxAxisRmsMm': float(
                self.gpr_boundary_average_max_axis_rms_mm
            ),
            'NdiMaxBoundaryJumpMm': float(
                self.gpr_ndi_max_boundary_jump_mm
            ),
            'MotionMismatchLimitMm': float(
                self.gpr_ndi_max_boundary_jump_mm
            ),
            'NdiEdgeGuardBoundaries': int(
                self.gpr_ndi_edge_guard_boundaries
            ),
            'TrainingMinReversalSamplesPerAxis': int(
                self.gpr_min_reversal_samples_per_axis
            ),
            'VisibilityBinsPerAxis': int(
                self.gpr_sweep_visibility_bins_per_axis
            ),
            'VisibilityMarginCells': int(
                self.gpr_sweep_visibility_margin_cells
            ),
            'FillFraction': float(self.gpr_sweep_fill_fraction),
            'FillDither': int(self.gpr_sweep_fill_dither),
            'FillTourEvents': int(self.gpr_sweep_fill_events),
            'FilledCells': int(self.gpr_sweep_fill_cells),
            'MissingCellsBeforeFill': int(self.gpr_sweep_fill_missing_cells),
            'CarrierPhaseRad': np.asarray(
                self.gpr_sweep_carrier_phase, dtype=float
            ).tolist(),
            'ModulationPhaseRad': np.asarray(
                self.gpr_sweep_modulation_phase, dtype=float
            ).tolist(),
            'CandidateCount': int(self.gpr_sweep_phase_candidate_count),
            'SelectedCandidate': int(self.gpr_sweep_selected_candidate),
            'CoverageBinsPerAxis': int(self.gpr_sweep_coverage_bins_per_axis),
            'CoverageCells': int(self.gpr_sweep_coverage_cells),
            'CoverageTotalCells': int(self.gpr_sweep_coverage_total_cells),
            'CoverageFraction': float(self.gpr_sweep_coverage_fraction),
            'MaxAbsAxisCorrelation': float(
                self.gpr_sweep_max_abs_correlation
            ),
            'StageCombinationCells': int(self.gpr_sweep_combination_cells),
            'StageCombinationTotal': int(self.gpr_sweep_combination_total),
            'DirectionQuadrantCells': int(self.gpr_sweep_quadrant_cells),
            'DirectionQuadrantTotal': int(self.gpr_sweep_quadrant_total),
            'CommandTypeCells': int(self.gpr_sweep_command_cells),
            'CommandTypeTotal': int(self.gpr_sweep_command_total),
            'CommandBandFractions': [
                float(value) for value in self.gpr_sweep_command_bands
            ],
            'CommandStepMaxMm': float(self.gpr_sweep_step_max_mm),
            'CommandStepMeanMm': float(self.gpr_sweep_step_mean_mm),
            'ReversalCounts': np.asarray(
                self.gpr_sweep_reversal_counts, dtype=int
            ).tolist(),
        }
        if getattr(self, '_fixed_tool_reference', None):
            metadata['FixedToolReference'] = self._fixed_tool_state_snapshot()
            metadata['CalibrationSnapshot'] = dict(
                status=self.calibration_validation_status,
                X=matrix_array(self.base_to_tip_calibration).tolist(),
                Y=None if self.world_to_base_matrix is None else matrix_array(self.world_to_base_matrix).tolist(),
                dz_mm=float(geometry_config.dz_mm))
        with open(
            self.gpr_sweep_design_file, 'w', encoding='utf-8'
        ) as stream:
            json.dump(metadata, stream, ensure_ascii=False, indent=2)

    def calculate_sweep_target(self, t):
        """
        Nominal v4 sweep target (mm) for one virtual time.

        Each axis follows a bounded piecewise-linear carrier with an exactly
        uniform position density over [-limit, +limit]; the four axes run at
        mutually incommensurate rates so the joint (X1, Y1, X2, Y2) path fills
        the whole 4-D command box.  The prepared table is used when available,
        because it also carries the gap-filling tour appended by the design
        search; otherwise the analytic carrier is evaluated directly.
        """
        table = getattr(self, 'gpr_sweep_command_table', None)
        if table is not None and len(table):
            dt = max(float(self.gpr_sweep_virtual_dt), 1e-9)
            index = int(round(max(float(t), 0.0) / dt)) - 1
            index = int(np.clip(index, 0, len(table) - 1))
            return np.asarray(table[index], dtype=float).copy()
        return self._sweep_targets_for_design(
            [max(float(t), 0.0)],
            getattr(self, 'gpr_sweep_axis_rate_hz', np.zeros(4)),
            getattr(self, 'gpr_sweep_carrier_phase', np.zeros(4)),
        )[0]

    def calculate_multisine_target(self, t):
        """Backward-compatible alias of :meth:`calculate_sweep_target`."""
        return self.calculate_sweep_target(t)

    def process_goto_done(self):
        """在 GOTO DONE 后的专用稳定时间结束时，统一触发后续动作。"""
        token = getattr(self, '_settling_transaction', None)
        controller = self.serial_controller
        if token is None or not controller:
            return
        epoch, identifier, cancellation_token = token
        txn = controller.transactions.get(identifier)
        if (epoch != controller.connection_epoch or cancellation_token != controller.cancellation_token
                or txn is None or txn.state not in ('done', 'boundary_accepted')):
            return
        if getattr(self, 'sweep_active', False):
            self._try_finalize_sweep_boundary()
            return

        if getattr(self, 'waiting_for_sequence_move', False):
            self._complete_sequence_waypoint()
            return

        if getattr(self, 'control_waiting_for_done', False):
            if self.pending_command_state is not None:
                self.current_axis_state = np.asarray(
                    self.pending_command_state, dtype=float
                ).copy()
                self.pending_command_state = None
            self.control_waiting_for_done = False
            if self.control_active:
                qt.QTimer.singleShot(0, self.run_path_alignment_loop)
            return

        if getattr(self, 'waiting_for_calibration_move', False):
            self.waiting_for_calibration_move = False
            run_token = self.run_lifecycle.token
            qt.QTimer.singleShot(2000, lambda: self.collect_calibration_data()
                if self.calibration_in_progress and self.run_lifecycle.token == run_token
                and controller.connection_epoch == epoch else None)
            return

        if getattr(self, 'waiting_for_calibration_return_home', False):
            self.waiting_for_calibration_return_home = False
            self._finish_calibration_return_boundary()
            return

        if getattr(self, 'waiting_for_dz_move', False):
            self.waiting_for_dz_move = False
            run_token = self.run_lifecycle.token
            qt.QTimer.singleShot(500, lambda: self.collect_dz_sample()
                if self.calibration_in_progress and self.run_lifecycle.token == run_token
                and controller.connection_epoch == epoch else None)
            return

        if getattr(self, 'waiting_for_open_loop_done', False):
            if self.pending_open_loop_state is not None:
                try:
                    self._current_axis_measurement_for_open_loop_gpr()
                    if getattr(self, 'p2_pending_motion', None) is not None:
                        raise ValueError('boundary not yet qualified')
                except (ValueError, FloatingPointError) as exc:
                    deadline = float(txn.done_time) + float(self.gpr_event_settle_ms) / 1000. + 1.
                    if time.monotonic() < deadline:
                        self.goto_debounce_timer.start(20)
                    else:
                        self._clear_pending_open_loop(clear_event_history=True)
                        self._end_control_attempt('tracking_lost', str(exc))
                    return
                self.current_axis_state = np.asarray(
                    self.pending_open_loop_state, dtype=float
                ).copy()
            if (
                self.pending_open_loop_uses_gpr
                and self.pending_open_loop_q_m is not None
                and self.pending_open_loop_command is not None
            ):
                # These become q_{i-1}^m and u_{i-1} at the next open-loop
                # command boundary. The new q_i^m is read from a fresh frame.
                self.gpr_prev_prev_q_m = (
                    None
                    if self.gpr_prev_q_m is None
                    else np.asarray(
                        self.gpr_prev_q_m, dtype=float
                    ).reshape(4).copy()
                )
                self.gpr_prev_q_m = np.asarray(
                    self.pending_open_loop_q_m, dtype=float
                ).copy()
                self.prev_prev_delta_q_cmd = np.asarray(
                    self.prev_delta_q_cmd, dtype=float
                ).reshape(4).copy()
                self.prev_delta_q_cmd = np.asarray(
                    self.pending_open_loop_command, dtype=float
                ).copy()
            else:
                # A non-GPR move breaks the audited event history used by the
                # command-event model, so the next compensated move cold-starts.
                self.gpr_prev_q_m = None
                self.gpr_prev_prev_q_m = None
                self.prev_delta_q_cmd = np.zeros(4)
                self.prev_prev_delta_q_cmd = np.zeros(4)
            self.waiting_for_open_loop_done = False
            self.pending_open_loop_state = None
            self.pending_open_loop_q_m = None
            self.pending_open_loop_command = None
            self.pending_open_loop_uses_gpr = False
            self.open_loop_command_send_monotonic = np.nan
            if self._paper_continue_open_loop_after_boundary():
                return
            if hasattr(self, 'ui') and hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    "=== 开环到位后采集不同的新鲜原始帧并记录正式终点 ==="
                )
            self._open_loop_final_pending = True
            self._set_run_phase('FINAL_SAMPLING')
            run_token = self.run_lifecycle.token
            qt.QTimer.singleShot(500, lambda: self._finish_open_loop_accuracy(run_token))
            return

        # A manual return-to-zero also requires an explicit terminal boundary.
        if getattr(self, '_audit_attempt_kind', '') in ('motion', 'setup'):
            try:
                self._current_axis_measurement_for_open_loop_gpr()
                if getattr(self, 'p2_pending_motion', None) is not None:
                    raise ValueError('boundary not yet qualified')
                self._audit_transport_boundary()
            except (ValueError, FloatingPointError) as exc:
                if time.monotonic() < float(txn.done_time) + float(self.gpr_event_settle_ms) / 1000. + 1.:
                    self.goto_debounce_timer.start(20)
                else:
                    self._reset_physical_memory('manual_boundary_unavailable')
                    self._end_control_attempt('tracking_lost', str(exc))

    def _check_feedback_command_timeout(self, command_id):
        """Compatibility entry point; epoch/host-ID transaction owns timeout."""
        token = getattr(self, '_motion_transaction_tokens', {}).get('control')
        if token is not None:
            self._check_serial_transaction_timeout(*token)

    def _check_open_loop_command_timeout(self, command_id):
        """Compatibility entry point; epoch/host-ID transaction owns timeout."""
        token = getattr(self, '_motion_transaction_tokens', {}).get('open_loop')
        if token is not None:
            self._check_serial_transaction_timeout(*token)

    def _ordinary_legacy_sweep_collection(self):
        """Only the precomputed legacy trajectory can run without optical labels."""
        return bool(getattr(self, 'gpr_acquisition_strategy', '') == 'legacy'
                    and getattr(self, 'p1_sampler', None) is None
                    and not getattr(self, '_paper_event_plan_armed', False))

    def _legacy_sweep_initial_origin_is_known(self):
        """Require firmware HOME evidence and a matching idle command origin."""
        controller = getattr(self, 'serial_controller', None)
        ledger = getattr(self, 'command_ledger', None)
        try:
            return bool(self._ordinary_legacy_sweep_collection()
                        and getattr(self, 'home_pressed', False)
                        and controller is not None and controller.connected
                        and not controller.resync_required
                        and controller.active_motion_id is None
                        and ledger is not None and ledger.quality in ('homed', 'valid')
                        and getattr(self, '_command_ledger_epoch', None) == controller.connection_epoch
                        and np.array_equal(np.asarray(ledger.target, dtype=float),
                                           np.asarray(self.current_axis_state, dtype=float).reshape(4))
                        and np.max(np.abs(np.asarray(ledger.target, dtype=float))) <= .00005)
        except (AttributeError, TypeError, ValueError):
            return False

    def start_multisine_sweep(self):
        if getattr(self, 'sweep_active', False):
            self.onStopExperimentButton()
            return
        if not self._guard_runtime_mutation('启动采集'):
            return
        if (
            getattr(self, 'control_active', False)
            or getattr(self, 'is_motor_moving', False)
            or getattr(self, 'waiting_for_open_loop_done', False)
            or self._sequence_busy()
        ):
            slicer.util.warningDisplay("当前仍有运动或反馈任务，不能启动扫频。")
            return
        if not self.base_to_tip_is_calibrated:
            slicer.util.warningDisplay("请先完成 Base-to-Tip 标定。")
            return
        if not self.is_calibrated: slicer.util.warningDisplay("请先完成 Base Frame 标定！"); return
        if not self.tracker:
            slicer.util.warningDisplay("请先连接 NDI Tracker！")
            return
        if not self.serial_controller or not self.serial_controller.connected:
            slicer.util.warningDisplay("请先连接串口！")
            return
        head = slicer.mrmlScene.GetFirstNodeByName('Head')
        if head is None or head.GetPolyData() is None:
            slicer.util.warningDisplay("请先加载名称为 Head 的刚性头模。")
            return
        # 清除所有历史幽灵标志位
        self.waiting_for_dz_move = False
        self.waiting_for_calibration_move = False
        self.waiting_for_calibration_return_home = False
        self._clear_pending_open_loop(clear_event_history=True)

        if np.any(np.abs(self.current_axis_state) > 0.05):
            slicer.util.warningDisplay(
                "为防止撞击物理限位，GPR 数据会话必须从各轴中点 (0, 0, 0, 0) 开始！\n\n系统正在为您自动回零……\n请在电机停稳后，再次点击“开始扫频采集”。")
            self.onReturnZeroButton()
            return

        self._read_p1p2_options()
        if getattr(self,'_paper_event_plan_armed',False):
            self.gpr_acquisition_strategy = 'legacy'
            self.gpr_sweep_event_count = len(self._paper_event_plan.rows)
        if self.gpr_acquisition_strategy in ('variance','task_active','random') and not self._require_gpr_compensation_model('P1 冻结参考模型'):
            slicer.util.warningDisplay('预测方差对照需要同工况、同标定的冻结参考模型；不会退化为信息矩阵对照。')
            return
        self._reset_physical_memory("acquisition_session_start")
        self.p1_last_selection = None
        self.p1_acquisition_end_reason = '' 
        initial_valid, initial_reason = self._gpr_boundary_measurement_status()
        if not initial_valid:
            slicer.util.warningDisplay('启动前需要可见的新鲜NDI帧：' + str(initial_reason))
            return

        if hasattr(self.ui, 'gprEventCountSpinBox') and not getattr(self,'_paper_event_plan_armed',False):
            self.gpr_sweep_event_count = int(self.ui.gprEventCountSpinBox.value)

        try:
            seed_override = self.gpr_sweep_seed_override
            if getattr(self,'_paper_event_plan_armed',False):
                self.p1_sampler = None
                self._paper_prepare_event_plan(seed_override)
            elif self.gpr_acquisition_strategy == 'legacy':
                self.p1_sampler = None
                self.gpr_sweep_phase_generator = GPR_SWEEP_V3_GENERATOR
                self._configure_gpr_sweep_random_phase(seed_override, self.gpr_sweep_event_count)
            else:
                self._configure_active_acquisition(seed_override, self.gpr_sweep_event_count)
            # An explicit replay seed applies to one session only.  The next
            # ordinary session returns to a newly generated random seed.
            self.gpr_sweep_seed_override = None
        except Exception as exc:
            slicer.util.errorDisplay(f'无法生成扫频随机相位: {exc}')
            return

        if (self._ordinary_legacy_sweep_collection()
                and not self._legacy_sweep_initial_origin_is_known()):
            slicer.util.warningDisplay('扫频启动位置未由本次连接的HOME确认；请先HOME，再标定Base Frame。')
            return

        self.sweep_active = True
        self.sweep_step_counter = 0
        self.sweep_invalid_boundary_count = 0
        self.sweep_consecutive_invalid_boundaries = 0
        self.sweep_boundary_counter = 0
        self.sweep_trajectory_cursor = 0
        self.sweep_segment_id = 0
        self.sweep_current_event_role = 'sweep'
        self.sweep_last_valid_command_state = np.asarray(
            self.current_axis_state, dtype=float
        ).reshape(4).copy()
        self.sweep_blocked_visibility_cells = set()
        self.sweep_skipped_visibility_targets = 0
        self.sweep_current_step_cap_mm = np.nan
        self.sweep_last_valid_q_m = None
        self.sweep_boundary_audit_rows = []
        self.gpr_sweep_effective_report = None
        self.gpr_sweep_effective_report_file = None
        self.gpr_sweep_filtered_report = None
        self.gpr_sweep_filter_error = ''
        context = self._experiment_context()
        unique_suffix = int(time.time() * 1000)
        self.sweep_session_id = (
            f"{context['experiment_session']}_T{context['trial_index']}_"
            f'{unique_suffix}'
        )
        self.sweep_experiment_context = dict(context)
        self.sweep_start_wall_time = time.time()
        self.sweep_manifest_recorded = False
        self.last_gpr_recorded_frame_id = -1
        self.sweep_waiting_for_done = False
        self.sweep_command_send_time = np.nan
        self.sweep_command_send_monotonic = np.nan
        self.sweep_command_done_time = np.nan
        self.sweep_command_done_monotonic = np.nan
        self.sweep_settle_end_monotonic = np.nan
        self.sweep_measurement_deadline_monotonic = np.nan
        self.sweep_measurement_hard_deadline_monotonic = np.nan
        self.sweep_frame_id_at_done = -1
        self.sweep_feature_query_monotonic = np.nan

        # This is only a trajectory parameter; it is not a sampling clock.
        self.virtual_t = 0.0
        self.virtual_dt = float(self.gpr_sweep_virtual_dt)

        self._ensure_experiment_data_dirs()
        self.gpr_pose_data_file = os.path.join(
            self.gpr_session_data_dir,
            f'gpr_pose_data_event_v5_{self.sweep_session_id}.csv',
        )
        self.gpr_sweep_design_file = os.path.splitext(
            self.gpr_pose_data_file
        )[0] + '_sweep_design.json'
        try:
            self._write_gpr_sweep_design_metadata()
        except Exception as exc:
            # Every boundary CSV row still carries the seed, the generator name
            # and the realized phases, and the deterministic search regenerates
            # the same rates from that seed and command count, so a sidecar
            # failure does not invalidate the data session.
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    f'扫频设计元数据文件写入失败（CSV 中仍有种子、生成器和相位）：{exc}'
                )

        if hasattr(self.ui, 'logTextEdit'):
            if self._ordinary_legacy_sweep_collection():
                self.ui.logTextEdit.append(
                    'AcquisitionContinuationPolicy=fixed_legacy_collect_then_filter_v1: '
                    'NDI遮挡、失稳和新帧等待超时只标记无效，继续预设指令；'
                    '采完按原测量门限和连续历史筛选。STOP、串口故障、指令超时和写盘失败仍停止。')
            self.ui.logTextEdit.append(
                "\n=== 开始单 GPR 命令事件扫频：每条命令完成后量测 ==="
            )
            self.ui.logTextEdit.append(
                f"SessionId={self.sweep_session_id}, "
                f"commands={self.gpr_sweep_event_count}, condition=head_phantom"
            )
            self.ui.logTextEdit.append(
                f'SweepSeed={self.gpr_sweep_seed}, '
                f'phase_generator={self.gpr_sweep_phase_generator}'
            )
            self.ui.logTextEdit.append(
                'AxisRateHz='
                f'{np.round(self.gpr_sweep_axis_rate_hz, 5).tolist()}, '
                'AxisFastFraction='
                f'{np.round(self._gpr_sweep_fast_fraction(), 3).tolist()}'
            )
            self.ui.logTextEdit.append(
                'CarrierPhaseRad='
                f'{np.round(self.gpr_sweep_carrier_phase, 8).tolist()}'
            )
            self.ui.logTextEdit.append(
                'WorkspaceCoverage='
                f'{self.gpr_sweep_coverage_cells}/'
                f'{self.gpr_sweep_coverage_total_cells} '
                f'({100.0 * self.gpr_sweep_coverage_fraction:.1f}%), '
                'stageCombinations='
                f'{self.gpr_sweep_combination_cells}/'
                f'{self.gpr_sweep_combination_total}, '
                'directionQuadrants='
                f'{self.gpr_sweep_quadrant_cells}/'
                f'{self.gpr_sweep_quadrant_total}, '
                'commandTypes='
                f'{self.gpr_sweep_command_cells}/'
                f'{self.gpr_sweep_command_total}'
            )
            self.ui.logTextEdit.append(
                'CommandStep max/mean='
                f'{self.gpr_sweep_step_max_mm:.3f}/'
                f'{self.gpr_sweep_step_mean_mm:.3f} mm, '
                'bands(|dq| quartiles of the increment limit)='
                f'{np.round(np.asarray(self.gpr_sweep_command_bands), 3).tolist()}, '
                f'maxAxisCorrelation='
                f'{self.gpr_sweep_max_abs_correlation:.4f}, '
                f'selectedCandidate={self.gpr_sweep_selected_candidate}/'
                f'{self.gpr_sweep_phase_candidate_count - 1}'
            )
            self.ui.logTextEdit.append(
                'StageRateGapHz='
                f'{np.round(np.asarray(self.gpr_sweep_stage_rate_gap_hz), 4).tolist()}, '
                f'coverageCommands={self.gpr_sweep_coverage_commands}, '
                f'fillTourEvents={self.gpr_sweep_fill_events}, '
                f'filledCells={self.gpr_sweep_fill_cells}/'
                f'{self.gpr_sweep_fill_missing_cells}'
            )
            self.ui.logTextEdit.append(
                f'IncrementLimitMm={self.gpr_sweep_increment_limit_mm}, '
                f'visibilityBins={self.gpr_sweep_visibility_bins_per_axis}, '
                f'visibilityMargin={self.gpr_sweep_visibility_margin_cells}'
            )
            self.ui.logTextEdit.append(
                'Boundary sampling: '
                f'settle={self.gpr_sweep_settle_ms} ms, '
                f'average={self.gpr_boundary_average_frames} frames, '
                f'timeout={self.gpr_boundary_average_timeout_ms} ms; '
                'the next command is sent only after averaging completes.'
            )

        self._set_experiment_status(
            f'扫频采集进行中：0/{self.gpr_sweep_event_count}'
        )
        self._update_experiment_button_text()

        # Return to Qt's event loop before committing B0.  NDI publication is
        # driven by another Qt timer, so re-validating synchronously here can
        # turn a just-valid (<75 ms) frame stale while preventing the next
        # tracker callback from running.  Wait asynchronously for a fresh B0
        # with the same bounded deadline used for post-command boundaries.
        self.sweep_initial_boundary_deadline_monotonic = (
            time.monotonic()
            + float(self.gpr_boundary_measurement_timeout_ms) / 1000.0
        )
        qt.QTimer.singleShot(
            int(self.gpr_boundary_poll_interval_ms),
            self._try_start_sweep_boundary,
        )

    def _write_gpr_sweep_effective_report(self, status, reason=''):
        """Persist and display coverage of trainer-eligible measured samples."""
        report = gpr_sweep_effective_data_report(
            getattr(self, 'sweep_boundary_audit_rows', []),
            float(self.gpr_sweep_position_limit_mm),
            int(self.gpr_sweep_coverage_bins_per_axis),
            float(self.gpr_training_max_increment),
            ndi_edge_guard=int(self.gpr_ndi_edge_guard_boundaries),
            motion_mismatch_limit_mm=float(
                self.gpr_ndi_max_boundary_jump_mm
            ),
            min_reversal_samples_per_axis=int(
                self.gpr_min_reversal_samples_per_axis
            ),
        )
        report.update({
            'session_id': self.sweep_session_id,
            'status': str(status),
            'reason': str(reason or ''),
            'acquisition_continuation_policy': str(
                (getattr(self, 'sweep_experiment_context', None) or {}).get(
                    'acquisition_continuation_policy', 'tracking_required')),
            'generated_wall_time': float(time.time()),
            'blocked_visibility_cells': int(len(
                getattr(self, 'sweep_blocked_visibility_cells', set())
            )),
            'visibility_targets_skipped': int(getattr(
                self, 'sweep_skipped_visibility_targets', 0
            )),
        })
        trainer_blockers = list(report.get('trainer_blockers', []))
        if str(status) != 'complete':
            trainer_blockers.insert(0, f'session_status:{status}')
        report['trainer_blockers'] = trainer_blockers
        report['trainer_ready'] = not trainer_blockers
        self.gpr_sweep_effective_report = report

        data_file = str(getattr(self, 'gpr_pose_data_file', '') or '')
        if data_file:
            report_file = os.path.splitext(data_file)[0] + '_effective_coverage.json'
            with open(report_file, 'w', encoding='utf-8') as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2)
            self.gpr_sweep_effective_report_file = report_file

        coverage = report['actual_4d_coverage']
        observable_coverage = report['observable_4d_coverage']
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                '=== Effective measured-data coverage ==='
            )
            self.ui.logTextEdit.append(
                f"valid boundaries={report['valid_boundary_count']}/"
                f"{report['boundary_count']}, effective training samples="
                f"{report['effective_training_samples']}/"
                f"{report['candidate_training_samples']}"
            )
            self.ui.logTextEdit.append(
                f"actual 4-D coverage={coverage['cells']}/"
                f"{coverage['total_cells']} "
                f"({100.0 * coverage['fraction']:.1f}%)"
            )
            self.ui.logTextEdit.append(
                'eligible cells / cells observed in this session='
                f"{observable_coverage['covered_cells']}/"
                f"{observable_coverage['observable_cells']} "
                f"({100.0 * observable_coverage['fraction']:.1f}%, not full workspace); "
                f"blocked visibility cells={report['blocked_visibility_cells']}, "
                f"planned targets skipped={report['visibility_targets_skipped']}"
            )
            for axis in report['axes']:
                self.ui.logTextEdit.append(
                    f"{axis['axis']}: position bins="
                    f"{axis['position_cells']}/"
                    f"{axis['position_total_cells']}, increment bins="
                    f"{axis['increment_cells']}/"
                    f"{axis['increment_total_cells']}, reversals="
                    f"{axis['reversal_count']}/"
                    f"{axis['reversal_opportunities']}"
                )
            self.ui.logTextEdit.append(
                f"invalid boundaries={report['invalid_boundary_count']}/"
                f"{report['boundary_count']} "
                f"({100.0 * report['invalid_fraction']:.1f}%); reasons="
                f"{json.dumps(report['invalid_reason_counts'], ensure_ascii=False, sort_keys=True)}"
            )
            self.ui.logTextEdit.append(
                f"segments={report['segment_count']}, event roles="
                f"{json.dumps(report['event_role_counts'], ensure_ascii=False, sort_keys=True)}"
            )
            self.ui.logTextEdit.append(
                'FIT training coverage (not frozen-model QC readiness)='
                f"{'READY' if report['trainer_ready'] else 'NOT READY'}; "
                f"blockers={json.dumps(report['trainer_blockers'], ensure_ascii=False)}; "
                f"motion mismatch transitions="
                f"{report['motion_mismatch_exceeding_transitions']}"
            )
            self.ui.logTextEdit.append('上述仅判断本会话的 FIT 训练覆盖；短 QC 换向不足不代表已有模型需要重训。')
            if self.gpr_sweep_effective_report_file:
                self.ui.logTextEdit.append(
                    f'coverage report={self.gpr_sweep_effective_report_file}'
                )
        return report

    def _record_gpr_session_manifest(self, status, reason=''):
        self._paper_finish_event_plan()
        if self.sweep_manifest_recorded or self.sweep_session_id is None:
            return
        self._ensure_experiment_data_dirs()
        context = self.sweep_experiment_context or self._experiment_context()
        path = os.path.join(
            self.experiment_data_dir, 'gpr_session_manifest.csv'
        )
        fields = [
            'SessionId', 'ExperimentSession', 'TrialIndex', 'Status', 'Reason',
            'StartWallTime', 'EndWallTime', 'RequestedCommands',
            'CompletedCommands', 'DataFile', 'HeadModel',
            'CalibrationVersion', 'SpeedSetting', 'AccelerationSetting',
            'LoadCondition',
        ]
        row = {
            'SessionId': self.sweep_session_id,
            'ExperimentSession': context['experiment_session'],
            'TrialIndex': context['trial_index'],
            'Status': status,
            'Reason': reason,
            'StartWallTime': self.sweep_start_wall_time,
            'EndWallTime': time.time(),
            'RequestedCommands': self.gpr_sweep_event_count,
            'CompletedCommands': self.sweep_step_counter,
            'DataFile': self.gpr_pose_data_file or '',
            'HeadModel': context['head_model'],
            'CalibrationVersion': context['calibration_version'],
            'SpeedSetting': self.gpr_speed_setting,
            'AccelerationSetting': self.gpr_acceleration_setting,
            'LoadCondition': self.gpr_load_condition,
        }
        exists = os.path.exists(path)
        with open(path, 'a', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        self.sweep_manifest_recorded = True
        if getattr(self, '_audit_attempt_kind', '') == 'sweep':
            self._end_control_attempt(status, reason)
        try:
            self._write_gpr_sweep_effective_report(status, reason)
        except Exception as exc:
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    f'Effective measured-data coverage report failed: {exc}'
                )

    def _latest_ndi_frame_is_fresh(
        self,
        minimum_receive_monotonic=None,
        minimum_frame_id=None,
    ):
        """Return whether the cached NDI frame is fresh and causally eligible."""
        if self._ndi_dropout_data_unavailable():
            return False
        receive_time = getattr(self, 'latest_ndi_receive_monotonic', np.nan)
        frame_id = getattr(self, 'latest_ndi_frame_id', -1)
        ndi_timestamp = getattr(self, 'latest_ndi_timestamp', np.nan)
        if getattr(self, 'missing_detection_counter', 0) != 0:
            return False
        if frame_id < 0 or not np.isfinite(receive_time):
            return False
        if not np.isfinite(ndi_timestamp):
            return False
        if (
            minimum_receive_monotonic is not None
            and np.isfinite(minimum_receive_monotonic)
            and receive_time < float(minimum_receive_monotonic)
        ):
            return False
        if minimum_frame_id is not None and frame_id <= int(minimum_frame_id):
            return False
        if not self._paper_capture_is_eligible(minimum_receive_monotonic):
            return False
        age = time.monotonic() - float(receive_time)
        return 0.0 <= age <= float(self.gpr_max_ndi_frame_age_s)

    def _consume_latest_control_frame(self):
        """Return one new raw NDI frame and mark it consumed for control."""
        minimum_receive_monotonic = None
        command_done_monotonic = float(
            getattr(self, 'control_command_done_monotonic', np.nan)
        )
        if np.isfinite(command_done_monotonic):
            settle_seconds = float(
                getattr(self, 'gpr_event_settle_ms', 0.0)
            ) / 1000.0
            minimum_receive_monotonic = command_done_monotonic + settle_seconds

        if not self._latest_ndi_frame_is_fresh(
            minimum_receive_monotonic=minimum_receive_monotonic,
            minimum_frame_id=self.last_control_ndi_frame_id
        ):
            return None

        frame_id = int(self.latest_ndi_frame_id)
        world_to_tip = self.calculate_latest_raw_world_to_tip_transform()
        if world_to_tip is None:
            return None

        self.last_control_ndi_frame_id = frame_id
        self._control_frame_snapshot = {'frame_id': frame_id,
            'receive_monotonic': float(self.latest_ndi_receive_monotonic),
            'device_time': float(self.latest_ndi_timestamp),
            'clock_fields': dict(getattr(self, '_paper_clock_fields', {}) or {}),
            'clock_evidence_path': str(getattr(self, '_paper_clock_mapping_path', '') or ''),
            'clock_evidence_sha256': str(getattr(self, '_paper_clock_mapping_source_sha256', '') or '')}
        return frame_id, world_to_tip

    def _gpr_boundary_measurement_status(
        self,
        minimum_receive_monotonic=None,
        minimum_frame_id=None,
    ):
        """Validate one raw optical frame for a command-event boundary."""
        if self._ndi_dropout_data_unavailable():
            return False, 'software_injected_ndi_dropout'
        if getattr(self, 'missing_detection_counter', 0) != 0:
            return False, 'optical_tracking_invalid'

        frame_id = int(getattr(self, 'latest_ndi_frame_id', -1))
        receive_time = getattr(self, 'latest_ndi_receive_monotonic', np.nan)
        ndi_timestamp = getattr(self, 'latest_ndi_timestamp', np.nan)
        if frame_id < 0:
            return False, 'missing_ndi_frame_id'
        if not np.isfinite(receive_time):
            return False, 'missing_ndi_receive_time'
        if not np.isfinite(ndi_timestamp):
            return False, 'missing_ndi_device_timestamp'
        if self.latest_raw_ndi_matrix is None:
            return False, 'missing_raw_ndi_transform'
        if frame_id == int(getattr(self, 'last_gpr_recorded_frame_id', -1)):
            return False, 'repeated_boundary_frame'
        if (
            minimum_receive_monotonic is not None
            and np.isfinite(minimum_receive_monotonic)
            and receive_time < float(minimum_receive_monotonic)
        ):
            return False, 'frame_received_before_settle_end'
        if minimum_frame_id is not None and frame_id <= int(minimum_frame_id):
            return False, 'frame_not_newer_than_done_frame'
        if not self._paper_capture_is_eligible(minimum_receive_monotonic):
            return False, 'exposure_interval_not_qualified'

        age = time.monotonic() - float(receive_time)
        if age < 0.0:
            return False, 'ndi_receive_time_in_future'
        if age > float(self.gpr_max_ndi_frame_age_s):
            return False, 'stale_ndi_frame'
        return True, ''

    def _collect_averaged_gpr_boundary_transform(self):
        now=time.monotonic()
        key=(self.sweep_session_id,self.sweep_boundary_counter,self.sweep_command_done_monotonic)
        if getattr(self,'_boundary_pose_key',None)!=key:
            timeout=max(.1,float(self.gpr_boundary_average_timeout_ms)/1000.)
            self._boundary_pose_collector=PoseBoundaryCollector(now,now+timeout,
                max(1,int(self.gpr_boundary_average_frames)),float(self.gpr_boundary_average_min_fraction))
            self._boundary_pose_key=key
        collector=self._boundary_pose_collector
        valid,reason=self._gpr_boundary_measurement_status(
            minimum_receive_monotonic=self.sweep_settle_end_monotonic,minimum_frame_id=self.sweep_frame_id_at_done)
        if valid:
            matrix=self.calculate_latest_raw_world_to_tip_transform()
            if matrix is not None:
                try:
                    collector.offer(int(self.latest_ndi_frame_id),float(self.latest_ndi_receive_monotonic),now,
                        matrix_array(matrix),self._axis_state_from_world_to_tip(matrix),float(self.latest_ndi_quality),
                        capture_evidence=getattr(self,'_paper_clock_fields',{}))
                except (ValueError,FloatingPointError):pass
        if not collector.finished(now):return None,{},'pending_boundary_average'
        average,metadata,reason=collector.result()
        self._boundary_pose_key=None
        if average is None:return None,metadata,reason
        if not reason:
            for key,limit in [('translation_rms_mm',self.gpr_boundary_average_max_translation_rms_mm),
                              ('rotation_rms_deg',self.gpr_boundary_average_max_rotation_rms_deg),
                              ('axis_rms_max_mm',self.gpr_boundary_average_max_axis_rms_mm)]:
                if metadata[key]>float(limit):reason='ndi_average_unstable_'+key;break
        return self._numpy_to_vtk_matrix(average),metadata,reason

    def _try_start_sweep_boundary(self):
        """Commit B0 only after Qt has had a chance to publish a fresh frame."""
        if not getattr(self, 'sweep_active', False):
            return
        if int(getattr(self, 'sweep_step_counter', -1)) != 0:
            return
        if getattr(self, 'sweep_waiting_for_done', False):
            return

        measurement_valid, invalid_reason = self._gpr_boundary_measurement_status()
        if measurement_valid:
            self.sweep_initial_boundary_deadline_monotonic = np.nan
            self.execute_next_sweep_step()
            return

        deadline = getattr(
            self, 'sweep_initial_boundary_deadline_monotonic', np.nan
        )
        if np.isfinite(deadline) and time.monotonic() <= float(deadline):
            qt.QTimer.singleShot(
                int(self.gpr_boundary_poll_interval_ms),
                self._try_start_sweep_boundary,
            )
            return

        reason = invalid_reason or 'initial_boundary_timeout'
        self.sweep_initial_boundary_deadline_monotonic = np.nan
        recorded = self.record_gpr_data_point(
            sample_index=0,
            measurement_valid=False,
            invalid_reason=reason,
        )
        if not recorded:
            self._record_gpr_session_manifest('aborted', 'csv_write_failed')
            self.sweep_active = False
            self._update_experiment_button_text()
            self._set_experiment_status('Sweep aborted: CSV write failed')
            return
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                f'Initial boundary B0 recorded invalid ({reason}); '
                'only a HOME-confirmed fixed legacy trajectory may continue.'
            )
        self._advance_sweep_after_recorded_boundary(False, reason)

    def _abort_gpr_sweep_for_ndi_loss(self, abort_reason):
        """Terminate a sweep that is no longer yielding usable NDI data."""
        observed = max(int(getattr(self, 'sweep_step_counter', 0)), 1)
        invalid = int(getattr(self, 'sweep_invalid_boundary_count', 0))
        invalid_fraction = invalid / float(observed)
        self._record_gpr_session_manifest('aborted', abort_reason)
        self.sweep_active = False
        self.sweep_waiting_for_done = False
        self.is_motor_moving = False
        try:
            self.send_serial_command('STOP')
        except Exception:
            pass
        self._update_experiment_button_text()
        self._set_experiment_status(
            'Sweep aborted: persistent or excessive NDI data loss'
        )
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                'Sweep aborted by NDI-loss protection: '
                f'{abort_reason}; invalid={invalid}/{observed} '
                f'({100.0 * invalid_fraction:.1f}%), consecutive='
                f'{self.sweep_consecutive_invalid_boundaries}.'
            )

    def _gpr_visibility_cell(self, command_state):
        """Map one command state to a reusable 4-D visibility cell."""
        command_state = np.asarray(command_state, dtype=float).reshape(4)
        bins = max(int(self.gpr_sweep_visibility_bins_per_axis), 2)
        limit = max(float(self.gpr_sweep_position_limit_mm), 1e-9)
        normalized = np.clip((command_state + limit) / (2.0 * limit), 0.0, 1.0)
        return tuple(np.minimum((normalized * bins).astype(int), bins - 1))

    @staticmethod
    def _gpr_visibility_cell_label(cell):
        return ':'.join(str(int(value)) for value in cell)

    def _mark_current_gpr_visibility_region_blocked(self):
        """Note an occluded cell plus a small margin, keeping last visible cell.

        This is bookkeeping only (reported in the session manifest); it does not
        remove any command from the planned trajectory.
        """
        center = np.asarray(
            self._gpr_visibility_cell(self.current_axis_state), dtype=int
        )
        bins = max(int(self.gpr_sweep_visibility_bins_per_axis), 2)
        margin = max(int(self.gpr_sweep_visibility_margin_cells), 0)
        for offset_index in np.ndindex(*([2 * margin + 1] * 4)):
            offset = np.asarray(offset_index, dtype=int) - margin
            cell = tuple((center + offset).tolist())
            if all(0 <= value < bins for value in cell):
                self.sweep_blocked_visibility_cells.add(cell)
        if self.sweep_last_valid_command_state is not None:
            self.sweep_blocked_visibility_cells.discard(
                self._gpr_visibility_cell(self.sweep_last_valid_command_state)
            )

    def _complete_gpr_sweep(self):
        # Finishing an E6 plan restores the previous UI/generator configuration.
        # Freeze the actual run mode before that restoration can look legacy.
        ordinary_legacy = self._ordinary_legacy_sweep_collection()
        self._paper_finish_event_plan()
        completion_reason = (
            '' if self.sweep_invalid_boundary_count == 0 else
            f'invalid_boundaries={self.sweep_invalid_boundary_count};'
            f'blocked_visibility_cells={len(self.sweep_blocked_visibility_cells)}'
        )
        self._record_gpr_session_manifest('complete', completion_reason)
        self.sweep_active = False
        self.sweep_waiting_for_done = False
        self.is_motor_moving = False
        if ordinary_legacy:
            self._export_completed_legacy_sweep_events()
        self._update_experiment_button_text()
        self._set_experiment_status(
            f'Sweep complete: commands={self.sweep_step_counter}, '
            f'invalid boundaries={self.sweep_invalid_boundary_count}'
        )
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                '=== Command-event sweep complete: '
                f'commands={self.sweep_step_counter}, '
                f'invalid boundaries={self.sweep_invalid_boundary_count}, '
                f'blocked visibility cells='
                f'{len(self.sweep_blocked_visibility_cells)}; '
                'returning home ==='
            )
        self._after_attempt_end_action = self.onReturnZeroButton

    def _export_completed_legacy_sweep_events(self):
        """Derive both model event tables after acquisition, preserving raw CSV."""
        if not self._ordinary_legacy_sweep_collection():
            return
        self.gpr_sweep_filtered_report = None
        self.gpr_sweep_filter_error = ''
        try:
            from module1_filtering import export_filtered_events
            report = export_filtered_events(self.gpr_pose_data_file)
            self.gpr_sweep_filtered_report = report
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    '采集后筛选完成：GP32/PMGP60共同有效事件='
                    f"{report['common_event_count']}；目录={report['output_directory']}；"
                    '原始CSV保持不变，TEST评价仍选择原始CSV。')
                if report['common_event_count'] == 0:
                    self.ui.logTextEdit.append(
                        '指令采集已完成，但没有可评价事件；空事件表不代表模型通过验证。')
        except Exception as exc:
            # A derived export is independent of raw acquisition and must never
            # issue STOP, relabel measurements or rewrite complete as aborted.
            self.gpr_sweep_filter_error = f'{type(exc).__name__}: {exc}'
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    '采集已完成，自动筛选失败；原始CSV和完成状态保留。'
                    + self.gpr_sweep_filter_error)

    def _send_gpr_sweep_command(
        self, target_state, event_role, count_sweep_event, step_cap_mm=np.nan
    ):
        """Send one command and assign a unique boundary/event identity."""
        target_state = np.asarray(target_state, dtype=float).reshape(4)
        command_send_time = time.time()
        command_send_monotonic = time.monotonic()
        if not self.send_goto_command(target_state):
            reason = str(getattr(self, '_last_goto_rejection_reason', '') or 'serial_send_failed')
            if reason == 'quantized_no_motion':
                reason = 'sweep_design_no_motion'
            self._record_gpr_session_manifest('aborted', reason)
            self.sweep_active = False
            self.sweep_waiting_for_done = False
            self._update_experiment_button_text()
            self._set_experiment_status('Sweep aborted: ' + reason)
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append('Sweep stopped before next command: ' + reason)
            return False
        self.current_axis_state = target_state.copy()
        self.sweep_current_event_role = str(event_role)
        self.sweep_current_step_cap_mm = float(step_cap_mm)
        self.sweep_command_send_time = command_send_time
        self.sweep_command_send_monotonic = command_send_monotonic
        self.sweep_feature_query_monotonic = float(
            (getattr(self,'p1_last_selection',None) or {}).get('query_monotonic',command_send_monotonic))
        self.sweep_command_done_time = np.nan
        self.sweep_command_done_monotonic = np.nan
        self.sweep_settle_end_monotonic = np.nan
        self.sweep_measurement_deadline_monotonic = np.nan
        self.sweep_measurement_hard_deadline_monotonic = np.nan
        self.sweep_frame_id_at_done = -1
        self.sweep_waiting_for_done = True
        self.is_motor_moving = True
        self.sweep_boundary_counter += 1
        if count_sweep_event:
            self.sweep_step_counter += 1
        command_id = int(self.sweep_boundary_counter)
        qt.QTimer.singleShot(
            int(float(self.gpr_command_timeout_s) * 1000.0),
            lambda command_id=command_id, session_id=self.sweep_session_id:
                self._check_sweep_command_timeout(command_id)
                if session_id == self.sweep_session_id else None,
        )
        return True

    def _dispatch_next_sweep_command(self):
        """Send exactly the next planned sweep command.

        The trajectory cursor and the sent-command counter advance together, so
        the configured event count N is literally the number of commands
        transmitted and the number of boundary rows written.  No planned target
        is ever discarded or reshaped: a target that lies in a previously
        occluded visibility cell is still commanded (the cell is only recorded
        as a diagnostic), and the increment is bounded by the same limit the
        design search used, so the executed path equals the designed path.  A
        tighter per-event clip would turn the trajectory into a rate-limited
        chase and silently destroy the 4-D coverage the log reports.
        """
        if not getattr(self, 'sweep_active', False):
            return
        if self._paper_dispatch_event_plan():
            return
        if getattr(self, 'p1_sampler', None) is not None:
            self._dispatch_next_active_command()
            return
        if self.sweep_trajectory_cursor >= self.gpr_sweep_event_count:
            self._complete_gpr_sweep()
            return
        cursor = int(self.sweep_trajectory_cursor)
        self.sweep_trajectory_cursor = cursor + 1
        self.virtual_t = self.sweep_trajectory_cursor * self.virtual_dt
        nominal_target = self.calculate_sweep_target(self.virtual_t)
        sweep_reference = np.asarray(
            self.current_axis_state, dtype=float
        ).reshape(4)
        sweep_increment = nominal_target - sweep_reference
        step_cap = max(float(self.gpr_sweep_increment_limit_mm), 1e-6)
        increment_norm_inf = float(np.max(np.abs(sweep_increment)))
        if increment_norm_inf > step_cap:
            sweep_increment *= step_cap / increment_norm_inf
        target_state = sweep_reference + sweep_increment
        if not self._send_gpr_sweep_command(
            target_state,
            event_role='sweep',
            count_sweep_event=True,
            step_cap_mm=step_cap,
        ):
            return
        if hasattr(self.ui, 'logTextEdit'):
            if self.sweep_step_counter % 20 == 0 or self.sweep_step_counter == 1:
                self.ui.logTextEdit.append(
                    f'Sweep event {self.sweep_step_counter}, '
                    f'cap={step_cap:.2f} mm, '
                    f'GOTO={np.round(target_state, 2)}'
                )
        self._set_experiment_status(
            f'Sweep acquisition: sent={self.sweep_step_counter}/'
            f'{self.gpr_sweep_event_count} commands, '
            f'invalid={self.sweep_invalid_boundary_count}, '
            f'blocked cells={len(self.sweep_blocked_visibility_cells)}'
        )

    def _release_legacy_sweep_boundary_without_memory(self, measurement_valid, reason):
        """Close a completed fixed-trajectory transaction after a memory reset.

        CSV persistence and serial completion are independent of optical label
        validity.  Only an ordinary legacy sweep can continue from commanded
        coordinates alone; adaptive acquisition and explicit paper plans retain
        their stop-on-invalid-boundary behavior.
        """
        self._last_rejected_boundary_release_error = ''
        try:
            if (getattr(self, 'gpr_acquisition_strategy', '') != 'legacy'
                    or getattr(self, 'p1_sampler', None) is not None
                    or getattr(self, '_paper_event_plan_armed', False)
                    or int(getattr(self, 'sweep_boundary_counter', 0)) <= 0):
                raise ValueError('not_an_ordinary_legacy_boundary')
            rows = getattr(self, 'sweep_boundary_audit_rows', ())
            row = rows[-1] if rows else None
            if (not row or bool(int(row['MeasurementValid'])) != bool(measurement_valid)
                    or int(row['BoundaryIndex']) != int(self.sweep_boundary_counter)
                    or row['SessionId'] != self.sweep_session_id
                    or row.get('SampleMode') != 'command_event_done'
                    or row.get('EventRole') != 'sweep'
                    or bool(getattr(self, 'last_gpr_record_measurement_valid', None)) != bool(measurement_valid)):
                raise ValueError('missing_committed_boundary')
            if measurement_valid and (len(rows) < 2
                    or int(rows[-2]['MeasurementValid']) != 0
                    or int(rows[-2]['SegmentId']) == int(row['SegmentId'])):
                raise ValueError('not_the_first_valid_boundary_of_a_new_segment')
            controller = self.serial_controller
            token = getattr(self, '_settling_transaction', None)
            if token is None or len(token) != 3:
                raise ValueError('missing_settling_transaction')
            epoch, identifier, cancellation_token = token
            txn = controller.transactions.get(identifier)
            if (not controller.connected or controller.resync_required
                    or epoch != controller.connection_epoch
                    or cancellation_token != controller.cancellation_token
                    or controller.active_motion_id != identifier
                    or txn is None or txn.command_id != identifier
                    or txn.connection_epoch != epoch
                    or txn.cancellation_token != cancellation_token
                    or txn.kind != 'GOTO' or txn.state != 'done'
                    or txn.context.get('mode') != 'sweep' or txn.plan is None
                    or txn.plan.command_id != identifier
                    or txn.plan.connection_epoch != epoch
                    or txn.plan.payload != txn.payload):
                raise ValueError('unmatched_completed_sweep_transaction')
            done = float(txn.done_time)
            written = float(txn.written_time)
            record_time = float(row['BoundaryRecordMonoTime'])
            settle_end = float(row['SettleEndMonoTime'])
            if (not np.isfinite([written, done, record_time, settle_end]).all()
                    or written > done or done != float(self.sweep_command_done_monotonic)
                    or done != float(row['CommandDoneMonoTime'])
                    or settle_end < done + float(self.gpr_sweep_settle_ms) / 1000. - 1e-9
                    or record_time < settle_end):
                raise ValueError('unmatched_completed_boundary_times')
            target = np.asarray(txn.plan.serialized_target, dtype=float).reshape(4)
            recorded_target = np.array([row[k] for k in ('X1', 'Y1', 'X2', 'Y2')], dtype=float)
            if (not np.array_equal(target, np.asarray(self.current_axis_state, dtype=float).reshape(4))
                    or not np.array_equal(target, recorded_target)):
                raise ValueError('unmatched_completed_boundary_target')
            # Never commit a rejected measurement to physical event memory.
            self._reset_physical_memory('legacy_sweep_boundary_without_memory')
            self.p2_memory.reset(record_time)
            self.p2_query_monotonic = record_time
            controller.accept_boundary(identifier)
            self._settling_transaction = None
            # "accepted" closes the serial sampling transaction only.  The
            # explicit fields distinguish this from a qualified optical label.
            self._serial_audit('Boundary', command_id=identifier,
                               connection_epoch=epoch, host_mono_time=time.monotonic(),
                               accepted=True, measurement_valid=bool(measurement_valid),
                               physical_memory_committed=False,
                               continuation_policy='fixed_legacy_trajectory',
                               invalid_reason='' if measurement_valid else str(reason),
                               memory_reset_reason=str(reason))
            return True
        except (AttributeError, KeyError, TypeError, ValueError, IndexError, OSError, RuntimeError) as exc:
            self._last_rejected_boundary_release_error = str(exc)
            return False

    def _continue_legacy_sweep_without_initial_measurement(self, reason):
        """Start from confirmed command zero, never from an inferred optical pose."""
        try:
            rows = getattr(self, 'sweep_boundary_audit_rows', ())
            row = rows[-1] if rows else None
            if (not self._legacy_sweep_initial_origin_is_known()
                    or int(getattr(self, 'sweep_boundary_counter', -1)) != 0
                    or int(getattr(self, 'sweep_step_counter', -1)) != 0
                    or int(getattr(self, 'sweep_trajectory_cursor', -1)) != 0
                    or not row or len(rows) != 1
                    or int(row.get('BoundaryIndex', -1)) != 0
                    or int(row.get('MeasurementValid', 1)) != 0
                    or row.get('SessionId') != self.sweep_session_id
                    or row.get('SampleMode') != 'command_event_done'
                    or row.get('EventRole') != 'sweep'
                    or np.isfinite(float(row.get('CommandSendMonoTime', np.nan)))
                    or np.isfinite(float(row.get('CommandDoneMonoTime', np.nan)))):
                return False
            record_time = float(row['BoundaryRecordMonoTime'])
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            return False
        if not np.isfinite(record_time):
            return False
        # No GOTO exists for B0, so there is no serial transaction to release.
        self._reset_physical_memory('legacy_sweep_invalid_initial_boundary')
        self.p2_memory.reset(record_time)
        self.p2_query_monotonic = record_time
        self.sweep_last_valid_q_m = None
        self.sweep_invalid_boundary_count += 1
        self.sweep_consecutive_invalid_boundaries += 1
        self.sweep_segment_id += 1
        self._mark_current_gpr_visibility_region_blocked()
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                'B0 retained invalid; HOME-confirmed command zero starts the fixed '
                'trajectory. No optical pose or physical-memory label was fabricated.')
        self._dispatch_next_sweep_command()
        return True

    def _advance_sweep_after_recorded_boundary(
        self, measurement_valid, invalid_reason=''
    ):
        """Advance after one boundary row has been committed to the CSV."""
        if not getattr(self, 'sweep_active', False):
            return

        if (not measurement_valid
                and int(getattr(self, 'sweep_boundary_counter', -1)) == 0):
            continue_initial = getattr(
                self, '_continue_legacy_sweep_without_initial_measurement', None)
            if continue_initial is not None and continue_initial(invalid_reason):
                return

        can_continue = (
            getattr(self, 'gpr_acquisition_strategy', '') == 'legacy'
            and getattr(self, 'p1_sampler', None) is None
            and not getattr(self, '_paper_event_plan_armed', False)
            and int(getattr(self, 'sweep_boundary_counter', 0)) > 0
        )
        if not measurement_valid:
            released = (self._release_legacy_sweep_boundary_without_memory(False, invalid_reason)
                        if can_continue else False)
        else:
            released = True
            if (can_continue
                    and getattr(self.serial_controller, 'active_motion_id', None) is not None):
                # _update_p1p2_after_csv resets memory at a new segment, so the
                # first recovered label cannot commit a cross-segment motion.
                # Its completed serial transaction must nevertheless be closed.
                released = self._release_legacy_sweep_boundary_without_memory(
                    True, 'first_valid_boundary_after_segment_reset')
        if not released:
            # Adaptive choice needs a qualified state. An ordinary fixed
            # trajectory also stops if HOME/DONE/CSV identity is uncertain.
            self._mark_current_gpr_visibility_region_blocked()
            reason = ('invalid_boundary:' + str(invalid_reason) if not measurement_valid
                      else 'boundary_completion_failed')
            if can_continue:
                reason += '|boundary_release_failed:' + str(
                    getattr(self, '_last_rejected_boundary_release_error', ''))
            self._record_gpr_session_manifest('aborted', reason)
            self.sweep_active = False
            self.sweep_waiting_for_done = False
            self.send_serial_command('STOP')
            self._update_experiment_button_text()
            self._set_experiment_status('采集停止：量测边界不合格，保留失败行并要求重新准备。')
            return
        if measurement_valid:
            self.sweep_consecutive_invalid_boundaries = 0
        else:
            # Start a new continuity segment at the first unusable boundary.
            # When NDI becomes visible again, the trainer warms up inside this
            # segment and cannot bridge history across the dropout.
            if self.sweep_consecutive_invalid_boundaries == 0:
                self.sweep_segment_id += 1
            # The rejected transaction has now been safely released.  An old
            # qualified pose must not remain the motion reference across this
            # gap: otherwise stable recovery is compared with cumulative drift
            # from a previous segment instead of its next adjacent boundary.
            # Keep the last command for visibility diagnostics; with no pose
            # reference it cannot qualify a motion.  The next independently
            # valid row establishes both references, without a cross-gap label.
            self.sweep_last_valid_q_m = None
            self.sweep_invalid_boundary_count += 1
            self.sweep_consecutive_invalid_boundaries += 1
            reason = str(invalid_reason or 'invalid_boundary')
            if (
                hasattr(self.ui, 'logTextEdit')
                and (
                    self.sweep_invalid_boundary_count == 1
                    or self.sweep_invalid_boundary_count % 20 == 0
                )
            ):
                self.ui.logTextEdit.append(
                    f'Sweep boundary {self.sweep_boundary_counter} recorded '
                    f'invalid: {reason}; invalid total='
                    f'{self.sweep_invalid_boundary_count}, consecutive='
                    f'{self.sweep_consecutive_invalid_boundaries}; '
                    'motion continues with the next planned command.'
                )
            # NDI quality affects row validity only. It never truncates the
            # planned sweep; unusable rows are excluded by the trainer later.

        # An invalid boundary is an audit row, never a reason to stop moving.
        # The probe loss is pose-dependent (measured on a recorded session:
        # 0.4% below 20 deg of tool-line tilt, 8% at 30 deg, 26% at 40-50 deg),
        # so waiting at the blind pose - or driving back to the last visible
        # pose - cannot restore visibility; only leaving the pose can.  The
        # commanded trajectory therefore continues unchanged: the cell is kept
        # as a diagnostic and the lost sample stays MeasurementValid=0 for the
        # trainer to exclude.
        if not measurement_valid:
            self._mark_current_gpr_visibility_region_blocked()
        if self.sweep_trajectory_cursor >= self.gpr_sweep_event_count:
            self._complete_gpr_sweep()
            return
        self._dispatch_next_sweep_command()

    def _sweep_measurement_wait_is_host_stall(self, invalid_reason):
        """True while only the host-side frame publishing is stalled.

        The tracker callback runs as a GUI-thread timer, so a busy GUI stops
        publishing frames for a while even though the probe is still tracked.
        In that case the boundary is not occluded, it is simply late: keep
        waiting until the hard deadline instead of pausing the sweep.
        """
        host_stall_reasons = {
            'stale_ndi_frame',
            'frame_not_newer_than_done_frame',
            'frame_received_before_settle_end',
            'repeated_boundary_frame',
        }
        if str(invalid_reason) not in host_stall_reasons:
            return False
        if int(getattr(self, 'missing_detection_counter', 0)) != 0:
            return False
        hard = float(getattr(
            self, 'sweep_measurement_hard_deadline_monotonic', np.nan
        ))
        return bool(np.isfinite(hard) and time.monotonic() <= hard)

    def _try_finalize_sweep_boundary(self):
        """Wait asynchronously for the first NDI frame after settling."""
        if not getattr(self, 'sweep_active', False):
            return
        if not getattr(self, 'sweep_waiting_for_done', False):
            return

        measurement_valid, invalid_reason = self._gpr_boundary_measurement_status(
            minimum_receive_monotonic=self.sweep_settle_end_monotonic,
            minimum_frame_id=self.sweep_frame_id_at_done,
        )
        if measurement_valid:
            self.sweep_waiting_for_done = False
            self.execute_next_sweep_step()
            return

        deadline = getattr(self, 'sweep_measurement_deadline_monotonic', np.nan)
        if np.isfinite(deadline) and time.monotonic() <= float(deadline):
            qt.QTimer.singleShot(
                int(self.gpr_boundary_poll_interval_ms),
                self._try_finalize_sweep_boundary,
            )
            return
        if self._sweep_measurement_wait_is_host_stall(invalid_reason):
            # Only the publishing stream stalled (probe still tracked), so keep
            # waiting for a post-settle frame instead of skipping a boundary and
            # pausing the sweep.
            qt.QTimer.singleShot(
                int(self.gpr_boundary_poll_interval_ms),
                self._try_finalize_sweep_boundary,
            )
            return

        self.sweep_waiting_for_done = False
        skip_reason = invalid_reason or 'post_settle_frame_timeout'
        recorded = self.record_gpr_data_point(
            sample_index=self.sweep_boundary_counter,
            command_send_time=self.sweep_command_send_time,
            command_send_monotonic=self.sweep_command_send_monotonic,
            command_done_time=self.sweep_command_done_time,
            command_done_monotonic=self.sweep_command_done_monotonic,
            settle_end_monotonic=self.sweep_settle_end_monotonic,
            frame_id_at_done=self.sweep_frame_id_at_done,
            measurement_valid=False,
            invalid_reason=skip_reason,
        )
        if not recorded:
            write_error = getattr(self, 'last_gpr_csv_write_error', '')
            self._record_gpr_session_manifest('aborted', 'csv_write_failed')
            self.sweep_active = False
            self.is_motor_moving = False
            self._update_experiment_button_text()
            self._set_experiment_status(
                'Sweep aborted: CSV write failed'
                + (f' ({write_error})' if write_error else '')
            )
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    '扫频采集中止：边界 CSV 写入失败。'
                    + (f'\n{write_error}' if write_error else '')
                )
            return
        self._advance_sweep_after_recorded_boundary(False, skip_reason)
        return

    def _check_sweep_command_timeout(self, command_id):
        """Compatibility entry point; epoch/host-ID transaction owns timeout."""
        token = getattr(self, '_motion_transaction_tokens', {}).get('sweep')
        if token is not None:
            self._check_serial_transaction_timeout(*token)

    def execute_next_sweep_step(self):
        if not getattr(self, 'sweep_active', False): return
        if self.sweep_waiting_for_done: return

        # Row i is the settled boundary state after command i-1 completed.
        current_frame_id = int(getattr(self, 'latest_ndi_frame_id', -1))
        minimum_receive = (
            self.sweep_settle_end_monotonic
            if self.sweep_boundary_counter > 0 else None
        )
        minimum_frame_id = (
            self.sweep_frame_id_at_done
            if self.sweep_boundary_counter > 0 else None
        )
        measurement_valid, invalid_reason = self._gpr_boundary_measurement_status(
            minimum_receive_monotonic=minimum_receive,
            minimum_frame_id=minimum_frame_id,
        )
        averaged_world_to_tip = None
        averaging_metadata = {}
        if measurement_valid and self.sweep_boundary_counter > 0:
            (
                averaged_world_to_tip,
                averaging_metadata,
                averaging_reason,
            ) = self._collect_averaged_gpr_boundary_transform()
            if averaging_reason == 'pending_boundary_average':
                token=self.run_lifecycle.token
                qt.QTimer.singleShot(max(1,int(self.gpr_boundary_poll_interval_ms)),
                    lambda: self.execute_next_sweep_step() if self.sweep_active and self.run_lifecycle.token==token else None)
                return
            if averaged_world_to_tip is None:
                measurement_valid = False
                invalid_reason = (
                    averaging_reason or 'ndi_boundary_average_failed'
                )
            else:
                current_frame_id = int(averaging_metadata.get(
                    'end_frame_id',
                    getattr(self, 'latest_ndi_frame_id', current_frame_id),
                ))
                if averaging_reason:
                    # A stability failure rejects the row for training, but the
                    # averaged pose is still written for offline inspection.
                    measurement_valid = False
                    invalid_reason = averaging_reason
        if not measurement_valid and averaged_world_to_tip is None:
            # Optical loss can reject B0 after startup checks. Only an ordinary
            # fixed trajectory with a confirmed HOME origin may then continue.
            if (self.sweep_boundary_counter > 0
                    or self._ordinary_legacy_sweep_collection()):
                recorded = self.record_gpr_data_point(
                    sample_index=self.sweep_boundary_counter,
                    command_send_time=self.sweep_command_send_time,
                    command_send_monotonic=self.sweep_command_send_monotonic,
                    command_done_time=self.sweep_command_done_time,
                    command_done_monotonic=self.sweep_command_done_monotonic,
                    settle_end_monotonic=self.sweep_settle_end_monotonic,
                    frame_id_at_done=self.sweep_frame_id_at_done,
                    measurement_valid=False,
                    invalid_reason=invalid_reason or 'invalid_boundary',
                    averaging_metadata=averaging_metadata,
                )
                if not recorded:
                    self._record_gpr_session_manifest(
                        'aborted', 'csv_write_failed'
                    )
                    self.sweep_active = False
                    self._update_experiment_button_text()
                    self._set_experiment_status(
                        'Sweep aborted: CSV write failed'
                    )
                    return
                self._advance_sweep_after_recorded_boundary(
                    False, invalid_reason or 'invalid_boundary'
                )
                return
            self._record_gpr_session_manifest('aborted', invalid_reason)
            self.sweep_active = False
            self._update_experiment_button_text()
            self._set_experiment_status(
                f'扫频采集中止：{invalid_reason}'
            )
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    f"扫频采集中止：边界数据写入前检查失败（{invalid_reason}）。"
                )
            return

        recorded = self.record_gpr_data_point(
            sample_index=self.sweep_boundary_counter,
            command_send_time=self.sweep_command_send_time,
            command_send_monotonic=self.sweep_command_send_monotonic,
            command_done_time=self.sweep_command_done_time,
            command_done_monotonic=self.sweep_command_done_monotonic,
            settle_end_monotonic=self.sweep_settle_end_monotonic,
            frame_id_at_done=self.sweep_frame_id_at_done,
            measurement_valid=measurement_valid,
            invalid_reason=invalid_reason,
            world_to_tip_override=averaged_world_to_tip,
            averaging_metadata=averaging_metadata,
        )
        boundary_valid = bool(self.last_gpr_record_measurement_valid)
        if recorded and boundary_valid:
            self.last_gpr_recorded_frame_id = current_frame_id
            self.sweep_last_valid_command_state = np.asarray(
                self.current_axis_state, dtype=float
            ).reshape(4).copy()
        if not recorded:
            write_error = getattr(self, 'last_gpr_csv_write_error', '')
            self._record_gpr_session_manifest('aborted', 'csv_write_failed')
            self.sweep_active = False
            self._update_experiment_button_text()
            self._set_experiment_status(
                '扫频采集中止：CSV 写入失败'
                + (f' ({write_error})' if write_error else '')
            )
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    '扫频采集中止：边界 CSV 写入失败。'
                    + (f'\n{write_error}' if write_error else '')
                )
            return
        self._advance_sweep_after_recorded_boundary(
            boundary_valid,
            getattr(self, 'last_gpr_record_invalid_reason', '')
            or invalid_reason or 'invalid_boundary',
        )
        return

    # def run_control_loop(self):
    #     if not self.control_active: return
    #     world_to_tip = self.get_averaged_world_to_tip_transform(samples=20, delay_ms=5)
    #     if world_to_tip is None: return
    #
    #     pos_act = np.array([world_to_tip.GetElement(i, 3) for i in range(3)])
    #     dir_act = np.array([world_to_tip.GetElement(i, 2) for i in range(3)])
    #     if np.linalg.norm(dir_act) > 1e-6: dir_act /= np.linalg.norm(dir_act)
    #
    #     pos_err = self.target_pose_world['pos'] - pos_act
    #     dir_err = self.target_pose_world['dir'] - dir_act
    #     error_vec = np.concatenate([pos_err, dir_err])
    #
    #     pos_err_mag = np.linalg.norm(pos_err)
    #     ang_err_mag = self.calculate_angle_between_vectors(self.target_pose_world['dir'], dir_act)
    #
    #     if pos_err_mag < self.control_tolerance_pos and ang_err_mag < self.control_tolerance_ang: return
    #
    #     J = self.compute_jacobian(self.current_axis_state)
    #
    #     try:
    #         JT = J.T
    #         JJT = JT @ J
    #         damping = np.eye(4) * self.damping_factor
    #         J_inv = np.linalg.inv(JJT + damping) @ JT
    #         delta_x = J_inv @ error_vec
    #     except np.linalg.LinAlgError:
    #         print("Jacobian Singularity")
    #         return
    #
    #     delta_x = delta_x * self.control_gain
    #     max_step = np.max(np.abs(delta_x))
    #     if max_step > self.control_max_step:
    #         scale = self.control_max_step / max_step
    #         delta_x *= scale
    #
    #     new_state = self.current_axis_state + delta_x
    #     new_state = np.clip(new_state, -20, 20)
    #
    #     self.current_axis_state = new_state
    #     self.send_goto_command(new_state)

    def _intersect_skull(self, ray_start_world, ray_dir_world):

        head_node = slicer.mrmlScene.GetFirstNodeByName("Head")
        if not head_node or not head_node.GetPolyData():
            return None, None
        polydata = head_node.GetPolyData()
        locator_key = (head_node.GetID(), polydata.GetMTime(), polydata.GetNumberOfPoints(), polydata.GetNumberOfCells())
        if getattr(self, '_head_locator_key', None) != locator_key:
            self.bspTree = None
        if not hasattr(self, 'bspTree') or self.bspTree is None:
            head_node = slicer.mrmlScene.GetFirstNodeByName("Head")
            if head_node and head_node.GetPolyData():
                self.bspTree = vtk.vtkModifiedBSPTree()
                self.bspTree.SetDataSet(head_node.GetPolyData())
                self.bspTree.BuildLocator()
                self._head_locator_key = locator_key
            else:
                return None, None  # Hit_Pos, Hit_Normal

        # --- 坐标转换 (World -> RAS) ---
        mat_world_to_ras = self.get_world_to_ras_matrix()

        # 转换起点
        start_ras_h = mat_world_to_ras.MultiplyPoint([*ray_start_world, 1.0])
        start_ras = np.array(start_ras_h[:3])

        # 转换方向 (仅旋转，忽略平移)
        # 方法：转换 (Start + Dir) 然后减去 Start_RAS
        ray_end_world = ray_start_world + ray_dir_world
        end_ras_h = mat_world_to_ras.MultiplyPoint([*ray_end_world, 1.0])
        end_ras = np.array(end_ras_h[:3])

        dir_ras = end_ras - start_ras
        if np.linalg.norm(dir_ras) > 1e-6:
            dir_ras /= np.linalg.norm(dir_ras)

        if not np.all(np.isfinite(start_ras)) or not np.all(np.isfinite(dir_ras)) or np.linalg.norm(dir_ras) < 1e-9:
            return None, None
        # --- RAS 空间求交 ---
        ray_len = 500.0
        check_end_ras = start_ras + dir_ras * ray_len

        # The locator uses Head's local polydata.  Transform the RAS ray into
        # model-local coordinates so intersections remain correct while the
        # head.rom-driven parent transform moves the skull.
        head_local_to_ras = np.eye(4)
        parent_transform = head_node.GetParentTransformNode()
        if parent_transform:
            parent_matrix = vtk.vtkMatrix4x4()
            linear = parent_transform.GetMatrixTransformToWorld(parent_matrix)
            if linear is not None and not bool(linear):
                return None, None
            head_local_to_ras = self.vtk_to_numpy(parent_matrix)
            if (not np.all(np.isfinite(head_local_to_ras))
                    or not np.allclose(head_local_to_ras[3], [0, 0, 0, 1], atol=1e-8)):
                return None, None
        try:
            ras_to_head_local = np.linalg.inv(head_local_to_ras)
        except np.linalg.LinAlgError:
            return None, None
        start_local = (ras_to_head_local @ np.r_[start_ras, 1.0])[:3]
        end_local = (ras_to_head_local @ np.r_[check_end_ras, 1.0])[:3]

        tol = 0.001
        t = vtk.mutable(0.0)
        x = [0.0, 0.0, 0.0]
        pcoords = [0.0, 0.0, 0.0]
        subId = vtk.mutable(0)

        hit = self.bspTree.IntersectWithLine(
            start_local, end_local, tol, t, x, pcoords, subId
        )

        if hit:
            # 返回 RAS 坐标系的交点 和 转换后的 RAS 方向
            hit_ras = (head_local_to_ras @ np.r_[np.asarray(x), 1.0])[:3]
            return hit_ras, dir_ras
        else:
            return None, None

    def _get_theoretical_ray(self, axis_state):

        T_Platform = self.forward_kinematics_upper(axis_state)
        ray_start = T_Platform[:3, 3]
        ray_dir = -1.0 * T_Platform[:3, 2] # -Z
        if np.linalg.norm(ray_dir) > 1e-6:
            ray_dir /= np.linalg.norm(ray_dir)
        return ray_start, ray_dir

    def get_world_to_ras_matrix(self):

        # 1. Reference -> RAS
        mat_raw_to_ras = vtk.vtkMatrix4x4()
        ref_node = slicer.util.getNode('ReferenceToRas')
        if ref_node:
            ref_node.GetMatrixTransformToParent(mat_raw_to_ras)
        else:
            mat_raw_to_ras.Identity()

        # 2. Reference -> World (NDI)
        # self.T_Ref_to_W 通常在初始化时定义
        mat_raw_to_world = getattr(self, 'T_Ref_to_W', vtk.vtkMatrix4x4())

        # 3. World -> Reference
        mat_world_to_raw = vtk.vtkMatrix4x4()
        mat_world_to_raw.DeepCopy(mat_raw_to_world)
        mat_world_to_raw.Invert()

        # 4. World -> RAS = (Reference->RAS) * (World->Reference)
        mat_world_to_ras = vtk.vtkMatrix4x4()
        vtk.vtkMatrix4x4.Multiply4x4(mat_raw_to_ras, mat_world_to_raw, mat_world_to_ras)

        return mat_world_to_ras

    def _blend_unit_vector(self, prev_vec, new_vec, alpha):
        """对单位方向向量做指数平滑，并处理反向等价解。"""
        new_vec = np.asarray(new_vec, dtype=float)
        new_norm = np.linalg.norm(new_vec)
        if new_norm < 1e-6:
            return prev_vec
        new_vec = new_vec / new_norm

        if prev_vec is None:
            return new_vec.copy()

        prev_vec = np.asarray(prev_vec, dtype=float)
        prev_norm = np.linalg.norm(prev_vec)
        if prev_norm < 1e-6:
            return new_vec.copy()
        prev_vec = prev_vec / prev_norm

        if np.dot(prev_vec, new_vec) < 0:
            new_vec = -new_vec

        blended = prev_vec * (1.0 - alpha) + new_vec * alpha
        blended_norm = np.linalg.norm(blended)
        if blended_norm < 1e-6:
            return prev_vec.copy()
        return blended / blended_norm

    def _angle_between_unit_vectors_deg(self, vec_a, vec_b):
        vec_a = np.asarray(vec_a, dtype=float)
        vec_b = np.asarray(vec_b, dtype=float)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a < 1e-6 or norm_b < 1e-6:
            return 180.0
        vec_a = vec_a / norm_a
        vec_b = vec_b / norm_b
        dot_value = np.clip(np.dot(vec_a, vec_b), -1.0, 1.0)
        return float(np.degrees(np.arccos(dot_value)))

    def _stabilize_ray_measurement(self, prev_start_world, prev_dir_world, new_start_world, new_dir_world):
        """探针静止时冻结小幅抖动，避免虚拟直线和交点随测量噪声晃动。"""
        new_start_world = np.asarray(new_start_world, dtype=float)
        new_dir_world = np.asarray(new_dir_world, dtype=float)
        new_dir_norm = np.linalg.norm(new_dir_world)
        if new_dir_norm < 1e-6:
            return prev_start_world, prev_dir_world
        new_dir_world = new_dir_world / new_dir_norm

        if prev_start_world is None or prev_dir_world is None:
            return new_start_world.copy(), new_dir_world.copy()

        prev_start_world = np.asarray(prev_start_world, dtype=float)
        prev_dir_world = np.asarray(prev_dir_world, dtype=float)
        prev_dir_norm = np.linalg.norm(prev_dir_world)
        if prev_dir_norm < 1e-6:
            return new_start_world.copy(), new_dir_world.copy()
        prev_dir_world = prev_dir_world / prev_dir_norm

        if np.dot(prev_dir_world, new_dir_world) < 0:
            new_dir_world = -new_dir_world

        pos_delta = float(np.linalg.norm(new_start_world - prev_start_world))
        ang_delta_deg = self._angle_between_unit_vectors_deg(prev_dir_world, new_dir_world)

        if (
            pos_delta <= self.probe_jitter_pos_deadband_mm and
            ang_delta_deg <= self.probe_jitter_ang_deadband_deg
        ):
            return prev_start_world.copy(), prev_dir_world.copy()

        return new_start_world.copy(), new_dir_world.copy()

    def _reset_ray_stability_state(self):
        self.display_ray_stable_start_world = None
        self.display_ray_stable_dir_world = None
        self.control_ray_stable_start_world = None
        self.control_ray_stable_dir_world = None
        self.smoothed_pos = None
        self.smoothed_dir = None
        self.coordinate_display_latest_raw_pos_world = None
        self.coordinate_display_latest_line_start_world = None
        self.coordinate_display_latest_line_direction_world = None
        self.coordinate_display_latest_line_start_ras = None
        self.coordinate_display_latest_line_end_ras = None
        self.coordinate_display_virtual_line_valid = False

    def _smooth_control_command(self, delta_q_cmd, control_err_mag):
        delta_q_cmd = np.asarray(delta_q_cmd, dtype=float)
        if self.prev_delta_q_cmd_smoothed is None:
            self.prev_delta_q_cmd_smoothed = delta_q_cmd.copy()
            return delta_q_cmd

        if control_err_mag >= self.control_command_near_error:
            alpha = self.control_command_alpha_far
        else:
            ratio = control_err_mag / max(self.control_command_near_error, 1e-6)
            alpha = self.control_command_alpha_near + ratio * (
                self.control_command_alpha_far - self.control_command_alpha_near
            )

        smoothed = self.prev_delta_q_cmd_smoothed * (1.0 - alpha) + delta_q_cmd * alpha

        if control_err_mag < self.control_command_near_error:
            reversal_metric = float(np.dot(self.prev_delta_q_cmd_smoothed, delta_q_cmd))
            if reversal_metric < 0.0:
                smoothed *= self.control_reversal_damping

        self.prev_delta_q_cmd_smoothed = smoothed.copy()
        return smoothed

    def _reset_control_measurement_filter(self):
        self.control_hit_pos_filtered = None
        self.control_ray_dir_filtered_ras = None

    _transform_residual_model_features = staticmethod(EventLearning._transform_residual_model_features)

    _predict_portable_residual_estimator = staticmethod(EventLearning._predict_portable_residual_estimator)

    _predict_multioutput_gp = EventLearning._predict_multioutput_gp

    def _event_model_history_ready(self):
        """Return whether the loaded artifact has enough causal runtime history."""
        if self.gpr_prev_q_m is None:
            return False
        if int(getattr(self, 'gpr_model_format_version', 8)) >= 10:
            memory = getattr(self, 'p2_memory', None)
            if (memory is None or memory.commits < 2
                    or getattr(self, 'p2_pending_motion', None) is not None):
                return False
        if int(getattr(self, 'gpr_model_format_version', 8)) >= 9:
            return self.gpr_prev_prev_q_m is not None
        return True

    def _event_feature_vector(
        self,
        q_m_current,
        candidate_command,
        command_state=None,
        q_m_previous=None,
        q_m_previous_previous=None,
        previous_command=None,
        previous_previous_command=None,
    ):
        """Build the exact v8/v9 causal feature contract used by training."""
        q_m_current = np.asarray(q_m_current, dtype=float).reshape(4)
        candidate = np.asarray(candidate_command, dtype=float).reshape(4)
        q_previous = (
            self.gpr_prev_q_m if q_m_previous is None else q_m_previous
        )
        if q_previous is None:
            raise ValueError('event model is missing q_m_im1 history')
        q_previous = np.asarray(q_previous, dtype=float).reshape(4)
        u_previous = (
            self.prev_delta_q_cmd
            if previous_command is None else previous_command
        )
        u_previous = np.asarray(u_previous, dtype=float).reshape(4)
        version = int(getattr(self, 'gpr_model_format_version', 8))
        if version == 8:
            return np.concatenate([
                q_m_current, q_previous, candidate, u_previous
            ])
        if version not in (9, 10):
            raise ValueError(f'unsupported event GPR format v{version}')

        q_previous_previous = (
            self.gpr_prev_prev_q_m
            if q_m_previous_previous is None else q_m_previous_previous
        )
        if q_previous_previous is None or command_state is None:
            raise ValueError('format-v9 event model is missing two-step history')
        q_previous_previous = np.asarray(
            q_previous_previous, dtype=float
        ).reshape(4)
        u_previous_previous = (
            self.prev_prev_delta_q_cmd
            if previous_previous_command is None
            else previous_previous_command
        )
        u_previous_previous = np.asarray(
            u_previous_previous, dtype=float
        ).reshape(4)
        command_state = np.asarray(command_state, dtype=float).reshape(4)
        eps = float(max(self.gpr_reversal_command_epsilon, 0.0))
        reversal = (
            (np.abs(candidate) > eps)
            & (np.abs(u_previous) > eps)
            & (candidate * u_previous < 0.0)
        ).astype(float)
        tracking_error = command_state - q_m_current
        if version == 10:
            now, settle = self._p2_query_context()
            return p2_causal_features(
                [q_m_current, q_previous, q_previous_previous],
                [u_previous, u_previous_previous], command_state, candidate,
                self.p2_memory, now, settle,
                self.gpr_speed_setting, self.gpr_acceleration_setting)
        return np.concatenate([
            q_m_current,
            q_previous,
            q_previous_previous,
            candidate,
            u_previous,
            u_previous_previous,
            tracking_error,
            reversal,
        ])

    def _predict_raw_event_residual(
        self, q_m_current, candidate_command, command_state=None
    ):
        """Return the event model's uncorrected residual prediction."""
        if (
            not self.is_gpr_trained
            or self.gpr_model is None
            or self.gpr_scaler is None
            or not self._event_model_history_ready()
        ):
            missing_var = max(self.gpr_ff_uncertainty_ref, 1e-3) ** 2
            return np.zeros(4), np.full(4, missing_var)
        features = self._event_feature_vector(
            q_m_current,
            candidate_command,
            command_state=command_state,
        )
        return self._predict_multioutput_gp(
            self.gpr_model, self.gpr_scaler, features
        )

    def _predict_event_residual(
        self, q_m_current, candidate_command, command_state=None
    ):
        """Predict the physically usable, zero-command-referenced residual.

        The learned GP is not analytically constrained to return exactly zero
        for a zero command.  That small learned offset became a persistent
        disturbance in UKF+GPR near the target.  Evaluate the same history and
        command state at u=0 and subtract that local baseline.  This enforces
        d_eff(q, 0)=0 without changing the saved model.  The two marginal
        variances are added conservatively because their covariance is not
        available from the serialized multi-output estimator.
        """
        candidate = np.asarray(candidate_command, dtype=float).reshape(4)
        missing_var = max(self.gpr_ff_uncertainty_ref, 1e-3) ** 2
        if np.max(np.abs(candidate)) > (
            float(self.gpr_training_max_increment) + 1e-9
        ):
            return np.zeros(4), np.full(4, missing_var)
        raw_mean, raw_var = self._predict_raw_event_residual(
            q_m_current, candidate, command_state=command_state
        )
        if (
            not bool(getattr(self, 'ukf_gpr_zero_bias_enabled', True))
            or not self._event_model_history_ready()
        ):
            return raw_mean, raw_var
        zero_mean, zero_var = self._predict_raw_event_residual(
            q_m_current, np.zeros(4), command_state=command_state
        )
        return (
            np.asarray(raw_mean, dtype=float) - np.asarray(zero_mean, dtype=float),
            np.maximum(np.asarray(raw_var, dtype=float), 0.0)
            + np.maximum(np.asarray(zero_var, dtype=float), 0.0),
        )

    def _command_reversal_mask(self, candidate_command):
        """Return channels whose candidate command reverses the previous command."""
        candidate = np.asarray(candidate_command, dtype=float).reshape(4)
        previous = np.asarray(self.prev_delta_q_cmd, dtype=float).reshape(4)
        eps = float(max(self.gpr_reversal_command_epsilon, 0.0))
        return (np.abs(candidate) > eps) & (np.abs(previous) > eps) & (candidate * previous < 0.0)

    def _preview_smoothed_command(self, command, control_err_mag):
        """Smooth the feedback-only command without retaining old feedforward."""
        command = np.asarray(command, dtype=float)
        if self.prev_feedback_command_smoothed is None:
            return command.copy()
        if control_err_mag >= self.control_command_near_error:
            alpha = self.control_command_alpha_far
        else:
            ratio = control_err_mag / max(self.control_command_near_error, 1e-6)
            alpha = self.control_command_alpha_near + ratio * (
                self.control_command_alpha_far - self.control_command_alpha_near
            )
        return self.prev_feedback_command_smoothed * (1.0 - alpha) + command * alpha

    def _project_command_increment(self, command, command_state):
        """Project an increment onto step and absolute joint box constraints."""
        command = np.asarray(command, dtype=float).reshape(4)
        command_state = np.asarray(command_state, dtype=float).reshape(4)
        travel = float(getattr(self, "control_travel_limit_mm", 10.0))
        lower = np.maximum(-self.control_max_step, -travel - command_state)
        upper = np.minimum(self.control_max_step, travel - command_state)
        return np.clip(command, lower, upper)

    def _solve_event_command_legacy(
        self,
        nominal_command,
        q_m_latest,
        command_state,
        q_reference,
        state_cov_current,
        combined_err,
        mode,
    ):
        """Historical unconstrained solver retained only for reproducibility.

        New feedback trials use ``_solve_event_command`` below.  Keeping this
        implementation under an explicit legacy name makes old experiment
        traces explainable without allowing its nonzero near-target GPR floor
        to affect current hardware commands.
        """
        nominal_command = self._project_command_increment(nominal_command, command_state)
        if (
            not getattr(self, 'control_use_gpr', True)
            or not self.is_gpr_trained
            or self.gpr_model is None
            or self.gpr_scaler is None
            or not self._event_model_history_ready()
        ):
            return nominal_command, {
                'converged': True,
                'iterations': 0,
                'fallback': 'no_event_model',
                'confidence': 0.0,
                'reversal_channels': int(np.count_nonzero(
                    self._command_reversal_mask(nominal_command)
                )),
            }

        state_cov_current = np.asarray(state_cov_current, dtype=float).reshape(4, 4)
        state_cov_current = (state_cov_current + state_cov_current.T) / 2.0

        def evaluate(candidate):
            candidate = np.asarray(candidate, dtype=float).reshape(4)
            residual_mean, residual_var = self._predict_raw_event_residual(
                q_m_latest, candidate, command_state=command_state
            )
            if (
                not np.all(np.isfinite(residual_mean))
                or not np.all(np.isfinite(residual_var))
            ):
                raise ValueError("命令事件 GPR 返回非有限预测")
            residual_var = np.maximum(residual_var, 0.0)
            residual_cov = np.diag(residual_var)
            residual_cov = (residual_cov + residual_cov.T) / 2.0
            state_cov_next = state_cov_current + residual_cov
            state_cov_next = (state_cov_next + state_cov_next.T) / 2.0
            uncertainty = math.sqrt(max(float(np.trace(residual_cov)) / 4.0, 0.0))
            confidence = 1.0 / (
                1.0 + (uncertainty / max(self.gpr_ff_uncertainty_ref, 1e-9)) ** 2
            )
            if mode == 'ukf':
                schedule = (
                    1.0 if combined_err > 2.0
                    else max(0.35, combined_err / 2.0)
                )
                residual_limit = 1.0
            else:
                schedule = (
                    0.0 if combined_err > 2.0
                    else self.lqr_ff_max * max(0.0, 1.0 - combined_err / 2.0)
                )
                residual_limit = self.lqr_disturbance_clip
            feedforward = schedule * confidence * np.clip(
                residual_mean, -residual_limit, residual_limit
            )
            return residual_mean, residual_cov, state_cov_next, confidence, feedforward

        candidate = nominal_command.copy()
        damping = float(np.clip(self.gpr_fixed_point_damping, 1e-3, 1.0))
        last_confidence = 0.0
        for iteration in range(1, self.gpr_fixed_point_max_iterations + 1):
            try:
                _, _, _, last_confidence, feedforward = evaluate(candidate)
            except (ValueError, FloatingPointError) as exc:
                print(f"命令事件 GPR 预测失败: {exc}")
                return nominal_command, {
                    'converged': False,
                    'iterations': iteration - 1,
                    'fallback': 'feedback_only',
                    'confidence': 0.0,
                    'reversal_channels': int(np.count_nonzero(
                        self._command_reversal_mask(candidate)
                    )),
                }
            mapped = self._project_command_increment(
                nominal_command + feedforward, command_state
            )
            candidate_next = self._project_command_increment(
                (1.0 - damping) * candidate + damping * mapped,
                command_state,
            )
            if np.max(np.abs(candidate_next - candidate)) <= self.gpr_fixed_point_tolerance:
                return candidate_next, {
                    'converged': True,
                    'iterations': iteration,
                    'fallback': None,
                    'confidence': last_confidence,
                    'reversal_channels': int(np.count_nonzero(
                        self._command_reversal_mask(candidate_next)
                    )),
                }
            candidate = candidate_next

        travel = float(getattr(self, "control_travel_limit_mm", 10.0))
        lower = np.maximum(-self.control_max_step, -travel - command_state)
        upper = np.minimum(self.control_max_step, travel - command_state)

        def objective(candidate_opt):
            try:
                residual_mean, _, state_cov_next, _, feedforward = evaluate(candidate_opt)
            except (ValueError, FloatingPointError):
                return 1e12
            q_base = (
                self.gpr_current_ukf_state
                if self.gpr_current_ukf_state is not None
                else q_m_latest
            )
            q_pred_next = q_base + candidate_opt - residual_mean
            tracking_cost = float(np.sum((q_reference - q_pred_next) ** 2))
            risk_cost = self.gpr_risk_weight * max(
                float(np.trace(state_cov_next)), 0.0
            )
            rate_cost = float(np.sum((candidate_opt - self.prev_delta_q_cmd) ** 2))
            fixed_point_target = self._project_command_increment(
                nominal_command + feedforward, command_state
            )
            consistency_cost = float(np.sum((candidate_opt - fixed_point_target) ** 2))
            return tracking_cost + risk_cost + consistency_cost + 0.05 * rate_cost

        try:
            result = minimize(
                objective,
                candidate,
                method='L-BFGS-B',
                bounds=list(zip(lower, upper)),
                options={'maxiter': 40, 'ftol': 1e-8},
            )
            if result.success and np.all(np.isfinite(result.x)):
                solved = self._project_command_increment(result.x, command_state)
                _, _, _, last_confidence, _ = evaluate(solved)
                return solved, {
                    'converged': False,
                    'iterations': self.gpr_fixed_point_max_iterations,
                    'fallback': 'bounded_optimization',
                    'confidence': last_confidence,
                    'reversal_channels': int(np.count_nonzero(
                        self._command_reversal_mask(solved)
                    )),
                }
        except Exception as exc:
            print(f"命令事件优化失败: {exc}")

        return nominal_command, {
            'converged': False,
            'iterations': self.gpr_fixed_point_max_iterations,
            'fallback': 'feedback_only',
            'confidence': 0.0,
            'reversal_channels': int(np.count_nonzero(
                self._command_reversal_mask(nominal_command)
            )),
        }

    def _solve_event_command(
        self,
        nominal_command,
        q_m_latest,
        command_state,
        q_reference,
        state_cov_current,
        combined_err,
        mode,
    ):
        """Apply a zero-biased, domain-gated GPR trust-region correction.

        The GP predicts event residual ``d`` in ``q_next=q+u-d``.  Therefore a
        trustworthy residual is added to the nominal feedback command.  Four
        constraints keep that feed-forward term identifiable and stable:

        1. subtract the prediction at u=0, enforcing the physical boundary
           d_eff(q, 0)=0 without retraining the serialized model;
        2. never query or apply the GP outside its <=0.5 mm/axis training box;
        3. for UKF, accept up to 100% of the confidence-weighted residual but
           limit its norm to 50% of the stabilizing nominal-command norm;
        4. never let the correction reverse an axis already requested by UKF.

        A single causal prediction is deliberate.  Iterating a large GP on its
        own corrected output can amplify local bias and block Slicer's NDI/UI
        callback.  LQR keeps its existing conservative error schedule, while
        sharing the zero-bias and training-domain protections.
        """
        profile = self._runtime_control_profile()
        nominal_command = self._project_command_increment(nominal_command, command_state)
        nominal_plan = self._plan_goto_command(
            np.asarray(command_state) + nominal_command,
            step_limit=self.control_max_step,
        )
        nominal_command = np.asarray(nominal_plan.increment, dtype=float)
        q_m_latest = np.asarray(q_m_latest, dtype=float).reshape(4)
        command_state = np.asarray(command_state, dtype=float).reshape(4)
        state_cov_current = np.asarray(
            state_cov_current, dtype=float
        ).reshape(4, 4)
        state_cov_current = (
            state_cov_current + state_cov_current.T
        ) / 2.0
        zero = np.zeros(4)

        def result_info(fallback, **updates):
            """Build one complete audit record for every solver exit path."""
            info = {
                'converged': fallback is None,
                'iterations': 0 if fallback else 1,
                'solver': 'quantized_single_pass_trust_region',
                'policy_version': str(self.gpr_control_policy_version),
                'fallback': fallback,
                'prediction_valid': False,
                'control_profile_digest': profile.digest,
                'confidence': 0.0,
                'schedule': 0.0,
                'within_training_domain': False,
                'outside_training_step': False,
                'raw_residual_mean': zero.copy(),
                'raw_residual_var': zero.copy(),
                'zero_residual_mean': zero.copy(),
                'residual_mean': zero.copy(),
                'residual_var': zero.copy(),
                'compensation_residual_mean': zero.copy(),
                'feedforward_requested': zero.copy(),
                'feedforward': zero.copy(),
                'residual_adoption_fraction': 0.0,
                'relative_authority': 0.0,
                'relative_authority_limit': float(
                    profile.max_relative_authority
                ),
                'prevented_axis_reversals': 0,
                'reversal_channels': int(np.count_nonzero(
                    self._command_reversal_mask(nominal_command)
                )),
                'training_increment_limit_mm': float(
                    profile.training_increment_limit
                ),
                'zero_bias_enabled': int(bool(
                    profile.zero_bias
                )),
            }
            info.update(updates)
            return info

        def finish(plan, info):
            audit = {key: value.tolist() if isinstance(value, np.ndarray) else value
                     for key, value in info.items()}
            plan = replace(plan, prediction_record=json.dumps(audit, sort_keys=True))
            info['command_plan'] = plan
            return np.asarray(plan.increment, dtype=float), info

        if not profile.uses_prediction:
            return finish(nominal_plan, result_info('learning_disabled'))

        training_limit = profile.training_increment_limit
        outside_training_domain = bool(
            np.max(np.abs(nominal_command)) > training_limit + 1e-9
        )
        if outside_training_domain:
            return finish(nominal_plan, result_info(
                'outside_training_increment',
                outside_training_step=True,
            ))

        nominal_prediction = self._predict_control_event(
            q_m_latest, nominal_command, command_state)
        if not nominal_prediction['prediction_valid']:
            return finish(nominal_plan, result_info(
                nominal_prediction['fallback'], **{
                    key: value for key, value in nominal_prediction.items()
                    if key != 'fallback'}))
        raw_mean = nominal_prediction['raw_residual_mean']
        raw_var = nominal_prediction['raw_residual_var']
        zero_mean = nominal_prediction['zero_residual_mean']
        zero_var = nominal_prediction['zero_residual_var']

        effective_mean = raw_mean - zero_mean
        # The serialized estimator does not expose cross-covariance between
        # the two queries, the marginal-variance sum is an engineering proxy, not a proven upper bound.
        effective_var = raw_var + zero_var
        uncertainty = math.sqrt(max(float(np.mean(effective_var)), 0.0))
        confidence = 1.0 / (
            1.0
            + (
                uncertainty / profile.uncertainty_ref
            ) ** 2
        )

        if mode == 'ukf':
            schedule = 1.0
            residual_limit = profile.residual_clip_mm
        else:
            schedule = (
                0.0 if combined_err > 2.0
                else profile.lqr_ff_max
                * max(0.0, 1.0 - float(combined_err) / 2.0)
            )
            residual_limit = profile.lqr_residual_clip_mm
        weight = confidence if profile.feedforward_confidence else profile.fixed_feedforward_weight
        requested = schedule * weight * np.clip(
            effective_mean, -residual_limit, residual_limit
        ) if profile.feedforward else zero.copy()

        feedforward = requested.copy()
        prevented_reversals = 0
        if mode == 'ukf':
            nominal_norm = float(np.linalg.norm(nominal_command))
            feedforward_norm = float(np.linalg.norm(feedforward))
            authority_limit = max(
                profile.max_relative_authority, 0.0
            ) * nominal_norm
            if feedforward_norm > authority_limit and feedforward_norm > 1e-12:
                feedforward *= authority_limit / feedforward_norm

            proposed = nominal_command + feedforward
            if profile.prevent_axis_reversal:
                eps = max(float(self.gpr_reversal_command_epsilon), 1e-9)
                reversal = (
                    (np.abs(nominal_command) > eps)
                    & (proposed * nominal_command < 0.0)
                )
                prevented_reversals = int(np.count_nonzero(reversal))
                proposed[reversal] = 0.0
        else:
            nominal_norm = float(np.linalg.norm(nominal_command))
            proposed = nominal_command + feedforward

        # The final candidate must remain inside both the hardware projection
        # and the GP's training box.  This guard also covers a same-direction
        # correction applied near the 0.5 mm boundary.
        corrected = self._project_command_increment(proposed, command_state)
        corrected = np.clip(corrected, -training_limit, training_limit)
        corrected = self._project_command_increment(corrected, command_state)
        corrected_plan = self._plan_goto_command(
            command_state + corrected,
            nominal_target=nominal_plan.serialized_target,
            step_limit=self.control_max_step,
            relative_bound=profile.max_relative_authority if mode == 'ukf' else None,
        )
        corrected = np.asarray(corrected_plan.increment, dtype=float)
        feedforward_applied = corrected - nominal_command
        applied_norm = float(np.linalg.norm(feedforward_applied))
        effective_norm = float(np.linalg.norm(effective_mean))
        relative_authority = (
            applied_norm / nominal_norm if nominal_norm > 1e-12 else 0.0
        )
        residual_adoption = (
            min(applied_norm / effective_norm, 1.0)
            if effective_norm > 1e-12 else 0.0
        )

        # The correction was deliberately computed from the nominal-command
        # query (one causal feed-forward step).  The UKF transition, however,
        # must describe the command that will actually be sent.  Query that
        # final command once and reuse the same zero baseline.  This is three
        # GP calls total (nominal, zero, final), still far below the former
        # iterative solver's up-to-20 calls and it keeps the Bayesian process
        # model consistent with the hardware event.
        final_prediction = (nominal_prediction if np.array_equal(corrected, nominal_command)
                            else self._predict_control_event(q_m_latest, corrected, command_state))
        if not final_prediction['prediction_valid']:
            fallback_prediction = self._predict_control_event(
                q_m_latest, nominal_command, command_state)
            return finish(nominal_plan, result_info(
                'final_query_failed', **{
                    key: value for key, value in fallback_prediction.items()
                    if key != 'fallback'}))

        return finish(corrected_plan, result_info(
            None,
            **{key: value for key, value in final_prediction.items() if key != 'fallback'},
            confidence=float(confidence),
            schedule=float(schedule),
            within_training_domain=True,
            compensation_residual_mean=effective_mean.copy(),
            feedforward_requested=requested.copy(),
            feedforward=feedforward_applied.copy(),
            residual_adoption_fraction=float(residual_adoption),
            relative_authority=float(relative_authority),
            prevented_axis_reversals=prevented_reversals,
            reversal_channels=int(np.count_nonzero(
                self._command_reversal_mask(corrected)
            )),
        ))

    def _solve_open_loop_gpr_increment(
        self, nominal_target_state, q_m_current, command_state,
        q_m_previous=None, previous_command=None, command_axis_mask=None,
    ):
        """Freeze the wire-grid move, then query that exact causal event."""
        command_state = np.asarray(self._ensure_command_ledger().target, dtype=float)
        q_m_current = np.asarray(q_m_current, dtype=float).reshape(4)
        mask = (np.ones(4, dtype=bool) if command_axis_mask is None
                else np.asarray(command_axis_mask, dtype=bool).reshape(4))
        nominal = np.asarray(nominal_target_state, dtype=float).reshape(4) - q_m_current
        nominal[~mask] = 0.
        nominal_plan = self._plan_goto_command(command_state + nominal)
        nominal_wire = np.asarray(nominal_plan.increment, dtype=float)
        limit = float(self.gpr_training_max_increment)
        info = {}
        plan = nominal_plan
        try:
            if np.max(np.abs(nominal_wire)) > limit:
                raise ValueError('outside_training_step')
            candidate, info = self._solve_open_loop_gpr_increment_continuous(
                q_m_current + nominal_wire, q_m_current, command_state,
                q_m_previous=q_m_previous, previous_command=previous_command,
                command_axis_mask=mask)
            plan = self._plan_goto_command(command_state + candidate,
                                           nominal_target=nominal_plan.serialized_target)
            wire = np.asarray(plan.increment, dtype=float)
            if np.max(np.abs(wire)) > limit:
                raise ValueError('outside_training_step_after_quantization')
            if info.get('fallback'):
                raise ValueError(str(info['fallback']))
            features = self._event_feature_vector(
                q_m_current, wire, command_state=command_state,
                q_m_previous=q_m_previous, previous_command=previous_command)
            mean, variance = self._predict_multioutput_gp(self.gpr_model, self.gpr_scaler, features)
            mean = np.asarray(mean, dtype=float).reshape(4)
            variance = np.asarray(variance, dtype=float).reshape(4)
            if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(variance)) or np.any(variance < 0):
                raise ValueError('invalid_final_prediction')
            residual_std = np.sqrt(np.maximum(variance, 0.0))
            gated = False
            if getattr(self, 'gpr_gate_enabled', False):
                gate_ratio = float(getattr(self, 'gpr_gate_ratio', 1.0))
                std_safe = np.maximum(residual_std, 1e-12)
                if np.all(np.abs(mean) <= gate_ratio * std_safe):
                    plan = nominal_plan
                    wire = nominal_wire.copy()
                    gated = True
            info = dict(info, residual_mean=mean, residual_std=residual_std,
                        prediction_valid=True, final_query_increment=wire.copy(),
                        feedforward=wire - nominal_wire, outside_training_step=False,
                        gated=gated, gate_reason=('not_confident' if gated else None))
        except Exception as exc:
            plan = nominal_plan
            info = dict(info, converged=True, iterations=0, fallback=str(exc),
                        safe_nominal_fallback=True, prediction_valid=False,
                        residual_mean=np.zeros(4), residual_std=np.full(4, np.nan),
                        feedforward=np.zeros(4), confidence=0.,
                        outside_training_step=bool(np.max(np.abs(nominal_wire)) > limit))
        plan = replace(plan, prediction_record=json.dumps(
            {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in info.items()},
            sort_keys=True, default=str))
        info['command_plan'] = plan
        return np.asarray(plan.increment, dtype=float), info

    def _solve_open_loop_gpr_increment_continuous(
        self,
        nominal_target_state,
        q_m_current,
        command_state,
        q_m_previous=None,
        previous_command=None,
        command_axis_mask=None,
    ):
        """Solve one absolute-target command with the command-event GPR."""
        nominal_target_state = np.asarray(
            nominal_target_state, dtype=float
        ).reshape(4)
        q_m_current = np.asarray(q_m_current, dtype=float).reshape(4)
        command_state = np.asarray(command_state, dtype=float).reshape(4)
        q_m_previous = (
            q_m_current.copy()
            if q_m_previous is None
            else np.asarray(q_m_previous, dtype=float).reshape(4)
        )
        previous_command = (
            np.zeros(4)
            if previous_command is None
            else np.asarray(previous_command, dtype=float).reshape(4)
        )
        command_axis_mask = (
            np.ones(4, dtype=bool)
            if command_axis_mask is None
            else np.asarray(command_axis_mask, dtype=bool).reshape(4)
        )
        if not np.any(command_axis_mask):
            raise ValueError("GPR 求解至少需要一个允许运动的轴")
        arrays = (
            nominal_target_state,
            q_m_current,
            command_state,
            q_m_previous,
            previous_command,
        )
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("开环 GPR 求解输入包含非有限值")
        if (
            not self.is_gpr_trained
            or self.gpr_model is None
            or self.gpr_scaler is None
        ):
            raise ValueError("按命令事件 GPR 模型未加载")

        lower = -20.0 - command_state
        upper = 20.0 - command_state

        def project(command):
            return np.clip(
                np.asarray(command, dtype=float).reshape(4), lower, upper
            )

        # The model predicts d_i in q_{i+1}^m=q_i^m+u_i-d_i.
        # Therefore a positive predicted loss is added to the desired motion.
        nominal_increment = project(nominal_target_state - q_m_current)
        nominal_increment[~command_axis_mask] = 0.0
        if (
            int(getattr(self, 'gpr_model_format_version', 8)) >= 9
            and not self._event_model_history_ready()
        ):
            return nominal_increment, {
                'converged': True,
                'iterations': 0,
                'fallback': 'v10_memory_warmup' if int(self.gpr_model_format_version) >= 10 else 'v9_history_warmup',
                'residual_mean': np.zeros(4),
                'residual_std': np.full(4, np.nan),
                'feedforward': np.zeros(4),
                'confidence': 0.0,
                'outside_training_step': bool(
                    np.max(np.abs(nominal_increment))
                    > self.gpr_training_max_increment
                ),
            }
        # One causal feed-forward evaluation is the deployed contract.  The GP
        # was trained to predict the residual for the proposed command event;
        # evaluating the model repeatedly on its own corrected output is not a
        # training requirement and can oscillate outside the <=0.5 mm training
        # domain.  The former 20-step fixed-point loop both returned
        # ``nominal_open_loop`` on otherwise valid predictions and blocked
        # Slicer's GUI/NDI timer for hundreds of milliseconds (or much longer
        # under memory pressure).  Evaluate the nominal direct move once and
        # add the confidence-weighted residual once.
        output_limit = float(max(self.open_loop_gpr_output_clip, 0.0))
        try:
            features = self._event_feature_vector(
                q_m_current,
                nominal_increment,
                command_state=command_state,
                q_m_previous=q_m_previous,
                previous_command=previous_command,
            )
            residual_mean, residual_var = self._predict_multioutput_gp(
                self.gpr_model, self.gpr_scaler, features
            )
            if (
                not np.all(np.isfinite(residual_mean))
                or not np.all(np.isfinite(residual_var))
            ):
                raise ValueError("开环 GPR 返回非有限预测")
        except (ValueError, FloatingPointError) as exc:
            return nominal_increment, {
                'converged': False,
                'iterations': 0,
                'solver': 'single_pass_feedforward',
                'fallback': 'nominal_open_loop',
                'fallback_detail': str(exc),
                'residual_mean': np.zeros(4),
                'residual_std': np.full(4, np.nan),
                'feedforward': np.zeros(4),
                'confidence': 0.0,
                'outside_training_step': bool(
                    np.max(np.abs(nominal_increment))
                    > self.gpr_training_max_increment
                ),
            }

        residual_var = np.maximum(residual_var, 0.0)
        uncertainty = math.sqrt(max(float(np.mean(residual_var)), 0.0))
        confidence = 1.0 / (
            1.0
            + (
                uncertainty / max(self.gpr_ff_uncertainty_ref, 1e-9)
            ) ** 2
        )
        feedforward = confidence * np.clip(
            residual_mean, -output_limit, output_limit
        )
        # Keep all four predicted residuals for diagnostics, but a prediction
        # on a locked channel must never become a physical path command.
        feedforward[~command_axis_mask] = 0.0
        corrected_increment = project(nominal_increment + feedforward)
        corrected_increment[~command_axis_mask] = 0.0
        return corrected_increment, {
            'converged': True,
            'iterations': 1,
            'solver': 'single_pass_feedforward',
            'fallback': None,
            'residual_mean': residual_mean,
            'residual_std': np.sqrt(residual_var),
            'feedforward': feedforward,
            'confidence': confidence,
            'uncertainty': uncertainty,
            'outside_training_step': bool(
                np.max(np.abs(corrected_increment))
                > self.gpr_training_max_increment
            ),
        }

    def run_path_alignment_loop(self):
        if not self._paper_check_static_deadline():
            return
        if not self.control_active or self.target_pose_world is None:
            return
        if getattr(self, 'head_follow_active', False) and not self._head_follow_ready():
            return
        head_frame_for_command = int(getattr(self, 'latest_head_frame_id', -1))
        if self.is_motor_moving or self.control_waiting_for_done:
            return

        # Consume one unique raw frame before any error or convergence update.
        # The callback cannot replace the cache here because event processing
        # is not re-entered before the snapshot completes.
        control_frame = self._consume_latest_control_frame()
        if control_frame is None:
            return
        current_frame_id, raw_world_to_tip = control_frame

        # ================= 1. 获取目标与实际 NDI 数据 =================
        mat_world_to_ras = self.get_world_to_ras_matrix()
        P_tgt_world = self.target_pose_world['pos']
        D_tgt_world = self.target_pose_world['dir']

        P_tgt_ras = np.array(mat_world_to_ras.MultiplyPoint([*P_tgt_world, 1.0])[:3])
        P_plus_D_ras = np.array(mat_world_to_ras.MultiplyPoint([*(P_tgt_world + D_tgt_world), 1.0])[:3])
        D_tgt_ras = P_plus_D_ras - P_tgt_ras
        if np.linalg.norm(D_tgt_ras) > 1e-6:
            D_tgt_ras /= np.linalg.norm(D_tgt_ras)

        T_act_world = self.vtk_to_numpy(raw_world_to_tip)
        T_Platform_to_Tip = self.vtk_to_numpy(self.base_to_tip_calibration)
        try:
            T_Platform_act_world = T_act_world @ np.linalg.inv(T_Platform_to_Tip)
            ray_start_world = T_Platform_act_world[:3, 3]
            ray_dir_world = -1.0 * T_Platform_act_world[:3, 2]
            q_m_k = self._axis_state_from_world_to_tip(raw_world_to_tip)
            self._accept_physical_memory_boundary(True)
            ukf_ray_start_world, ukf_ray_dir_world = self._platform_line_from_world_to_tip(
                raw_world_to_tip
            )
        except (ValueError, np.linalg.LinAlgError):
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    "当前新鲜 NDI 帧无法形成有限反馈状态，等待下一帧。"
                )
            return

        if np.linalg.norm(ray_dir_world) > 1e-6:
            ray_dir_world /= np.linalg.norm(ray_dir_world)

        # ================= 2. 射线求交与表面误差计算 =================
        hit_pos_ras_raw, _ = self._intersect_skull(ray_start_world, ray_dir_world)
        if hit_pos_ras_raw is None:
            self.stop_feedback_control(hardware_stop=True)
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append("射线未击中模型。")
            return

        ray_dir_ras_raw = self._transform_direction_world_to_ras(ray_dir_world, mat_world_to_ras)
        raw_sign = 1.0 if np.dot(ray_dir_ras_raw, D_tgt_ras) >= 0.0 else -1.0
        D_tgt_ras_raw_aligned = raw_sign * D_tgt_ras
        raw_dot_product = np.clip(
            np.dot(ray_dir_ras_raw, D_tgt_ras_raw_aligned), -1.0, 1.0
        )
        raw_ang_error = np.degrees(np.arccos(raw_dot_product))
        if raw_ang_error > 90.0:
            raw_ang_error = 180.0 - raw_ang_error

        raw_pos_err_mag = np.linalg.norm(hit_pos_ras_raw - P_tgt_ras)
        if raw_pos_err_mag >= self.control_measurement_near_distance:
            meas_alpha = self.control_measurement_alpha_far
        else:
            ratio = raw_pos_err_mag / max(self.control_measurement_near_distance, 1e-6)
            meas_alpha = self.control_measurement_alpha_near + ratio * (
                self.control_measurement_alpha_far - self.control_measurement_alpha_near
            )

        if self.control_hit_pos_filtered is None:
            self.control_hit_pos_filtered = hit_pos_ras_raw.copy()
        else:
            self.control_hit_pos_filtered = (
                self.control_hit_pos_filtered * (1.0 - meas_alpha) + hit_pos_ras_raw * meas_alpha
            )

        self.control_ray_dir_filtered_ras = self._blend_unit_vector(
            self.control_ray_dir_filtered_ras, ray_dir_ras_raw, meas_alpha
        )

        hit_pos_ras = self.control_hit_pos_filtered.copy()
        ray_dir_ras = self.control_ray_dir_filtered_ras.copy()

        self.trajectory_points.append(hit_pos_ras.copy())
        self._record_trajectory_sample(hit_pos_ras)
        self._update_realtime_curve(hit_pos_ras, self.control_result_mode)

        # 位置误差：真实控制目标是头模表面交点
        err_pos = hit_pos_ras - P_tgt_ras
        pos_err_mag = np.linalg.norm(err_pos)

        # Keep the physical ray used for intersection and its Jacobian fixed;
        # only align the target representative for the undirected axis task.
        direction_sign = 1.0 if np.dot(ray_dir_ras, D_tgt_ras) >= 0.0 else -1.0
        D_tgt_ras_aligned = direction_sign * D_tgt_ras
        err_dir_vec = ray_dir_ras - D_tgt_ras_aligned

        dot_product = np.clip(
            np.dot(ray_dir_ras, D_tgt_ras_aligned), -1.0, 1.0
        )
        ang_error = np.degrees(np.arccos(dot_product))
        if ang_error > 90.0:
            ang_error = 180.0 - ang_error

        self.control_iteration_counter += 1

        step_msg = (
            f"[{self.control_result_mode.upper()} {self.control_iteration_counter}] "
            f"头模表面误差: {pos_err_mag:.3f} mm, 角度误差: {ang_error:.3f}°"
        )
        print(step_msg)
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(step_msg)

        # ================= 3. 停止条件判断与 CSV 数据记录 =================
        pos_threshold = float(max(getattr(self, 'control_tolerance_pos', 0.2), 1e-6))
        ang_threshold = float(max(getattr(self, 'control_tolerance_ang', 0.8), 1e-6))
        brake_pos_threshold = pos_threshold + self.brake_pos_margin
        brake_ang_threshold = ang_threshold + self.brake_ang_margin
        brake_condition = (
            pos_err_mag < brake_pos_threshold and
            ang_error < brake_ang_threshold and
            raw_pos_err_mag < brake_pos_threshold and
            raw_ang_error < brake_ang_threshold
        )
        success_condition = (
            pos_err_mag < pos_threshold and
            ang_error < ang_threshold and
            raw_pos_err_mag < pos_threshold and
            raw_ang_error < ang_threshold
        )
        if getattr(self, 'head_follow_active', False):
            # A reached target is a HOLD state, never a terminal trial result.
            action = self._head_follow_error_action(raw_pos_err_mag, raw_ang_error,
                                                    pos_err_mag, ang_error)
            if action != 'adjust':
                return
        else:
            convergence_state = self._update_feedback_convergence(
                success_condition, brake_condition
            )
            if convergence_state == 'success':
                convergence_time = self._feedback_elapsed_time()
                self._schedule_final_result_collection(
                    self.control_result_mode,
                    raw_pos_err_mag,
                    raw_ang_error,
                    convergence_time,
                    "=== 目标精准到达，停稳后采样保存。",
                    'converged',
                )
            elif convergence_state == 'brake':
                convergence_time = self._feedback_elapsed_time()
                self._schedule_final_result_collection(
                    self.control_result_mode,
                    raw_pos_err_mag,
                    raw_ang_error,
                    convergence_time,
                    "=== 提前刹车触发，停稳后采样保存。",
                    'braked',
                )
            if convergence_state is not None:
                return

            if self.control_iteration_counter >= self.max_control_iterations:
                convergence_time = self._feedback_elapsed_time()
                self._schedule_final_result_collection(
                    self.control_result_mode,
                    raw_pos_err_mag,
                    raw_ang_error,
                    convergence_time,
                    "=== 控制结束(最大迭代)，停稳后采样保存。",
                    'max_iterations',
                )
                return

            if (
                np.isfinite(getattr(self, 'control_start_monotonic', np.nan))
                and time.monotonic() - self.control_start_monotonic
                > float(getattr(self, 'control_max_duration_s', 300.0))
            ):
                convergence_time = self._feedback_elapsed_time()
                self._schedule_final_result_collection(
                    self.control_result_mode,
                    raw_pos_err_mag,
                    raw_ang_error,
                    convergence_time,
                    "=== 控制超时，停稳后采样保存。",
                    'timeout',
                )
                return

        # ================= 4. 用同一新鲜帧的测量状态建立任务雅可比 =================
        if getattr(self, 'is_first_loop', False):
            # Optical reconstruction can seed only an explicitly estimated
            # ledger.  A HOME-established command target is never overwritten.
            if getattr(self, 'command_ledger', None) is None:
                self.current_axis_state = q_m_k.copy()
            self.is_first_loop = False
        self._ensure_command_ledger()
        q_c_k = np.asarray(self.command_ledger.target, dtype=float).copy()

        J_surface = self.compute_surface_task_jacobian(q_m_k, mat_world_to_ras=mat_world_to_ras)
        if J_surface is None:
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append("表面任务雅可比计算失败，跳过本次控制步。")
            return

        if pos_err_mag > 1.0:
            # 外部大范围：依赖雅可比矩阵引导，确保表面落点优先收敛
            delta_q_star_k = self.solve_surface_control_step(J_surface, err_pos, err_dir_vec, pos_err_mag)
        else:
            # 内部小范围：开启远端不动点 (RCM) 精调
            # 直接计算从“当前测量射线”到“目标射线”的纯几何关节差，无视雅可比死区
            
            # 为了同时吃掉最后 0.1mm 的微小位置误差，我们将瞬时不动点直接锁定在理想靶点 P_tgt_ras 上
            p_rcm_ras = P_tgt_ras
            d_rcm_ras = D_tgt_ras
            
            # 转换回 World 坐标系
            mat_ras_to_world = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Invert(mat_world_to_ras, mat_ras_to_world)
            
            p_rcm_world_h = mat_ras_to_world.MultiplyPoint([*p_rcm_ras, 1.0])
            p_rcm_world = np.array(p_rcm_world_h[:3])
            
            p_plus_d_world_h = mat_ras_to_world.MultiplyPoint([*(p_rcm_ras + d_rcm_ras), 1.0])
            d_rcm_world = np.array(p_plus_d_world_h[:3]) - p_rcm_world
            if np.linalg.norm(d_rcm_world) > 1e-6:
                d_rcm_world /= np.linalg.norm(d_rcm_world)
                
            # 转换到 Base 坐标系并求机构逆运动学解
            pos_b_rcm, dir_b_rcm = self.convert_vectors_to_base_coordinates(p_rcm_world, d_rcm_world)
            try:
                q_ref = IK_checked(pos_b_rcm, dir_b_rcm)
            except ValueError:
                q_ref = np.full(4, np.nan)
            
            # 计算绝对关节空间误差作为控制指令 (完全免疫所有奇异点和阻尼死区)
            if np.all(np.isfinite(q_ref)):
                delta_q_star_k = q_ref - q_m_k
            else:
                # 逆解异常兜底
                delta_q_star_k = self.solve_surface_control_step(J_surface, err_pos, err_dir_vec, pos_err_mag)

        # ================= 5. 多模式控制策略分支 =================
        delta_q_cmd_k = np.zeros(4)
        state_uncertainty = np.nan
        state_confidence = np.nan
        ukf_update_accepted = np.nan
        ukf_mahalanobis = np.nan
        event_info = None
        zeta_prior_k = np.full(12, np.nan)
        zeta_post_k = np.full(12, np.nan)
        joint_comparison = {
            'reference_source': 'not_applicable',
            'reference_available': 0,
            'reference_is_independent_truth': 0,
            'reference_state': np.full(4, np.nan),
            'raw_error': np.full(4, np.nan),
            'prior_state': np.full(4, np.nan),
            'prior_error': np.full(4, np.nan),
            'ukf_error': np.full(4, np.nan),
            'raw_rmse': np.nan,
            'prior_rmse': np.nan,
            'ukf_rmse': np.nan,
            'improvement_percent': np.nan,
            'posterior_improvement_vs_prior_percent': np.nan,
        }
        feedback_terms = {
            'state_correction': np.full(4, np.nan),
            'geometry_component': np.full(4, np.nan),
            'ukf_feedback_component': np.full(4, np.nan),
            'lqr_feedback_component': np.full(4, np.nan),
            'lqr_state': np.full(12, np.nan),
            'ukf_gain_multiplier': np.nan,
            'lqr_terminal_blend': np.nan,
            'lqr_terminal_gain': np.nan,
            'lqr_observer_disagreement_norm': np.nan,
        }

        if self.control_mode == "dls":
            # DLS 原逻辑保持不变
            if pos_err_mag > 5.0:
                current_gain = self.control_gain
            else:
                current_gain = self.control_gain * max(0.05, pos_err_mag / 5.0)
            delta_q_cmd_k = delta_q_star_k * current_gain

        elif self.control_mode in ["ukf", "lqr"]:
            if (
                self.base_to_tip_is_calibrated
                and self.base_to_tip_calibration is not None
                and self.world_to_base_matrix is not None
            ):
                self.ukf.set_geometry(
                    self.vtk_to_numpy(self.base_to_tip_calibration),
                    self.vtk_to_numpy(self.world_to_base_matrix),
                    dz
                )

            z_line = np.concatenate([ukf_ray_start_world, ukf_ray_dir_world])
            if not self.ukf.initialized:
                self.ukf.initialize_from_measurement(q_m_k, self.prev_delta_q_cmd)
            zeta_post_k = self.ukf.update(z_line).copy()
            zeta_prior_k = np.asarray(
                getattr(self.ukf, 'last_prior_state', np.full(12, np.nan)),
                dtype=float,
            ).reshape(12).copy()
            self._record_ukf_diagnostic_event(
                q_m_k, current_frame_id, self.control_result_mode
            )
            ukf_update_accepted = int(
                bool(getattr(self.ukf, 'last_update_accepted', True))
            )
            ukf_mahalanobis = float(
                getattr(self.ukf, 'last_innovation_mahalanobis', np.nan)
            )
            q_reference_k = q_m_k + delta_q_star_k
            q_reference_prev = (
                q_reference_k
                if self.prev_q_reference is None
                else np.asarray(self.prev_q_reference, dtype=float).copy()
            )
            state_cov_current = self.ukf.P[0:4, 0:4].copy()
            state_uncertainty = math.sqrt(
                max(float(np.trace(state_cov_current)) / 4.0, 0.0)
            )
            state_confidence = 1.0 / (
                1.0 + (state_uncertainty / max(self.ukf_state_uncertainty_ref, 1e-9)) ** 2
            )
            if not getattr(self.ukf, 'last_update_accepted', True):
                self.ukf_consecutive_rejections += 1
                if hasattr(self.ui, 'logTextEdit'):
                    self.ui.logTextEdit.append(
                        "UKF 量测被创新门限拒绝；本事件不发送 UKF/LQR 命令 "
                        f"({self.ukf_consecutive_rejections}/"
                        f"{self.ukf_max_consecutive_rejections})。"
                    )
                if (
                    self.ukf_consecutive_rejections
                    >= self.ukf_max_consecutive_rejections
                ):
                    self.stop_feedback_control(hardware_stop=True)
                return
            self.ukf_consecutive_rejections = 0
            self.gpr_current_ukf_state = zeta_post_k[0:4].copy()
            joint_comparison = self._record_ukf_joint_comparison(
                q_m_k,
                zeta_prior_k[0:4],
                zeta_post_k[0:4],
                q_c_k,
                current_frame_id,
                self.control_result_mode,
            )
            combined_err = pos_err_mag + ang_error * 0.8

            try:
                if self.control_mode == "ukf":
                    nominal_command, feedback_terms = self._compute_ukf_nominal_command(
                        delta_q_star_k,
                        q_reference_k,
                        zeta_post_k,
                        combined_err,
                        state_confidence=state_confidence, q_measured=q_m_k,
                    )
                else:
                    nominal_command, feedback_terms = self._compute_lqr_nominal_command(
                        delta_q_star_k,
                        q_reference_k,
                        q_reference_prev,
                        zeta_post_k,
                        self.prev_delta_q_cmd,
                        pos_err_mag,
                    )
            except (ValueError, FloatingPointError) as exc:
                if hasattr(self.ui, 'logTextEdit'):
                    self.ui.logTextEdit.append(
                        f"{self.control_mode.upper()} 反馈计算失败：{exc}"
                    )
                self.stop_feedback_control(hardware_stop=True)
                return

            feedback_command_sent = self._project_command_increment(
                nominal_command, q_c_k
            )
            try:
                delta_q_cmd_k, event_info = self._solve_event_command(
                    feedback_command_sent, q_m_k, q_c_k, q_reference_k,
                    state_cov_current, combined_err, self.control_mode,
                )
            except ValueError as exc:
                self._audit_event('CommandPlanningFailed', reason=str(exc))
                self.stop_feedback_control(hardware_stop=True)
                return
            if (
                event_info['fallback']
                and event_info['fallback'] != 'no_event_model'
                and hasattr(self.ui, 'logTextEdit')
            ):
                self.ui.logTextEdit.append(
                    f"命令事件求解: {event_info['fallback']}, "
                    f"置信度={event_info['confidence']:.3f}"
                )
            reversal_channels = int(event_info.get('reversal_channels', 0))
            if reversal_channels > 0 and hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    f"命令事件检测到 {reversal_channels} 个换向通道，"
                    "残差由当前候选命令条件 GPR 直接预测。"
                )

        # ================= 6. 限幅与串口指令下发 =================
        control_err_mag = pos_err_mag + ang_error * 0.8
        if self.control_mode == "dls":
            delta_q_cmd_k = self._smooth_control_command(delta_q_cmd_k, control_err_mag)
            max_step = np.max(np.abs(delta_q_cmd_k))
            if max_step > self.control_max_step:
                delta_q_cmd_k *= (self.control_max_step / max_step)

        # Freeze the exact wire target before sending.  Learned modes already
        # queried this plan's serialized increment in _solve_event_command.
        try:
            command_plan = (event_info['command_plan'] if event_info is not None
                            else self._plan_goto_command(
                                q_c_k + self._project_command_increment(delta_q_cmd_k, q_c_k),
                                step_limit=self.control_max_step))
        except ValueError as exc:
            self._audit_event('CommandPlanningFailed', reason=str(exc))
            self.stop_feedback_control(hardware_stop=True)
            return
        delta_q_cmd_sent = np.asarray(command_plan.increment, dtype=float)
        new_state = np.asarray(command_plan.serialized_target, dtype=float)

        if getattr(self, 'head_follow_active', False):
            # Recheck after potentially expensive model/Jacobian work, before enqueue.
            if not self._head_follow_ready():
                return
            if int(self.latest_head_frame_id) != head_frame_for_command:
                return
        if command_plan.no_motion:
            self._audit_event('CommandNoMotion', command_id=command_plan.command_id,
                              control_profile_digest=self.control_profile_digest)
            return
        else:
            command_send_wall_time = time.time()
            command_send_monotonic = time.monotonic()
            send_ok = bool(self.send_goto_command(command_plan))
            if not send_ok:
                if hasattr(self.ui, 'logTextEdit'):
                    self.ui.logTextEdit.append(
                        "命令发送失败：输入队列状态不再可确认，已停止闭环。"
                    )
                self.stop_feedback_control(hardware_stop=True)
                return

        # This is a provisional host prediction, not physical completion.
        # The serial result handler cancels it on failure/unknown.  Physical
        # memory is committed only after matching DONE and a valid boundary.
        self.prev_delta_q_star = delta_q_star_k.copy()
        event_residual_mean = np.zeros(4)
        event_residual_var = np.zeros(4)
        event_raw_residual_mean = np.zeros(4)
        event_zero_residual_mean = np.zeros(4)
        event_compensation_residual_mean = np.zeros(4)
        event_feedforward_requested = np.zeros(4)
        event_feedforward_applied = np.zeros(4)
        if self.control_mode in ["ukf", "lqr"]:
            event_residual_mean, event_residual_var = self._apply_control_event_prediction(
                delta_q_cmd_sent, event_info)
            event_raw_residual_mean = np.asarray(event_info['raw_residual_mean'], dtype=float)
            event_zero_residual_mean = np.asarray(event_info['zero_residual_mean'], dtype=float)
            event_compensation_residual_mean = np.asarray(event_info['compensation_residual_mean'], dtype=float)
            event_feedforward_requested = np.asarray(event_info['feedforward_requested'], dtype=float)
            event_feedforward_applied = np.asarray(event_info['feedforward'], dtype=float)
        # The next event uses the previous settled measurement as its GP
        # history feature; this is intentionally not the UKF posterior.
        self.gpr_prev_prev_q_m = (
            None
            if self.gpr_prev_q_m is None
            else np.asarray(self.gpr_prev_q_m, dtype=float).reshape(4).copy()
        )
        self.gpr_prev_q_m = q_m_k.copy()
        self.prev_q_reference = q_reference_k.copy() if self.control_mode in ["ukf", "lqr"] else None
        self.prev_delta_q_cmd_smoothed = delta_q_cmd_sent.copy()
        self.prev_prev_delta_q_cmd = self.prev_delta_q_cmd.copy()
        self.prev_delta_q_cmd = delta_q_cmd_sent.copy()
        self.command_increment_history.append(delta_q_cmd_sent.copy())
        residual_mean_log = (
            np.asarray(event_residual_mean, dtype=float)
            if self.control_mode in ['ukf', 'lqr']
            else np.full(4, np.nan)
        )
        residual_std_log = (
            np.sqrt(np.maximum(np.asarray(event_residual_var, dtype=float), 0.0))
            if self.control_mode in ['ukf', 'lqr']
            else np.full(4, np.nan)
        )
        context = (
            self.active_control_experiment_context
            if self.active_control_experiment_context is not None
            else self._experiment_context()
        )
        record = {
            'ExperimentSession': context['experiment_session'],
            'TrialIndex': context['trial_index'],
            'RunId': context.get('run_id', ''),
            'Mode': self.control_result_mode,
            'ControlUseGpr': int(bool(self.control_use_gpr)),
            'EventIndex': self.control_iteration_counter,
            'CommandId': command_plan.command_id,
            'ControlProfileDigest': self._runtime_control_profile().digest,
            'schema_version': 2,
            'FeedbackStateSource':self._runtime_control_profile().feedback_state_source,
            'StudyVariant':context.get('study_variant',''),
            'UseTransitionMean': int(self._runtime_control_profile().state_mean),
            'UseTransitionCov': int(self._runtime_control_profile().process_covariance),
            'UseFeedforward': int(self._runtime_control_profile().feedforward),
            'UseConfidence': int(self._runtime_control_profile().feedforward_confidence),
            'UseGainSchedule': int(self._runtime_control_profile().feedback_gain_schedule),
            'ControlProfile': json.dumps(self._runtime_control_profile().snapshot, sort_keys=True),
            'PredictionValid': int(bool(event_info.get('prediction_valid', False))) if event_info else 0,
            'CommandLedgerQuality': command_plan.ledger_quality,
            'CommandPayload': command_plan.payload,
            'ConnectionEpoch': command_plan.connection_epoch,
            'TransactionState': 'queued',
            'HostWallTime': command_send_wall_time,
            'HostMonoTime': command_send_monotonic,
            'NdiFrameId': current_frame_id,
            'NdiDeviceTimestamp': float(
                getattr(self, 'latest_ndi_timestamp', np.nan)
            ),
            'TrackingQuality': float(
                getattr(self, 'latest_ndi_quality', np.nan)
            ),
            'PositionError_mm': float(pos_err_mag),
            'AngularError_deg': float(ang_error),
            'RawPositionError_mm': float(raw_pos_err_mag),
            'RawAngularError_deg': float(raw_ang_error),
            'UkfUpdateAccepted': ukf_update_accepted,
            'UkfInnovationMahalanobis': ukf_mahalanobis,
            'UkfInnovationGateThreshold': float(
                getattr(self.ukf, 'innovation_gate_threshold', np.nan)
            ),
            'UkfStateUncertainty': state_uncertainty,
            'StateConfidence': state_confidence,
            'JointReferenceSource': joint_comparison['reference_source'],
            'JointReferenceAvailable': joint_comparison['reference_available'],
            'JointReferenceIsIndependentTruth': joint_comparison[
                'reference_is_independent_truth'
            ],
            'RawJointRmse': joint_comparison['raw_rmse'],
            'UkfPriorJointRmse': joint_comparison['prior_rmse'],
            'UkfJointRmse': joint_comparison['ukf_rmse'],
            'UkfRmseImprovementPercent': joint_comparison[
                'improvement_percent'
            ],
            'UkfPosteriorImprovementVsPriorPercent': joint_comparison[
                'posterior_improvement_vs_prior_percent'
            ],
            'UkfPosteriorApplied': int(
                self.control_mode in ('ukf', 'lqr')
                and bool(ukf_update_accepted)
            ),
            'LqrGainApplied': int(self.control_mode == 'lqr'),
            'UkfFeedbackNorm': float(np.linalg.norm(
                feedback_terms['ukf_feedback_component']
            )),
            'LqrFeedbackNorm': float(np.linalg.norm(
                feedback_terms['lqr_feedback_component']
            )),
            'LqrRuntimeSpectralRadius': (
                float(getattr(self, 'lqr_runtime_closed_loop_radius', np.nan))
                if self.control_mode == 'lqr'
                and float(feedback_terms.get('lqr_terminal_blend', 0.0))
                <= np.finfo(float).eps else np.nan
            ),
            'LqrFarFieldSpectralRadius': (
                float(getattr(self, 'lqr_runtime_closed_loop_radius', np.nan))
                if self.control_mode == 'lqr' else np.nan
            ),
            'LqrTerminalNominalContraction': (
                abs(1.0 - float(feedback_terms.get(
                    'lqr_terminal_gain', np.nan
                )))
                if self.control_mode == 'lqr'
                and float(feedback_terms.get('lqr_terminal_blend', 0.0))
                >= 1.0 - np.finfo(float).eps else np.nan
            ),
            'P2MemoryVersion': P2_MEMORY_VERSION if self.gpr_model_format_version == 10 else '',
            'P2MemoryCommits': int(self.p2_memory.commits),
            'P2FeatureQueryMonoTime': self.p2_query_monotonic,
            'P2ResetReason': self.p2_memory_reset_reason,
            'GprFormatVersion': int(self.gpr_model_format_version),
            'GprTransitionStatistics': self._runtime_control_profile().propagation_mode,
            'GprConfidence': (
                float(event_info.get('confidence', np.nan))
                if event_info is not None else np.nan
            ),
            'GprFallback': (
                str(event_info.get('fallback') or '')
                if event_info is not None else ''
            ),
            'GprSolver': (
                str(event_info.get('solver') or '')
                if event_info is not None else ''
            ),
            'GprPolicyVersion': (
                str(event_info.get('policy_version') or '')
                if event_info is not None else ''
            ),
            'GprSchedule': float(
                event_info.get('schedule', np.nan)
                if event_info is not None else np.nan
            ),
            'GprWithinTrainingDomain': int(bool(
                event_info.get('within_training_domain', False)
                if event_info is not None else False
            )),
            'GprTrainingIncrementLimit_mm': float(
                event_info.get('training_increment_limit_mm', np.nan)
                if event_info is not None else np.nan
            ),
            'GprZeroBiasEnabled': int(bool(
                event_info.get('zero_bias_enabled', False)
                if event_info is not None else False
            )),
            'GprResidualAdoptionFraction': float(
                event_info.get('residual_adoption_fraction', 0.0)
                if event_info is not None else 0.0
            ),
            'GprRelativeAuthority': float(
                event_info.get('relative_authority', 0.0)
                if event_info is not None else 0.0
            ),
            'GprRelativeAuthorityLimit': float(
                event_info.get('relative_authority_limit', np.nan)
                if event_info is not None else np.nan
            ),
            'GprPreventedAxisReversals': int(
                event_info.get('prevented_axis_reversals', 0)
                if event_info is not None else 0
            ),
            'GprRawResidualNorm': float(np.linalg.norm(
                event_raw_residual_mean
            )),
            'GprZeroBiasNorm': float(np.linalg.norm(
                event_zero_residual_mean
            )),
            'GprEffectiveResidualNorm': float(np.linalg.norm(
                event_residual_mean
            )),
            'GprCompensationResidualNorm': float(np.linalg.norm(
                event_compensation_residual_mean
            )),
            'GprFeedforwardRequestedNorm': float(np.linalg.norm(
                event_feedforward_requested
            )),
            'GprFeedforwardAppliedNorm': float(np.linalg.norm(
                event_feedforward_applied
            )),
            'GotoDuration_s': np.nan,
            'UkfGainMultiplier': float(
                feedback_terms.get('ukf_gain_multiplier', np.nan)
            ),
            'UkfScheduleMultiplier': float(feedback_terms.get('ukf_schedule_multiplier', np.nan)),
            'UkfGuardMultiplier': float(feedback_terms.get('ukf_guard_multiplier', np.nan)),
            'LqrTerminalBlend': float(
                feedback_terms.get('lqr_terminal_blend', np.nan)
            ),
            'LqrTerminalGain': float(
                feedback_terms.get('lqr_terminal_gain', np.nan)
            ),
            'LqrObserverDisagreementNorm': float(
                feedback_terms.get('lqr_observer_disagreement_norm', np.nan)
            ),
        }
        for axis in range(4):
            record.update({
                f'MeasuredAxis_{axis + 1}': float(q_m_k[axis]),
                f'UkfPriorAxis_{axis + 1}': float(zeta_prior_k[axis]),
                f'UkfPosteriorAxis_{axis + 1}': float(zeta_post_k[axis]),
                f'JointReferenceAxis_{axis + 1}': float(
                    joint_comparison['reference_state'][axis]
                ),
                f'RawJointError_{axis + 1}': float(
                    joint_comparison['raw_error'][axis]
                ),
                f'UkfJointError_{axis + 1}': float(
                    joint_comparison['ukf_error'][axis]
                ),
                f'ReferenceAxis_{axis + 1}': float(
                    q_reference_k[axis]
                    if self.control_mode in ('ukf', 'lqr') else np.nan
                ),
                f'StateCorrection_{axis + 1}': float(
                    feedback_terms['state_correction'][axis]
                ),
                f'GeometryFeedback_{axis + 1}': float(
                    feedback_terms['geometry_component'][axis]
                ),
                f'UkfFeedback_{axis + 1}': float(
                    feedback_terms['ukf_feedback_component'][axis]
                ),
                f'LqrFeedback_{axis + 1}': float(
                    feedback_terms['lqr_feedback_component'][axis]
                ),
                f'CommandStateBefore_{axis + 1}': float(q_c_k[axis]),
                f'CommandIncrement_{axis + 1}': float(delta_q_cmd_sent[axis]),
                f'CommandStateAfter_{axis + 1}': float(new_state[axis]),
                f'GprRawResidualMean_{axis + 1}': float(
                    event_raw_residual_mean[axis]
                ),
                f'GprPredictedResidualStd_{axis + 1}': float(np.sqrt(max(
                    event_info['raw_residual_var'][axis], 0.0))) if event_info else np.nan,
                f'GprZeroResidualMean_{axis + 1}': float(
                    event_zero_residual_mean[axis]
                ),
                f'GprCompensationResidualMean_{axis + 1}': float(
                    event_compensation_residual_mean[axis]
                ),
                f'GprResidualMean_{axis + 1}': float(residual_mean_log[axis]),
                f'GprResidualStd_{axis + 1}': float(residual_std_log[axis]),
                f'GprFeedforwardRequested_{axis + 1}': float(
                    event_feedforward_requested[axis]
                ),
                f'GprFeedforwardApplied_{axis + 1}': float(
                    event_feedforward_applied[axis]
                ),
            })
        self.control_event_records.append(record)
        self._audit_event('Command', record=record)

        self.pending_command_state = new_state.copy()
        self.control_command_id += 1
        # DONE timeout begins at the actual writer result, not enqueue time.
        self.control_command_send_monotonic = np.nan
        self.control_command_done_monotonic = np.nan
        self.is_motor_moving = True
        self.control_waiting_for_done = True

        # The command was already sent above; do not issue a duplicate write.

    def _update_realtime_curve(self, point, mode):
        """实时在 3D 视图中动态绘制轨迹点"""
        node_name = f"Trajectory_{mode.upper()}"
        curve_node = slicer.mrmlScene.GetFirstNodeByName(node_name)

        # 如果不存在则创建
        if not curve_node:
            curve_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsCurveNode", node_name)
            curve_node.CreateDefaultDisplayNodes()

            if mode == "dls":
                color = (1.0, 0.0, 0.0)
            elif mode == "ukf":
                color = (0.0, 1.0, 0.0)
            elif mode == "lqr":
                color = (0.0, 0.5, 1.0)
            else:
                color = (1.0, 1.0, 0.0)

            curve_node.GetDisplayNode().SetSelectedColor(*color)
            curve_node.GetDisplayNode().SetPropertiesLabelVisibility(False)
            curve_node.GetDisplayNode().SetGlyphScale(0.5)
            curve_node.GetDisplayNode().SetLineThickness(2.0)

        # 实时添加最新的轨迹点
        import vtk
        curve_node.AddControlPoint(vtk.vtkVector3d(point[0], point[1], point[2]))
        if getattr(self, 'head_follow_active', False):
            while curve_node.GetNumberOfControlPoints() > 2000:
                curve_node.RemoveNthControlPoint(0)


    def _ensure_command_ledger(self):
        epoch = int(getattr(self.serial_controller, 'connection_epoch', 0))
        if not hasattr(self, 'command_ledger') or getattr(self, '_command_ledger_epoch', None) != epoch:
            # Optical initialization is explicitly approximate, never a firmware zero.
            self.command_ledger = CommandLedger(self.current_axis_state, 'estimated',
                position_limit=float(getattr(self, 'control_travel_limit_mm', 10.0)))
            self._command_ledger_epoch = epoch
        self.command_ledger.position_limit = float(getattr(self, "control_travel_limit_mm", 10.0))
        return self.command_ledger

    def _plan_goto_command(self, target, nominal_target=None, prediction_record=None,
                           step_limit=None, relative_bound=None, origin=None):
        ledger = self._ensure_command_ledger()
        if getattr(self, '_study_protocol', None) is not None:
            step_limit = min(float(self.control_max_step),float(step_limit)) if step_limit is not None else float(self.control_max_step)
        context = (getattr(self, '_audit_run_context', None)
                   or getattr(self, 'active_control_experiment_context', None) or {})
        return ledger.plan(
            np.asarray(target, dtype=float).reshape(4),
            connection_epoch=int(getattr(self.serial_controller, 'connection_epoch', 0)),
            nominal_target=nominal_target,
            session_id=str(context.get('experiment_session', getattr(self, 'sweep_session_id', ''))),
            run_id=str(context.get('run_id', '')),
            control_profile_digest=str(getattr(self, 'control_profile_digest', '')),
            feature_version=str(getattr(self, 'gpr_model_format_version', '')),
            prediction_record=prediction_record, step_limit=step_limit,
            relative_bound=relative_bound)

    def send_goto_command(self, state):
        self._last_goto_rejection_reason = ''
        try:
            plan = state if isinstance(state, CommandPlan) else self._plan_goto_command(state)
            ledger = self._ensure_command_ledger()
            if plan.previous_target != ledger.target or plan.ledger_quality != ledger.quality:
                raise ValueError('stale command ledger snapshot')
            if plan.no_motion:
                # A rounded no-op has no firmware completion or physical event.
                self.last_command_plan = plan
                self._last_goto_rejection_reason = 'quantized_no_motion'
                return False
            self.last_command_plan = plan
            success = self.send_serial_command(plan.payload, command_plan=plan)
            if not success:
                self._last_goto_rejection_reason = 'serial_submission_rejected'
            return success
        except (TypeError, ValueError) as exc:
            self._last_goto_rejection_reason = 'goto_plan_rejected:' + str(exc)
            if hasattr(self, 'ui') and hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(f'拒绝 GOTO: {exc}')
            return False

    def _serial_audit(self, event_type, **fields):
        callback = getattr(self, '_audit_event', None)
        if callback is not None:
            callback(event_type, **fields)

    def _serial_transaction_context(self):
        if getattr(self, 'control_active', False):
            return {'mode': 'control', 'timeout_s': float(self.control_command_timeout_s)}
        if getattr(self, 'sweep_active', False):
            return {'mode': 'sweep', 'timeout_s': float(self.gpr_command_timeout_s)}
        if getattr(self, 'sequence_motion_active', False) or getattr(self, 'waiting_for_sequence_move', False):
            return {'mode': 'sequence', 'timeout_s': float(getattr(self, 'sequence_command_timeout_s', 30.))}
        return {'mode': 'open_loop', 'timeout_s': float(getattr(self, 'open_loop_command_timeout_s', 30.))}

    def _check_serial_transaction_timeout(self, epoch, command_id):
        controller = self.serial_controller
        if not controller or epoch != controller.connection_epoch:
            return
        self._consume_serial_write_results()
        txn = controller.transactions.get(command_id)
        if txn is None or txn.state in ('done', 'boundary_accepted', 'failed', 'cancelled', 'unknown'):
            return
        if txn.kind not in ('HOME', 'GOTO') and txn.state == 'written':
            return
        start = txn.queued_time if txn.written_time is None else txn.written_time
        budget = (float(getattr(self, 'serial_queue_timeout_s', 5.)) if txn.written_time is None
                  else float(txn.context.get('timeout_s', 30.)))
        remaining = budget - (time.monotonic() - start)
        if remaining > 0:
            qt.QTimer.singleShot(max(20, int(remaining * 1000)),
                                lambda: self._check_serial_transaction_timeout(epoch, command_id))
            return
        reason = 'queue_write_timeout' if txn.written_time is None else 'done_timeout'
        if controller.timeout(command_id, reason):
            self._consume_serial_write_results()

    def _serial_motion_failed(self, reason, request_stop=True):
        # Queue the safety request before any journal/CSV finalization.
        self.control_failure_reason = str(reason)
        status = 'timeout' if 'timeout' in str(reason).lower() else 'serial_failed'
        self.control_failure_status = status
        self._serial_failure_in_progress = True
        try:
            if request_stop and self.serial_controller and self.serial_controller.connected:
                self.send_serial_command('STOP')
        finally:
            self._serial_failure_in_progress = False
        self._ensure_command_ledger().invalidate()
        self._reset_physical_memory(reason)
        cancel = getattr(self, '_cancel_final_sampling', None)
        if cancel is not None:
            cancel(reason=str(reason))
        callback = getattr(self, '_end_control_attempt', None)
        if callback is not None:
            callback(status, reason)
        if getattr(self, 'control_active', False):
            self.stop_feedback_control(hardware_stop=False)
        ukf = getattr(self, 'ukf', None)
        if ukf is not None:
            ukf.reset_state()
        self._clear_pending_open_loop(clear_event_history=True)
        self.pending_command_state = None
        self.control_waiting_for_done = False
        self.sweep_waiting_for_done = False
        if getattr(self, 'sweep_active', False):
            self._record_gpr_session_manifest('aborted', str(reason))
            self.sweep_active = False
            self._update_experiment_button_text()
        if self._sequence_busy():
            self._abort_target_sequence(str(reason), send_stop=False)
        if getattr(self, 'calibration_in_progress', False):
            self.finish_calibration(False, str(reason))
        self.is_motor_moving = False
        if hasattr(self, 'goto_debounce_timer'):
            self.goto_debounce_timer.stop()
        self._settling_transaction = None
        callback = getattr(self, '_set_run_phase', None)
        if callback is not None:
            callback('RESYNC_REQUIRED', reason=str(reason))

    def _consume_serial_write_results(self):
        controller = self.serial_controller
        if controller is None:
            return
        for result in controller.poll_results():
            txn = controller.transactions[result.command_id]
            self._serial_audit('WriteResult', command_id=result.command_id,
                               connection_epoch=result.connection_epoch, state=result.state,
                               host_mono_time=result.host_mono_time,
                               bytes_written=result.bytes_written, error=result.error)
            if result.state == 'written' and txn.state in ('written', 'done'):
                mode = txn.context.get('mode')
                if txn.kind == 'GOTO' and txn.plan is not None:
                    self._p2_register_goto(txn.plan.serialized_target, txn.plan.previous_target,
                                           txn.write_started_time, transaction=txn)
                if mode == 'control':
                    self.control_command_send_monotonic = txn.written_time
                elif mode == 'sweep':
                    self.sweep_command_send_monotonic = txn.written_time
                    self.sweep_command_send_time = time.time()
                elif mode == 'sequence':
                    self.sequence_command_send_monotonic = txn.written_time
                else:
                    self.open_loop_command_send_monotonic = txn.written_time
                if txn.kind in ('HOME', 'GOTO'):
                    callback = getattr(self, '_set_run_phase', None)
                    if callback is not None:
                        callback('WAITING_DONE', reason=txn.command_id)
            elif result.state in ('failed', 'unknown'):
                self._serial_motion_failed(result.error or result.state,
                                           request_stop=txn.kind != 'STOP')
            if result.state == 'done':
                self._handle_serial_motion_done(txn)

    def _handle_serial_motion_done(self, txn):
        controller = self.serial_controller
        if txn.connection_epoch != controller.connection_epoch or txn.state != 'done':
            return
        self._serial_audit('Done', command_id=txn.command_id,
                           connection_epoch=txn.connection_epoch,
                           host_mono_time=txn.done_time, match_mode='legacy_single_inflight')
        if txn.kind == 'HOME':
            self._ensure_command_ledger().home()
            self.is_motor_moving = False
            self.current_axis_state = np.zeros(4)
            self.home_pressed = True
            self.gpr_speed_setting = 5.0
            self.gpr_acceleration_setting = 5.0
            self._clear_pending_open_loop(clear_event_history=True)
            if hasattr(self.ui, 'calibrateBaseToTipButton'):
                self.ui.calibrateBaseToTipButton.enabled = not bool(getattr(self, '_fixed_tool_reference', None))
            self._set_experiment_status('Hardware HOME complete')
            if hasattr(self, '_end_control_attempt'):
                self._end_control_attempt('complete', 'hardware HOME done')
            if hasattr(self, '_set_run_phase'):
                self._set_run_phase('IDLE', reason='home_complete')
            return
        if txn.plan is not None:
            self._ensure_command_ledger().complete(txn.plan)
            self.current_axis_state = np.asarray(txn.plan.serialized_target, dtype=float).copy()
        self._p2_note_done(transaction=txn)
        self.is_motor_moving = False
        goto_settle_ms = int(self.gpr_event_settle_ms)
        if getattr(self, 'control_waiting_for_done', False):
            self.control_command_done_monotonic = txn.done_time
            if self.control_event_records:
                self.control_event_records[-1]['GotoDuration_s'] = max(0., txn.done_time - txn.write_started_time)
                self.control_event_records[-1]['WrittenHostMonoTime'] = txn.written_time
                self.control_event_records[-1]['WriteStartedHostMonoTime'] = txn.write_started_time
        if getattr(self, 'sweep_active', False) and getattr(self, 'sweep_waiting_for_done', False):
            self.sweep_command_done_time = time.time()
            self.sweep_command_done_monotonic = txn.done_time
            goto_settle_ms = int(self.gpr_sweep_settle_ms)
            self.sweep_settle_end_monotonic = txn.done_time + goto_settle_ms / 1000.
            self.sweep_measurement_deadline_monotonic = self.sweep_settle_end_monotonic + float(self.gpr_boundary_measurement_timeout_ms) / 1000.
            self.sweep_measurement_hard_deadline_monotonic = self.sweep_settle_end_monotonic + max(float(self.gpr_boundary_measurement_timeout_ms), float(self.gpr_sweep_stale_frame_patience_ms)) / 1000.
            self.sweep_frame_id_at_done = int(getattr(self, 'latest_ndi_frame_id', -1))
        self._settling_transaction = (txn.connection_epoch, txn.command_id, txn.cancellation_token)
        if hasattr(self, '_set_run_phase'):
            self._set_run_phase('SETTLING', reason=txn.command_id)
        if hasattr(self, 'goto_debounce_timer'):
            self.goto_debounce_timer.start(goto_settle_ms)

    def convert_point_base_to_world(self, base_point):
        if self.world_to_base_matrix is None: return base_point
        base_point_h = np.append(base_point, 1.0)
        world_point_h = np.zeros(4)
        mat = self.world_to_base_matrix
        for i in range(4):
            for j in range(4):
                world_point_h[i] += mat.GetElement(i, j) * base_point_h[j]
        return world_point_h[:3] / world_point_h[3] if world_point_h[3] != 0 else world_point_h[:3]

    def convert_vector_base_to_world(self, base_vector):
        if self.world_to_base_matrix is None: return base_vector
        world_vector = np.zeros(3)
        mat = self.world_to_base_matrix
        for i in range(3):
            for j in range(3):
                world_vector[i] += mat.GetElement(i, j) * base_vector[j]
        norm = np.linalg.norm(world_vector)
        return world_vector / norm if norm > 1e-6 else world_vector

    def onReturnZeroButton(self):
        if not self.serial_controller or not self.serial_controller.connected:
            slicer.util.warningDisplay("串口未连接，无法发送指令。")
            return
        if self._experiment_is_busy():
            slicer.util.warningDisplay("当前仍有运动或实验；请先使用 STOP。")
            return
        if self._sequence_busy():
            self._abort_target_sequence("手动回零", send_stop=False)
        if getattr(self, 'sweep_active', False):
            self._record_gpr_session_manifest('aborted', 'manual_return_zero')
        self.sweep_active = False
        self.sweep_waiting_for_done = False
        if hasattr(self.ui, 'logTextEdit'): self.ui.logTextEdit.append("\n--- Return to Zero Request ---")
        plan = self._plan_goto_command(np.zeros(4))
        if plan.no_motion:
            if hasattr(self.ui, 'logTextEdit'): self.ui.logTextEdit.append('当前序列化目标已为零，无新增运动。')
            return
        success = self.send_goto_command(plan)
        if success:
            self._clear_pending_open_loop(clear_event_history=True)
            self.is_motor_moving = True
        else:
            if hasattr(self.ui, 'logTextEdit'): self.ui.logTextEdit.append("错误: 发送回零指令失败")

    def calculate_angle_between_vectors(self, v1, v2, return_rad=False):
        v1_u = v1 / np.linalg.norm(v1)
        v2_u = v2 / np.linalg.norm(v2)
        dot_product = np.clip(np.dot(v1_u, v2_u), -1.0, 1.0)
        angle_rad = np.arccos(dot_product)
        return angle_rad if return_rad else np.degrees(angle_rad)

    def send_serial_command(self, command, asynchronous=False, command_plan=None):
        controller = self.serial_controller
        if not controller or not controller.connected:
            slicer.util.warningDisplay("串口未连接")
            return False
        data_unavailable = self._ndi_dropout_data_unavailable()
        if not self._ndi_dropout_motion_command_allowed(command, data_unavailable):
            self.ndi_dropout_blocked_motion_commands += 1
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(f'NDI 丢帧期间禁止运动命令: {str(command).strip()}')
            return False
        command = str(command).strip()
        normalized_command = command.upper()
        if normalized_command.startswith('GOTO ') and command_plan is None:
            try:
                tokens = command.split()
                if len(tokens) != 9 or tokens[1::2] != ['X1', 'Y1', 'X2', 'Y2']:
                    return False
                return self.send_goto_command([float(x) for x in tokens[2::2]])
            except (TypeError, ValueError):
                return False
        motion = normalized_command == 'HOME' or normalized_command.startswith('GOTO ')
        if normalized_command.startswith('GOTO ') and controller.resync_required:
            slicer.util.warningDisplay('命令坐标尚未同步。请先执行真实 HOME 并等待 HOMING DONE。')
            return False
        gate = getattr(self, '_gate_motion_attempt', None)
        if motion and gate is not None:
            deferred = gate(
                lambda command=command, plan=command_plan: self.send_serial_command(
                    command, asynchronous=asynchronous, command_plan=plan), command=command)
            if deferred is not None:
                return bool(deferred)
        context = getattr(self, '_audit_run_context', None) or {}
        if command_plan is not None and context:
            command_plan = replace(command_plan, run_id=str(context.get('run_id', command_plan.run_id)),
                                   session_id=str(context.get('experiment_session', command_plan.session_id)))
            self.last_command_plan = command_plan
        # All commands, including STOP, enter the worker before any finalization.
        # The transport atomically cancels the old token and queues STOP here.
        request_time = time.monotonic()
        success = controller.send(command, plan=command_plan)
        if normalized_command == 'STOP':
            self._audit_event('StopRequested', RequestMonoTime=request_time, Queued=bool(success),PhysicalStopConfirmed=None)
        if normalized_command in {'HOME', 'STOP'}:
            self._reset_physical_memory(normalized_command.lower())
        if normalized_command == 'STOP':
            self._open_loop_final_pending = False
            self._audit_start_action = None
            self.pending_command_state = None
            self.control_waiting_for_done = False
            control_timer = getattr(self, 'control_timer', None)
            if control_timer is not None:
                control_timer.stop()
            ukf = getattr(self, 'ukf', None)
            if ukf is not None:
                ukf.reset_state()
            if (getattr(self, 'calibration_in_progress', False)
                    and not getattr(self, '_serial_failure_in_progress', False)):
                self.finish_calibration(False, 'STOP requested')
            if hasattr(self, 'run_lifecycle'):
                self.run_lifecycle.invalidate()
            self._ensure_command_ledger().invalidate()
            self._settling_transaction = None
            if hasattr(self, 'goto_debounce_timer'):
                self.goto_debounce_timer.stop()
            cancel = getattr(self, '_cancel_final_sampling', None)
            if cancel is not None and not getattr(self, '_serial_failure_in_progress', False):
                cancel(reason='stop_requested')
            if not getattr(self, '_serial_failure_in_progress', False) and not getattr(self, '_defer_attempt_end', False):
                end = getattr(self, '_end_control_attempt', None)
                if end is not None:
                    end('aborted' if success else 'serial_failed', 'stop_requested')
            if hasattr(self, '_set_run_phase'):
                self._set_run_phase('RESYNC_REQUIRED', reason='stop_requested')
        if success:
            identifier, epoch = controller.last_submission_id, controller.connection_epoch
            txn = controller.transactions[identifier]
            txn.context.update(self._serial_transaction_context())
            if txn.kind == 'HOME':
                txn.context['timeout_s'] = float(getattr(self, 'home_command_timeout_s', 120.))
            if txn.kind in ('GOTO', 'HOME'):
                self.control_failure_reason = ''
                if not hasattr(self, '_motion_transaction_tokens'):
                    self._motion_transaction_tokens = {}
                self._motion_transaction_tokens[txn.context['mode']] = (epoch, identifier)
            self._serial_audit('Command', command_id=identifier, connection_epoch=epoch,
                               state='queued', payload=command,
                               ledger_quality=None if command_plan is None else command_plan.ledger_quality,
                               increment=None if command_plan is None else command_plan.increment,
                               host_mono_time=txn.queued_time)
            qt.QTimer.singleShot(int(float(getattr(self, 'serial_queue_timeout_s', 5.)) * 1000),
                                lambda: self._check_serial_transaction_timeout(epoch, identifier))
            if data_unavailable and normalized_command != 'STOP':
                self.ndi_dropout_accepted_motion_commands += 1
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(f"→ {command}")
        return success

    def init_serial_settings(self):
        if not SERIAL_AVAILABLE:
            if hasattr(self.ui, 'serialGroupBox'):
                self.ui.serialGroupBox.setEnabled(False)
                self.ui.serialGroupBox.setTitle("串口设置（未安装 pyserial）")
            return
        self.refresh_serial_ports()

    def refresh_serial_ports(self):
        if not SERIAL_AVAILABLE or not hasattr(self.ui, 'portComboBox'): return
        current_port_data = self.ui.portComboBox.currentData
        self.ui.portComboBox.clear()
        try:
            ports = serial.tools.list_ports.comports()
            for port in ports: self.ui.portComboBox.addItem(f"{port.device} - {port.description}", port.device)
            index = self.ui.portComboBox.findData(current_port_data)
            if index >= 0:
                self.ui.portComboBox.setCurrentIndex(index)
            elif self.ui.portComboBox.count > 0:
                self.ui.portComboBox.setCurrentIndex(0)
        except Exception as e:
            print(f"Failed to get serial ports: {e}")

    def onHomeButton(self):
        phase = getattr(getattr(self, 'run_lifecycle', None), 'phase', 'IDLE')
        resync_ready = phase in ('RESYNC_REQUIRED', 'FAULT') and not (
            getattr(self, 'control_active', False) or getattr(self, 'sweep_active', False)
            or self._sequence_busy() or getattr(self, 'pending_final_result', None) is not None
            or getattr(self, 'calibration_in_progress', False)
            or getattr(self, '_analysis_busy', False)
            or getattr(self, '_pose_sampler_active', False)
            or getattr(self, '_audit_start_event_id', None) is not None
            or getattr(self.serial_controller, 'active_motion_id', None) is not None)
        if phase not in ('FAULT', 'RESYNC_REQUIRED'):
            self._settle_stale_lifecycle('home_retry')
        if self._experiment_is_busy() and not resync_ready:
            slicer.util.warningDisplay("请先使用 STOP 停止当前运动或实验。")
            return
        # HOME is fire-and-forget at button-click time.  The firmware consumes
        # "HOME\n" and performs homing in its own blocking loop; Slicer must not
        # wait in serial.write() for that operation.
        if self.send_serial_command("HOME", asynchronous=True):
            if getattr(self, '_fixed_tool_reference', None):
                self._invalidate_fixed_base_frame()
            self._clear_pending_open_loop(clear_event_history=True)
            self.home_pressed = False
            if hasattr(self.ui, 'calibrateBaseToTipButton'):
                self.ui.calibrateBaseToTipButton.enabled = False
            self.is_motor_moving = True
            if hasattr(self.ui, 'logTextEdit'): self.ui.logTextEdit.append("已发送 HOME（回零）指令。")

    def onStopButton(self):
        self.onCancelAnalysisJobButton()
        self._pose_sampler_active = False
        """
        [安全急停]
        1. 强制停止软件层面的反馈控制循环
        2. 发送硬件层面的 STOP 指令
        """
        # --- 1. 先异步下发硬件 STOP，再做软件状态和文件清理 ---
        # This ordering guarantees that CSV/manifest work cannot delay the
        # physical stop request.
        if self.serial_controller and self.serial_controller.connected:
            self.send_serial_command("STOP")

        if hasattr(self, '_cancel_final_sampling'):
            self._cancel_final_sampling('emergency_stop')
        if hasattr(self, '_end_control_attempt'):
            self._end_control_attempt('aborted', 'emergency_stop')
        if getattr(self, 'calibration_in_progress', False):
            self.finish_calibration(False, 'emergency_stop')
        self.waiting_for_calibration_move = False
        self.waiting_for_calibration_return_home = False
        self.waiting_for_dz_move = False

        # --- 2. 软件急停：关掉所有可能继续下发命令的定时器 ---
        if getattr(self, 'sweep_active', False):
            self._record_gpr_session_manifest('aborted', 'emergency_stop')
        self.sweep_active = False
        self.sweep_waiting_for_done = False
        if self._sequence_busy():
            self._abort_target_sequence("紧急停止", send_stop=False)
        self._clear_pending_open_loop(clear_event_history=True)
        self.is_motor_moving = False
        self.home_pressed = False
        if self.control_active:
            # STOP was already queued above; avoid sending it twice.
            self.stop_feedback_control(hardware_stop=False)
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append("!!! 紧急停止：反馈控制已强制关闭 !!!")
        else:
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append("已发送 STOP（停止）指令。")

        # A finished trial leaves the lifecycle in EXPORTING; STOP must also
        # clear that residual phase, otherwise HOME stays blocked forever.
        self._settle_stale_lifecycle('operator_stop')

    def onSerialConnectButton(self):
        if not SERIAL_AVAILABLE:
            slicer.util.warningDisplay("未安装 pyserial 库，串口功能不可用。")
            return
        if self.serial_controller and self.serial_controller.connected:
            self.disconnect_serial()
        else:
            self.connect_serial()

    def connect_serial(self):
        """连接串口"""
        if not hasattr(self.ui, 'portComboBox') or not hasattr(self.ui, 'baudComboBox'):
            return

        # 获取选择的端口（从itemData中获取实际端口名）
        port_index = self.ui.portComboBox.currentIndex
        if port_index < 0:
            slicer.util.warningDisplay("请选择串口")
            return

        port = self.ui.portComboBox.itemData(port_index)
        baud_rate = int(self.ui.baudComboBox.currentText)

        if not port:
            slicer.util.warningDisplay("请选择串口")
            return

        if self.serial_controller.open(port, baud_rate):
            self.partial_serial_buffer = ''
            self._settling_transaction = None
            self._ensure_command_ledger()
            self._reset_physical_memory('serial_connected')
            if hasattr(self.ui, 'connectButton'):
                self.ui.connectButton.text = "断开串口"
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(f"串口 {port} ({baud_rate}) 连接成功")
            print(f"串口 {port} ({baud_rate}) 连接成功")
        else:
            slicer.util.errorDisplay(f"无法连接串口 {port}")
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(f"无法连接串口 {port}")

    def disconnect_serial(self):
        self._settling_transaction = None
        if hasattr(self, 'goto_debounce_timer'):
            self.goto_debounce_timer.stop()
        if hasattr(self, '_cancel_final_sampling'):
            self._cancel_final_sampling('serial_disconnected')
        if hasattr(self, '_end_control_attempt'):
            self._end_control_attempt('serial_failed', 'serial_disconnected')
        self._ensure_command_ledger().invalidate()
        if getattr(self, 'control_active', False):
            self.stop_feedback_control(hardware_stop=True)
        """断开串口连接"""
        if getattr(self, 'sweep_active', False):
            self._record_gpr_session_manifest('aborted', 'serial_disconnected')
        self.sweep_active = False
        self.sweep_waiting_for_done = False
        if self._sequence_busy():
            self._abort_target_sequence("串口断开", send_stop=False)
        self._clear_pending_open_loop(clear_event_history=True)
        self.is_motor_moving = False
        self.home_pressed = False
        self.serial_controller.close()
        self.partial_serial_buffer = ''
        if hasattr(self.ui, 'connectButton'):
            self.ui.connectButton.text = "连接串口"
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append("串口已断开")
        print("串口已断开")

    def read_serial_data(self):
        controller = self.serial_controller
        if not controller:
            return
        # Only this Qt callback consumes worker results and touches runtime state.
        self._consume_serial_write_results()
        if not controller.connected:
            return
        epoch = controller.connection_epoch
        prior_active = controller.active_motion_id
        data = controller.read()
        if controller.read_error:
            reason, controller.read_error = controller.read_error, ''
            if prior_active is not None:
                self._consume_serial_write_results()
            elif getattr(self, '_handled_serial_read_error_epoch', None) != epoch:
                self._serial_motion_failed('serial_read_error:' + reason)
            self._handled_serial_read_error_epoch = epoch
            return
        if not data:
            return
        self.partial_serial_buffer += data
        lines = self.partial_serial_buffer.split('\n')
        self.partial_serial_buffer = lines[-1]
        for line in lines[:-1]:
            line = line.strip()
            if not line:
                continue
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(f"← {line}")
            if line in ('GOTO DONE', 'HOMING DONE'):
                txn = controller.note_done('HOME' if line == 'HOMING DONE' else 'GOTO',
                                           connection_epoch=epoch)
                if txn is not None:
                    self._handle_serial_motion_done(txn)
                elif controller.resync_required and not controller.deferred_done_pending('HOME' if line == 'HOMING DONE' else 'GOTO'):
                    self._serial_audit('Done', connection_epoch=epoch,
                                       accepted=False, reason='unmatched_legacy_done', payload=line)
                    self._serial_motion_failed('unmatched_legacy_done')
                continue
            if line.startswith(('GOTO DONE', 'HOMING DONE')):
                identifier = controller.active_motion_id
                if identifier is not None:
                    controller.timeout(identifier, 'unsupported_done_identity')
                    self._consume_serial_write_results()
                else:
                    self._serial_motion_failed('unsupported_done_identity')
                controller.resync_required = True
                continue
            if line.upper().startswith('STOP'):
                expected_stop=controller.note_stop_ack(connection_epoch=epoch)
                if expected_stop is not None:
                    self._audit_event('StopAcknowledged', AckMonoTime=time.monotonic(),PhysicalStopConfirmed=None)
                    self._serial_audit('StopAcknowledged',command_id=expected_stop.command_id,
                                       connection_epoch=epoch,payload=line)
                    continue
            if ('STOP' in line.upper() or 'ERROR' in line.upper() or 'ERR:' in line.upper() or '超出限位范围' in line):
                identifier = controller.active_motion_id
                if identifier is not None:
                    controller.timeout(identifier, f'hardware:{line}')
                controller.resync_required = True
                self._consume_serial_write_results()
                self._serial_motion_failed(f'hardware:{line}')
                if (getattr(self, 'waiting_for_calibration_move', False)
                        or getattr(self, 'waiting_for_calibration_return_home', False)):
                    self.finish_calibration(success=False, reason=f'Received: {line}')

    def onCalibrateButton(self):
        if not self._guard_runtime_mutation('标定 Base Frame'): return
        if getattr(self, '_fixed_tool_reference', None) and not (
                self.serial_controller and self.serial_controller.connected and self.home_pressed
                and not self.serial_controller.resync_required):
            slicer.util.warningDisplay('请先连接串口并完成真实 HOME，再标定 Base Frame。'); return
        if not self.tracker or not self.base_to_tip_is_calibrated or not self._latest_ndi_frame_is_fresh():
            slicer.util.warningDisplay('需要有效的 X 标定与新鲜 NDI 帧。'); return
        self.calibration_in_progress = True
        state = np.asarray(self.current_axis_state, float).copy()
        fixed_reference = getattr(self, '_fixed_tool_reference', None)
        request_token = getattr(getattr(self, 'run_lifecycle', None), 'token', None)
        controller_epoch = getattr(self.serial_controller, 'connection_epoch', None)
        X = (np.asarray(fixed_reference['X'], float).copy() if fixed_reference
             else matrix_array(self.base_to_tip_calibration))
        geometry = fixed_reference['geometry'] if fixed_reference else geometry_config
        def finished(matrix):
            self.calibration_in_progress = False
            if matrix is None:
                slicer.util.warningDisplay('Base Frame 采样不足，原标定未更改。'); return
            try:
                if fixed_reference and (
                        getattr(self, '_fixed_tool_reference', None) is not fixed_reference
                        or getattr(getattr(self, 'run_lifecycle', None), 'token', None) != request_token
                        or not self.serial_controller or not self.serial_controller.connected
                        or getattr(self.serial_controller, 'connection_epoch', None) != controller_epoch
                        or self.serial_controller.resync_required or not self.home_pressed
                        or not self._latest_ndi_frame_is_fresh() or self._experiment_is_busy()
                        or getattr(self, 'is_motor_moving', False)
                        or not np.array_equal(np.asarray(self.current_axis_state, float), state)):
                    raise ValueError('采样期间设备或跟踪状态变化，未应用 Base Frame；请恢复后重新采样。')
                Y = base_frame_from_pose(matrix_array(matrix), X, platform_pose(state, geometry))
                metadata = dict(self.calibration_metadata, base_frame_method='Y=A@inverse(X)@inverse(B_current)')
                metadata.update(base_frame_sampled_wall_time=time.time(), base_frame_state_cmd=state.tolist())
                status = self.calibration_validation_status
                if fixed_reference:
                    metadata.update(fixed_reference['metadata'])
                    metadata['base_frame_acceptance'] = 'fresh_pose_sample_with_operator_fixed_X'
                    status = 'operator_fixed_tool'
                self._commit_calibration_candidate(X, Y, geometry, metadata, status)
                self._base_frame_calibrated_this_start = True
                if hasattr(self.ui,'calibrationStatusLabel'):
                    self.ui.calibrationStatusLabel.text='Base Frame 已保存并应用（本次启动）'
                if fixed_reference:
                    self._refresh_fixed_tool_ui()
            except Exception as exc: slicer.util.errorDisplay('Base Frame 未提交：'+str(exc))
        self._collect_pose_async(finished)

    def get_averaged_world_to_tip_transform(self, samples=100, delay_ms=20):
        if not self.tracker:
            return None
        target_samples = max(int(samples), 1)
        delay_s = max(float(delay_ms) / 1000.0, 0.001)
        expected_frame_period = max(float(getattr(self, 'update_interval', 0.016)), 0.001)
        deadline = time.monotonic() + max(
            2.0,
            target_samples * max(delay_s, expected_frame_period) * 2.5,
        )
        sum_translation = np.zeros(3)
        rotation_matrices = []
        valid_samples = 0
        temp_transform = vtk.vtkTransform()
        last_sample_key = None

        while valid_samples < target_samples and time.monotonic() < deadline:
            slicer.app.processEvents()
            frame_id = int(getattr(self, 'latest_ndi_frame_id', -1))
            receive_time = float(
                getattr(self, 'latest_ndi_receive_monotonic', np.nan)
            )
            frame_age = time.monotonic() - receive_time
            freshness_limit = max(
                float(getattr(self, 'gpr_max_ndi_frame_age_s', 0.075)),
                3.0 * expected_frame_period,
            )
            sample_key = (
                ('frame', frame_id)
                if frame_id >= 0
                else ('receive', receive_time)
            )
            if (
                getattr(self, 'missing_detection_counter', 0) != 0
                or not np.isfinite(receive_time)
                or frame_age < 0.0
                or frame_age > freshness_limit
                or sample_key == last_sample_key
            ):
                time.sleep(delay_s)
                continue

            matrix_vtk = self.calculate_latest_raw_world_to_tip_transform()
            if matrix_vtk is None:
                time.sleep(delay_s)
                continue

            temp_transform.SetMatrix(matrix_vtk)
            translation = np.array(temp_transform.GetPosition())
            sum_translation += translation

            R_i = np.eye(3)
            for r in range(3):
                for c in range(3): R_i[r, c] = matrix_vtk.GetElement(r, c)
            rotation_matrices.append(R_i)
            valid_samples += 1
            last_sample_key = sample_key
            if valid_samples < target_samples:
                time.sleep(delay_s)

        minimum_required = max(1, int(math.ceil(0.8 * target_samples)))
        if valid_samples < minimum_required:
            print(
                'NDI averaging rejected: only '
                f'{valid_samples}/{target_samples} unique fresh frames received'
            )
            return None
        avg_translation = sum_translation / valid_samples
        M = np.zeros((3, 3))
        for R_i in rotation_matrices: M += R_i

        try:
            U, S, Vh = np.linalg.svd(M)
        except np.linalg.LinAlgError:
            return None

        avg_rotation = U @ Vh
        if np.linalg.det(avg_rotation) < 0:
            Vh_prime = Vh.copy();
            Vh_prime[2, :] *= -1
            avg_rotation = U @ Vh_prime

        avg_matrix_vtk = vtk.vtkMatrix4x4()
        avg_matrix_vtk.Identity()
        for r in range(3):
            for c in range(3): avg_matrix_vtk.SetElement(r, c, avg_rotation[r, c])
        for r in range(3): avg_matrix_vtk.SetElement(r, 3, avg_translation[r])
        return avg_matrix_vtk

    def onConnectNDIButton(self):
        if not NDI_AVAILABLE: slicer.util.warningDisplay("sksurgerynditracker not installed."); return
        if self.tracker is None:
            self.connectNDI()
        else:
            self.disconnectNDI()

    def connectNDI(self):
        try:
            self.ui.connectNDIButton.text = "正在连接NDI……"
            self.ui.connectNDIButton.enabled = False

            scriptDirectory = os.path.dirname(os.path.abspath(__file__))

            rom_file = os.path.join(scriptDirectory, 'ProbeA.rom')
            head_rom_file = os.path.join(scriptDirectory, 'head.rom')

            # 变换矩阵文件
            ReferenceToRas_path = os.path.join(scriptDirectory, 'ReferenceToRas.h5')
            TipToTool_path = os.path.join(scriptDirectory, 'TipToTool.h5')
            if not os.path.exists(TipToTool_path):
                raise ValueError('缺少 TipToTool.h5；必须提供有效的固定工具标定后才能连接并进行正式实验。')
            ProbeAToTool_path = os.path.join(scriptDirectory, 'ProbeAToTool.h5')

            # 模型文件
            ProbeA_path = os.path.join(scriptDirectory, 'ProbeA.stl')
            Head_path = os.path.join(scriptDirectory, 'skin.vtk')  # [新增]

            # --- 2. 初始化 Tracker ---
            if not os.path.exists(rom_file):
                slicer.util.errorDisplay(f"找不到 ROM 文件: {rom_file}\n请确保文件在模块目录下。")
                self.ui.connectNDIButton.enabled = True
                self.ui.connectNDIButton.text = "连接NDI设备"
                return

            if not os.path.exists(head_rom_file):
                slicer.util.errorDisplay(
                    f"Missing skull rigid-body ROM: {head_rom_file}\n"
                    "Place head.rom in the same directory as module1.py."
                )
                self.ui.connectNDIButton.enabled = True
                self.ui.connectNDIButton.text = "连接NDI设备"
                return

            SETTINGS = {"tracker type": "vega", "ip address": "169.254.25.232", "port": 8765,
                        "romfiles": [rom_file, head_rom_file]}

            self.tracker = NDITracker(SETTINGS)
            self.tracker.start_tracking()
            self._resolve_ndi_tool_indices(rom_file, head_rom_file)
            self.head_tracking_matrix_buffer = []
            self.latest_raw_head_matrix = None
            self.latest_filtered_head_matrix = None
            self.latest_head_frame_id = -1
            self.latest_head_receive_monotonic = np.nan
            self.head_tracking_visible = False
            self.head_missing_detection_counter = 0

            # --- 3. 创建核心变换节点 ---
            self.transform_node = slicer.mrmlScene.GetFirstNodeByName('NDITrackerTransform')
            if not self.transform_node:
                self.transform_node = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLLinearTransformNode',
                                                                         'NDITrackerTransform')

            # --- 4. 设置 TipToTool (优先加载文件，否则用默认值) ---
            try:
                existing_node = slicer.util.getNode('TipToTool')
                if existing_node: slicer.mrmlScene.RemoveNode(existing_node)
            except:
                pass

            TipToTool_TransformNode = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLLinearTransformNode', 'TipToTool')

            if os.path.exists(TipToTool_path):
                loaded_tip = slicer.util.loadTransform(TipToTool_path)
                mat = vtk.vtkMatrix4x4()
                loaded_tip.GetMatrixTransformToParent(mat)
                validate_rigid(matrix_array(mat), 'TipToTool.h5')
                TipToTool_TransformNode.SetMatrixTransformToParent(mat)
                slicer.mrmlScene.RemoveNode(loaded_tip)
                print("已加载 TipToTool.h5")
            else:
                raise ValueError('TipToTool.h5 disappeared during connection; tracking remains unready')

            TipToTool_TransformNode.SetAndObserveTransformNodeID(self.transform_node.GetID())

            # --- 5. 加载 ReferenceToRas (配准变换) ---
            # 这是让虚拟模型与现实世界对齐的关键
            if os.path.exists(ReferenceToRas_path):
                ReferenceToRas_Node = slicer.util.loadTransform(ReferenceToRas_path)
                if ReferenceToRas_Node:
                    ReferenceToRas_Node.SetName('ReferenceToRas')
                    self.transform_node.SetAndObserveTransformNodeID(ReferenceToRas_Node.GetID())
                    print("已加载 ReferenceToRas.h5")
            else:
                print(f"警告: 未找到 {ReferenceToRas_path}，请先执行配准。")

            # --- 6. 加载 Head 模型 (skin.vtk) [本次修复重点] ---
            if os.path.exists(Head_path):
                headNode = slicer.util.loadModel(Head_path)
                if headNode:
                    headNode.SetName('Head')
                    headNode.GetDisplayNode().SetColor(0.85, 0.75, 0.65)  # 肤色
                    headNode.GetDisplayNode().SetOpacity(0.6)
                    self._ensure_head_tracking_nodes(headNode)
                    self.bspTree = None
                    print("已加载 Head 模型 (skin.vtk)")
            else:
                slicer.util.warningDisplay(f"未找到头部模型: {Head_path}")

            # --- 7. 加载探针修正与模型 ---
            ProbeAToTool_Node = None
            if os.path.exists(ProbeAToTool_path):
                ProbeAToTool_Node = slicer.util.loadTransform(ProbeAToTool_path)
                if ProbeAToTool_Node:
                    ProbeAToTool_Node.SetName('ProbeAToTool')
                    ProbeAToTool_Node.SetAndObserveTransformNodeID(TipToTool_TransformNode.GetID())

            if os.path.exists(ProbeA_path):
                probeModelNode = slicer.util.loadModel(ProbeA_path)
                if probeModelNode:
                    probeModelNode.SetName('ProbeA')
                    # 挂载逻辑
                    if ProbeAToTool_Node:
                        probeModelNode.SetAndObserveTransformNodeID(ProbeAToTool_Node.GetID())
                    else:
                        probeModelNode.SetAndObserveTransformNodeID(TipToTool_TransformNode.GetID())
                    probeModelNode.GetDisplayNode().SetColor(1, 1, 0)  # 黄色

            # --- 启动定时器 ---
            self.timer = qt.QTimer()
            self.timer.setInterval(int(self.update_interval * 1000))
            self.timer.timeout.connect(self.update_transform)
            self.timer.start()

            self.ui.connectNDIButton.text = "断开NDI设备"
            self.ui.connectNDIButton.enabled = True
            self._update_head_binding_button_state()

        except Exception as e:
            slicer.util.errorDisplay(f"NDI 连接失败: {e}")
            if self.tracker: self.tracker.close(); self.tracker = None
            self.ui.connectNDIButton.text = "连接NDI设备"
            self.ui.connectNDIButton.enabled = True
            self._update_head_binding_button_state()

    def _setup_head_binding_button(self):
        if self.bind_head_tracker_button is not None:
            return
        if not hasattr(self, 'ui_reg') or not hasattr(self.ui_reg, 'groupBox_Actions'):
            return
        actions_layout = self.ui_reg.groupBox_Actions.layout()
        if actions_layout is None:
            return
        button = qt.QPushButton("绑定头骨反光球组")
        button.setObjectName("bindHeadTrackerButton")
        button.setToolTip(
            "使用当前场景中已加载的 ReferenceToRas，记录 head.rom 与头骨模型的固定关系。"
        )
        button.connect('clicked(bool)', self.onBindHeadTrackerButton)
        actions_layout.addWidget(button)
        self.bind_head_tracker_button = button
        self._update_head_binding_button_state()

    def _update_head_binding_button_state(self):
        button = self.bind_head_tracker_button
        if button is None:
            return
        tracker_ready = self.tracker is not None
        registration_ready = (
            slicer.mrmlScene.GetFirstNodeByName('ReferenceToRas') is not None
        )
        if self.head_tracking_registered:
            button.text = "头骨已绑定（点击重新绑定）"
            button.enabled = bool(tracker_ready and registration_ready)
            button.styleSheet = "color: green; font-weight: bold;"
        elif tracker_ready and registration_ready:
            button.text = "绑定头骨反光球组"
            button.enabled = True
            button.styleSheet = "color: #1f5d8f; font-weight: bold;"
        elif not tracker_ready:
            button.text = "请先连接 NDI"
            button.enabled = False
            button.styleSheet = ""
        else:
            button.text = "未加载 ReferenceToRas"
            button.enabled = False
            button.styleSheet = ""

    def _invalidate_head_binding(self, reset_motion=True):
        self.head_reference_pose_ras = None
        self.head_model_to_marker_matrix = None
        self.head_tracking_registered = False
        if reset_motion and self.head_motion_transform_node is not None:
            identity = vtk.vtkMatrix4x4()
            identity.Identity()
            self.head_motion_transform_node.SetMatrixTransformToParent(identity)
        self._update_head_binding_button_state()

    def onBindHeadTrackerButton(self, checked=False):
        if not self._guard_runtime_mutation('头骨反光球重新绑定'):
            return
        if self.tracker is None:
            slicer.util.warningDisplay("请先连接 NDI，并确认 head.rom 可见。")
            return
        if slicer.mrmlScene.GetFirstNodeByName('ReferenceToRas') is None:
            slicer.util.warningDisplay(
                "未加载 ReferenceToRas。请确认模块目录中存在已经保存的 "
                "ReferenceToRas.h5，或重新执行三点配准。"
            )
            return
        if self._capture_head_reference_pose():
            self._update_head_binding_button_state()
            slicer.util.infoDisplay(
                "头骨绑定完成。\n"
                "现在 Head 模型、目标点和目标方向将随 head.rom 实时更新。"
            )

    def _append_head_tracking_log(self, message):
        text = f"[Head tracking] {message}"
        print(text)
        if hasattr(self, 'ui') and hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(text)

    @staticmethod
    def _valid_ndi_rigid_matrix(matrix):
        try:
            array = np.asarray(matrix, dtype=float)
            return array.shape == (4, 4) and bool(np.all(np.isfinite(array)))
        except Exception:
            return False

    @staticmethod
    def _tracker_value_at(values, index, default):
        try:
            if values is None or index < 0 or index >= len(values):
                return default
            return values[index]
        except Exception:
            return default

    @staticmethod
    def _rigid_average(matrices):
        averaged = np.mean(np.asarray(matrices, dtype=float), axis=0)
        rotation_u, _, rotation_vh = np.linalg.svd(averaged[:3, :3])
        rotation = rotation_u @ rotation_vh
        if np.linalg.det(rotation) < 0:
            rotation_vh[-1, :] *= -1.0
            rotation = rotation_u @ rotation_vh
        averaged[:3, :3] = rotation
        averaged[3, :] = [0.0, 0.0, 0.0, 1.0]
        return averaged

    @staticmethod
    def _numpy_to_vtk_matrix(array):
        matrix = vtk.vtkMatrix4x4()
        matrix.Identity()
        values = np.asarray(array, dtype=float).reshape(4, 4)
        for row in range(4):
            for column in range(4):
                matrix.SetElement(row, column, float(values[row, column]))
        return matrix

    def _resolve_ndi_tool_indices(self, probe_rom_file, head_rom_file):
        """Map the two ROM paths to the descriptor order returned by NDITracker."""
        probe_target = os.path.normcase(os.path.abspath(probe_rom_file))
        head_target = os.path.normcase(os.path.abspath(head_rom_file))
        probe_index = None
        head_index = None
        descriptions = []
        try:
            _, descriptions = self.tracker.get_tool_descriptions()
            for index, description in enumerate(descriptions):
                if isinstance(description, bytes):
                    description = description.decode(errors='replace')
                candidate = os.path.normcase(os.path.abspath(str(description)))
                if candidate == probe_target:
                    probe_index = index
                if candidate == head_target:
                    head_index = index
        except Exception as exc:
            self._append_head_tracking_log(
                f"Could not query tool descriptions; using ROM order: {exc}"
            )

        # sksurgerynditracker preserves the configuration ROM order.  Keep
        # that documented fallback, but reject an impossible duplicate index.
        self.ndi_probe_tool_index = 0 if probe_index is None else int(probe_index)
        self.ndi_head_tool_index = 1 if head_index is None else int(head_index)
        if self.ndi_probe_tool_index == self.ndi_head_tool_index:
            raise RuntimeError("ProbeA.rom and head.rom resolved to the same NDI tool index.")
        self._append_head_tracking_log(
            "ROM mapping: ProbeA index={}, head index={}, descriptions={}".format(
                self.ndi_probe_tool_index,
                self.ndi_head_tool_index,
                [os.path.basename(str(value)) for value in descriptions],
            )
        )

    def _reference_to_ras_array(self):
        matrix = vtk.vtkMatrix4x4()
        matrix.Identity()
        reference_node = slicer.mrmlScene.GetFirstNodeByName('ReferenceToRas')
        if reference_node:
            reference_node.GetMatrixTransformToParent(matrix)
        return self.vtk_to_numpy(matrix)

    def _ensure_head_tracking_nodes(self, head_node=None):
        self.head_tracker_transform_node = slicer.mrmlScene.GetFirstNodeByName(
            'NDIHeadTrackerTransform'
        )
        if not self.head_tracker_transform_node:
            self.head_tracker_transform_node = slicer.mrmlScene.AddNewNodeByClass(
                'vtkMRMLLinearTransformNode', 'NDIHeadTrackerTransform'
            )

        reference_node = slicer.mrmlScene.GetFirstNodeByName('ReferenceToRas')
        if (
            reference_node
            and self.head_tracker_transform_node.GetTransformNodeID()
            != reference_node.GetID()
        ):
            self.head_tracker_transform_node.SetAndObserveTransformNodeID(
                reference_node.GetID()
            )

        self.head_motion_transform_node = slicer.mrmlScene.GetFirstNodeByName(
            'HeadMotionTransform'
        )
        if not self.head_motion_transform_node:
            self.head_motion_transform_node = slicer.mrmlScene.AddNewNodeByClass(
                'vtkMRMLLinearTransformNode', 'HeadMotionTransform'
            )
            identity = vtk.vtkMatrix4x4()
            identity.Identity()
            self.head_motion_transform_node.SetMatrixTransformToParent(identity)

        if head_node is None:
            head_node = slicer.mrmlScene.GetFirstNodeByName('Head')
        if (
            head_node
            and head_node.GetTransformNodeID()
            != self.head_motion_transform_node.GetID()
        ):
            head_node.SetAndObserveTransformNodeID(
                self.head_motion_transform_node.GetID()
            )
        return head_node is not None

    @staticmethod
    def _get_markup_point_world(node, index):
        point = [0.0, 0.0, 0.0]
        if hasattr(node, 'GetNthControlPointPositionWorld'):
            node.GetNthControlPointPositionWorld(index, point)
        else:
            node.GetNthControlPointPosition(index, point)
            parent = node.GetParentTransformNode()
            if parent:
                matrix = vtk.vtkMatrix4x4()
                parent.GetMatrixTransformToWorld(matrix)
                point = list(matrix.MultiplyPoint([*point, 1.0])[:3])
        return np.asarray(point, dtype=float)

    @staticmethod
    def _set_markup_point_world(node, index, point):
        values = [float(value) for value in np.asarray(point, dtype=float).reshape(3)]
        if hasattr(node, 'SetNthControlPointPositionWorld'):
            node.SetNthControlPointPositionWorld(index, values)
            return
        parent = node.GetParentTransformNode()
        if parent:
            matrix = vtk.vtkMatrix4x4()
            parent.GetMatrixTransformToWorld(matrix)
            inverse = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Invert(matrix, inverse)
            values = list(inverse.MultiplyPoint([*values, 1.0])[:3])
        node.SetNthControlPointPosition(index, values)

    def _bind_markup_node_to_head_motion(self, node):
        """Bind a target markup to the skull while preserving its RAS pose."""
        if node is None:
            return None
        self._ensure_head_tracking_nodes()
        transform_id = self.head_motion_transform_node.GetID()
        if node.GetTransformNodeID() == transform_id:
            return node
        world_points = [
            self._get_markup_point_world(node, index)
            for index in range(node.GetNumberOfControlPoints())
        ]
        previous_guard = self.head_bound_target_refresh_active
        self.head_bound_target_refresh_active = True
        try:
            node.SetAndObserveTransformNodeID(transform_id)
            for index, point in enumerate(world_points):
                self._set_markup_point_world(node, index, point)
        finally:
            self.head_bound_target_refresh_active = previous_guard
        return node

    def _bind_existing_targets_to_head(self):
        names = (
            'TargetVectorLine',
            'TargetPosPoint',
            'TargetSequencePoints',
            'SequencePath_Target',
        )
        for name in names:
            node = slicer.mrmlScene.GetFirstNodeByName(name)
            if node:
                self._bind_markup_node_to_head_motion(node)

    def _refresh_head_bound_targets(self):
        """Recompute current target point/direction after one skull pose update."""
        if self.head_bound_target_refresh_active:
            return
        self.head_bound_target_refresh_active = True
        try:
            now = time.monotonic()
            update_ui = (
                now - float(self.head_bound_target_ui_last_monotonic)
                >= float(self.head_bound_target_ui_interval_s)
            )
            line_node = self.vector_line_node
            if line_node is None:
                line_node = slicer.mrmlScene.GetFirstNodeByName('TargetVectorLine')
            if line_node and line_node.GetNumberOfControlPoints() >= 2:
                p1_ras = self._get_markup_point_world(line_node, 0)
                p2_ras = self._get_markup_point_world(line_node, 1)
                p1_world = self.convert_point_ras_to_world(p1_ras)
                p2_world = self.convert_point_ras_to_world(p2_ras)
                vector_world = p2_world - p1_world
                norm = float(np.linalg.norm(vector_world))
                if np.isfinite(norm) and norm > 1e-8:
                    direction_world = vector_world / norm
                    self.target_pose_world = {
                        'pos': p1_world.copy(),
                        'dir': direction_world.copy(),
                    }
                    if update_ui and hasattr(self.ui, 'vector1Edit'):
                        self.updating_ui = True
                        try:
                            self.ui.vector1Edit.setText(
                                f"{p1_world[0]:.3f} {p1_world[1]:.3f} "
                                f"{p1_world[2]:.3f}"
                            )
                            if hasattr(self.ui, 'vector2Edit'):
                                self.ui.vector2Edit.setText(
                                    f"{direction_world[0]:.6f} "
                                    f"{direction_world[1]:.6f} "
                                    f"{direction_world[2]:.6f}"
                                )
                        finally:
                            self.updating_ui = False

            if update_ui and self.target_sequence_node is not None:
                self._refresh_target_sequence_cache()
            if update_ui:
                self.head_bound_target_ui_last_monotonic = now
        finally:
            self.head_bound_target_refresh_active = False

    def _update_head_tracking_frame(
        self, raw_matrix, frame_id=-1, receive_monotonic=None, quality=np.nan
    ):
        if not self._head_follow_rigid_pose_valid(raw_matrix):
            self.head_missing_detection_counter += 1
            if (
                self.head_tracking_visible
                and self.head_missing_detection_counter >= self.missing_threshold
            ):
                self.head_tracking_visible = False
                self._append_head_tracking_log(
                    "head.rom is no longer visible; holding the last skull pose."
                )
            return False

        self.head_missing_detection_counter = 0
        if not self.head_tracking_visible:
            self.head_tracking_visible = True
            self._append_head_tracking_log("head.rom tracking acquired.")

        if frame_id >= 0 and frame_id == int(self.latest_head_frame_id):
            return True

        raw_array = np.asarray(raw_matrix, dtype=float).copy()
        self.head_tracking_matrix_buffer.append(raw_array)
        window = 3 if getattr(self, 'head_follow_active', False) else 10
        self.head_tracking_matrix_buffer = self.head_tracking_matrix_buffer[-window:]
        filtered_array = self._rigid_average(self.head_tracking_matrix_buffer)

        self.latest_raw_head_matrix = raw_array
        self.latest_filtered_head_matrix = filtered_array
        self.latest_head_frame_id = int(frame_id)
        self.latest_head_receive_monotonic = float(
            time.monotonic() if receive_monotonic is None else receive_monotonic
        )
        try:
            self.latest_head_quality = float(quality)
        except Exception:
            self.latest_head_quality = np.nan

        self._ensure_head_tracking_nodes()
        self.head_tracker_transform_node.SetMatrixTransformToParent(
            self._numpy_to_vtk_matrix(filtered_array)
        )

        if self.head_tracking_registered and self.head_model_to_marker_matrix is not None:
            motion = (
                self._reference_to_ras_array()
                @ filtered_array
                @ self.head_model_to_marker_matrix
            )
            previous_guard = self.head_bound_target_refresh_active
            self.head_bound_target_refresh_active = True
            try:
                self.head_motion_transform_node.SetMatrixTransformToParent(
                    self._numpy_to_vtk_matrix(motion)
                )
            finally:
                self.head_bound_target_refresh_active = previous_guard
            self._refresh_head_bound_targets()
        return True

    def _capture_head_reference_pose(self):
        """Latch the fixed model-to-head-marker transform on explicit user request."""
        if not self._valid_ndi_rigid_matrix(self.latest_filtered_head_matrix):
            slicer.util.warningDisplay(
                "head.rom 当前不可见。请保持头骨反光球组可见，"
                "然后重新点击“绑定头骨反光球组”。"
            )
            return False
        frame_age = time.monotonic() - float(self.latest_head_receive_monotonic)
        if not np.isfinite(frame_age) or frame_age > 0.5:
            slicer.util.warningDisplay(
                "head.rom 的最新位姿已经过期。请保持头骨反光球组可见，"
                "然后重新点击“绑定头骨反光球组”。"
            )
            return False
        if not self._ensure_head_tracking_nodes():
            slicer.util.warningDisplay("The Head model is not loaded.")
            return False

        head_pose_ras = (
            self._reference_to_ras_array()
            @ np.asarray(self.latest_filtered_head_matrix, dtype=float)
        )
        try:
            model_to_marker = np.linalg.inv(head_pose_ras)
        except np.linalg.LinAlgError:
            slicer.util.errorDisplay("The captured head.rom pose is singular.")
            return False

        self.head_reference_pose_ras = head_pose_ras.copy()
        self.head_model_to_marker_matrix = model_to_marker
        self.head_tracking_registered = True
        identity = vtk.vtkMatrix4x4()
        identity.Identity()
        self.head_motion_transform_node.SetMatrixTransformToParent(identity)
        self._bind_existing_targets_to_head()
        self._refresh_head_bound_targets()
        self._append_head_tracking_log(
            "Captured head.rom reference at frame {}. The Head model will now "
            "follow skull rigid-body motion.".format(self.latest_head_frame_id)
        )
        return True

    def disconnectNDI(self):
        if getattr(self, 'head_follow_active', False):
            self._stop_continuous_head_follow('tracking_lost', 'NDI已断开')
        if self._ndi_dropout_data_unavailable():
            if self.ndi_dropout_active:
                self._finish_ndi_dropout_suppression(
                    time.time(), time.monotonic(), 'ndi_disconnected'
                )
            self._write_ndi_dropout_event('ndi_disconnected_without_recovery')
            self.ndi_dropout_active = False
            self.ndi_dropout_waiting_recovery = False
            if self.ndi_dropout_watchdog_timer:
                self.ndi_dropout_watchdog_timer.stop()
            self._update_ndi_dropout_ui()
        if self.tracker:
            if hasattr(self, 'timer'): self.timer.stop()
            try:
                self.tracker.stop_tracking()
                self.tracker.close()
            except Exception:
                pass
            self.tracker = None
        self.latest_ndi_frame_id = -1
        self.latest_ndi_timestamp = np.nan
        self.latest_ndi_receive_time = np.nan
        self.latest_ndi_receive_monotonic = np.nan
        self.latest_ndi_quality = np.nan
        self.latest_raw_ndi_matrix = None
        self.raw_ndi_frame_id = -1
        self.raw_ndi_timestamp = np.nan
        self.raw_ndi_receive_time = np.nan
        self.raw_ndi_receive_monotonic = np.nan
        self.raw_ndi_quality = np.nan
        self.raw_ndi_matrix = None
        self.tracking_matrix_buffer = []
        self.latest_raw_head_matrix = None
        self.latest_filtered_head_matrix = None
        self.latest_head_frame_id = -1
        self.latest_head_receive_monotonic = np.nan
        self.latest_head_quality = np.nan
        self.head_tracking_matrix_buffer = []
        self.head_reference_pose_ras = None
        self.head_model_to_marker_matrix = None
        self.head_tracking_registered = False
        self.head_tracking_visible = False
        self.head_missing_detection_counter = 0
        self.head_tracker_transform_node = None
        self.head_motion_transform_node = None
        self.bspTree = None
        self._update_head_binding_button_state()
        self.ui.connectNDIButton.text = "连接NDI设备"

        # --- 清理所有相关节点 ---
        nodes_to_delete = [
            'ProbeA',
            'Head',  # 这里会删除刚才加载的 skin.vtk 节点
            'ProbeAToTool',
            'TipToTool',
            'NDITrackerTransform',
            'NDIHeadTrackerTransform',
            'HeadMotionTransform',
            'ReferenceToRas'
        ]

        for node_name in nodes_to_delete:
            try:
                node = slicer.mrmlScene.GetFirstNodeByName(node_name)
                if node:
                    slicer.mrmlScene.RemoveNode(node)
            except Exception as e:
                print(f"Error removing node {node_name}: {e}")
        # -----------------------------

        if hasattr(self.ui, 'logTextEdit'): self.ui.logTextEdit.append("NDI tracker disconnected.")

    def _publish_ndi_controller_frame(
        self,
        raw_transform_matrix,
        frame_id,
        ndi_timestamp,
        receive_wall_time,
        receive_monotonic,
        ndi_quality,
        probe_model_node,
    ):
        """Publish one raw frame to all controller-facing NDI consumers."""
        self.latest_ndi_frame_id = int(frame_id)
        self.latest_ndi_receive_time = float(receive_wall_time)
        self.latest_ndi_receive_monotonic = float(receive_monotonic)
        self.latest_ndi_timestamp = float(ndi_timestamp)
        self._paper_clock_update(ndi_timestamp, receive_monotonic)
        self.latest_ndi_quality = float(ndi_quality)
        self.latest_raw_ndi_matrix = np.asarray(
            raw_transform_matrix, dtype=float
        ).copy()

        self.tracking_matrix_buffer.append(self.latest_raw_ndi_matrix.copy())
        if len(self.tracking_matrix_buffer) > 10:
            self.tracking_matrix_buffer.pop(0)
        avg_matrix_np = np.mean(self.tracking_matrix_buffer, axis=0)
        rotation_u, _, rotation_vh = np.linalg.svd(avg_matrix_np[:3, :3])
        if np.linalg.det(rotation_u @ rotation_vh) < 0:
            rotation_vh[2, :] *= -1
        avg_matrix_np[:3, :3] = rotation_u @ rotation_vh

        vtk_matrix = vtk.vtkMatrix4x4()
        for row in range(4):
            for column in range(4):
                vtk_matrix.SetElement(row, column, avg_matrix_np[row, column])
        self.last_valid_matrix.DeepCopy(vtk_matrix)
        if self.transform_node:
            self.transform_node.SetMatrixTransformToParent(vtk_matrix)
        if probe_model_node:
            probe_model_node.SetDisplayVisibility(1)
        return self.calculate_world_to_tip_transform()

    def update_transform(self):
        try:
            if not self.tracker:
                return
            # This callback is a GUI-thread timer, so the whole frame-publishing
            # stream stops whenever the GUI thread is busy elsewhere (rendering,
            # logging, CSV I/O).  Record long gaps so the source of a stalled
            # sweep boundary can be identified from the log.
            callback_now = time.monotonic()
            callback_previous = float(getattr(
                self, 'ndi_callback_last_monotonic', np.nan
            ))
            self.ndi_callback_last_monotonic = callback_now
            if (
                np.isfinite(callback_previous)
                and callback_now - callback_previous > 0.25
            ):
                self.ndi_callback_stall_count = int(
                    getattr(self, 'ndi_callback_stall_count', 0)
                ) + 1
                if hasattr(self.ui, 'logTextEdit'):
                    self.ui.logTextEdit.append(
                        '[NDI] frame callback stalled '
                        f'{1000.0 * (callback_now - callback_previous):.0f} ms '
                        f'(count={self.ndi_callback_stall_count}, '
                        f'sweep_active={bool(getattr(self, "sweep_active", False))})'
                    )
            _, timestamps, framenumbers, tracking, quality = self.tracker.get_frame()
            probe_index = int(self.ndi_probe_tool_index)
            head_index = int(self.ndi_head_tool_index)
            probe_matrix = self._tracker_value_at(tracking, probe_index, None)
            head_matrix = self._tracker_value_at(tracking, head_index, None)
            is_tracked = self._valid_ndi_rigid_matrix(probe_matrix)
            world_to_tip_matrix = None
            probe_model_node = slicer.mrmlScene.GetFirstNodeByName('ProbeA')

            try:
                head_frame_id = int(
                    self._tracker_value_at(framenumbers, head_index, -1)
                )
            except Exception:
                head_frame_id = -1
            try:
                head_quality = float(
                    self._tracker_value_at(quality, head_index, np.nan)
                )
            except Exception:
                head_quality = np.nan
            self._update_head_tracking_frame(
                head_matrix,
                frame_id=head_frame_id,
                receive_monotonic=time.monotonic(),
                quality=head_quality,
            )

            if is_tracked:
                self.missing_detection_counter = 0
                raw_transform_matrix = np.asarray(probe_matrix, dtype=float).copy()
                try:
                    frame_id = int(
                        self._tracker_value_at(framenumbers, probe_index, -1)
                    )
                except Exception:
                    # A missing frame number cannot establish freshness.
                    frame_id = -1
                try:
                    ndi_timestamp = float(
                        self._tracker_value_at(timestamps, probe_index, np.nan)
                    )
                except Exception:
                    ndi_timestamp = np.nan
                try:
                    ndi_quality = float(
                        self._tracker_value_at(quality, probe_index, np.nan)
                    )
                except Exception:
                    ndi_quality = np.nan

                # Some tracker backends do not expose frame numbers.  The
                # legacy implementation still consumed every valid callback
                # in that case, so treat ``-1`` as an always-new frame rather
                # than freezing the virtual line at its last sample.
                is_new_raw_frame = (
                    frame_id < 0 or frame_id != int(self.raw_ndi_frame_id)
                )
                if is_new_raw_frame:
                    receive_wall_time = time.time()
                    receive_monotonic = time.monotonic()
                    self.raw_ndi_frame_id = frame_id
                    self.raw_ndi_timestamp = ndi_timestamp
                    self.raw_ndi_receive_time = receive_wall_time
                    self.raw_ndi_receive_monotonic = receive_monotonic
                    self.raw_ndi_quality = ndi_quality
                    self.raw_ndi_matrix = raw_transform_matrix.copy()
                    controller_frame_before = int(self.latest_ndi_frame_id)
                    suppress = False

                    if self.ndi_dropout_active:
                        suppress, completes_injection = self._ndi_dropout_frame_decision(
                            self.ndi_dropout_mode,
                            self.ndi_dropout_requested_value,
                            self.ndi_dropout_actual_dropped_frames,
                            self.ndi_dropout_deadline_monotonic,
                            receive_monotonic,
                        )
                        if suppress:
                            self.ndi_dropout_actual_dropped_frames += 1
                            if self.ndi_dropout_first_suppressed_frame_id < 0:
                                self.ndi_dropout_first_suppressed_frame_id = frame_id
                            self.ndi_dropout_last_suppressed_frame_id = frame_id
                            try:
                                self._write_ndi_dropout_frame(
                                    raw_transform_matrix, frame_id, ndi_timestamp,
                                    receive_wall_time, receive_monotonic, ndi_quality,
                                    True, False, controller_frame_before,
                                )
                            except (OSError, ValueError) as exc:
                                print(f'NDI dropout raw-frame log failed: {exc}')
                            if completes_injection:
                                self._finish_ndi_dropout_suppression(
                                    receive_wall_time,
                                    receive_monotonic,
                                    'planned_frame_count_complete',
                                )
                            self._update_ndi_dropout_ui()
                        else:
                            deadline = float(self.ndi_dropout_deadline_monotonic)
                            end_wall_time = self.ndi_dropout_request_wall_time + (
                                deadline - self.ndi_dropout_request_monotonic
                            )
                            self._finish_ndi_dropout_suppression(
                                end_wall_time,
                                deadline,
                                'planned_duration_complete',
                            )

                    if not suppress and self.ndi_dropout_waiting_recovery:
                        world_to_tip_matrix = self._publish_ndi_controller_frame(
                            raw_transform_matrix, frame_id, ndi_timestamp,
                            receive_wall_time, receive_monotonic, ndi_quality,
                            probe_model_node,
                        )
                        try:
                            self._write_ndi_dropout_frame(
                                raw_transform_matrix, frame_id, ndi_timestamp,
                                receive_wall_time, receive_monotonic, ndi_quality,
                                False, True, controller_frame_before,
                            )
                        except (OSError, ValueError) as exc:
                            print(f'NDI dropout recovery-frame log failed: {exc}')
                        self._complete_ndi_dropout_recovery(
                            frame_id, receive_wall_time, receive_monotonic
                        )
                        if (
                            self.sequence_motion_active
                            and not self.waiting_for_sequence_move
                        ):
                            qt.QTimer.singleShot(0, self.execute_next_sequence_target)
                    elif not suppress and not self._ndi_dropout_data_unavailable():
                        world_to_tip_matrix = self._publish_ndi_controller_frame(
                            raw_transform_matrix, frame_id, ndi_timestamp,
                            receive_wall_time, receive_monotonic, ndi_quality,
                            probe_model_node,
                        )
            else:
                self.missing_detection_counter += 1
                if self.transform_node:
                    self.transform_node.SetMatrixTransformToParent(
                        self.last_valid_matrix
                    )
                if (
                    self.missing_detection_counter >= self.missing_threshold
                    and probe_model_node
                ):
                    probe_model_node.SetDisplayVisibility(0)

            self._enforce_ndi_dropout_stop_threshold()
            self.update_coordinate_display(quality, world_to_tip_matrix)
        except Exception as exc:
            print(f"Error in update_transform: {exc}")

    def calculate_world_to_tip_transform(self):
        try:
            try:
                tip_to_tool_node = slicer.util.getNode('TipToTool')
            except Exception:
                tip_to_tool_node = None
            ndi_transform_node = self.transform_node
            if not all([tip_to_tool_node, ndi_transform_node]): return None

            tip_to_tool_matrix = vtk.vtkMatrix4x4()
            tip_to_tool_node.GetMatrixTransformToParent(tip_to_tool_matrix)
            ndi_matrix = vtk.vtkMatrix4x4()
            ndi_transform_node.GetMatrixTransformToParent(ndi_matrix)

            composite_matrix = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Multiply4x4(self.T_Ref_to_W, ndi_matrix, composite_matrix)
            final_matrix = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Multiply4x4(composite_matrix, tip_to_tool_matrix, final_matrix)
            return final_matrix
        except Exception as e:
            print(f"Error calculating world to tip: {e}")
            return None

    def calculate_latest_raw_world_to_tip_transform(self):
        """Compose the latest unaveraged NDI frame for causal data logging."""
        if self.latest_raw_ndi_matrix is None:
            return None
        try:
            tip_to_tool_node = slicer.util.getNode('TipToTool')
            tip_to_tool_matrix = vtk.vtkMatrix4x4()
            tip_to_tool_node.GetMatrixTransformToParent(tip_to_tool_matrix)
            raw_ndi_matrix = vtk.vtkMatrix4x4()
            for row in range(4):
                for col in range(4):
                    raw_ndi_matrix.SetElement(row, col, self.latest_raw_ndi_matrix[row, col])
            composite_matrix = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Multiply4x4(
                self.T_Ref_to_W, raw_ndi_matrix, composite_matrix
            )
            final_matrix = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Multiply4x4(
                composite_matrix, tip_to_tool_matrix, final_matrix
            )
            return final_matrix
        except Exception as exc:
            print(f"Error calculating raw world to tip: {exc}")
            return None

    def _platform_line_from_world_to_tip(self, world_to_tip):
        """Recover the platform line from one explicit optical frame."""
        if world_to_tip is None:
            raise ValueError("missing world-to-tip transform")
        T_world_to_tip = self.vtk_to_numpy(world_to_tip)
        T_platform_to_tip = self.vtk_to_numpy(self.base_to_tip_calibration)
        T_world_to_platform = T_world_to_tip @ np.linalg.inv(T_platform_to_tip)
        ray_start_world = T_world_to_platform[:3, 3]
        ray_dir_world = -np.asarray(T_world_to_platform[:3, 2], dtype=float)
        norm = np.linalg.norm(ray_dir_world)
        if norm < 1e-9:
            raise ValueError("optical axis direction is zero")
        ray_dir_world /= norm
        return ray_start_world, ray_dir_world

    def _axis_state_from_world_to_tip(self, world_to_tip):
        """Recover platform-axis coordinates from one explicit optical frame."""
        ray_start_world, ray_dir_world = self._platform_line_from_world_to_tip(
            world_to_tip
        )
        pos_b, dir_b = self.convert_vectors_to_base_coordinates(
            ray_start_world, ray_dir_world
        )
        return IK_checked(pos_b, dir_b)

    def update_coordinate_display(self, quality, world_to_tip_matrix):
        """Cache high-rate NDI data; the UI is repainted by a slower timer."""
        if world_to_tip_matrix is not None:
            cached_matrix = vtk.vtkMatrix4x4()
            cached_matrix.DeepCopy(world_to_tip_matrix)
            self.coordinate_display_latest_matrix = cached_matrix
            self.coordinate_display_latest_quality = quality
            now = time.monotonic()
            self.coordinate_display_latest_monotonic = now
            self.coordinate_display_last_valid_monotonic = now
            # Keep virtual-line geometry on the acquisition path.  The text
            # panel is intentionally throttled, but the line must follow the
            # legacy per-NDI-frame calculation and cannot wait for repaint.
            self._update_virtual_line_geometry(cached_matrix)

        # Render the first valid sample immediately so the panel does not feel
        # unresponsive; subsequent calls are handled at the fixed UI rate.
        if (
            self.coordinate_display_last_text is None
            and self.coordinate_display_latest_matrix is not None
        ):
            self._refresh_coordinate_display()

    def _update_virtual_line_geometry(self, world_to_tip_matrix):
        """Update the legacy platform ray from one accepted NDI frame.

        This is deliberately separate from ``_render_coordinate_display``:
        coordinate text is repainted at a human-readable rate, whereas the
        virtual line must retain the old high-rate timing and filter alpha.
        The transform order and the ``-Z`` convention are identical to the
        original module1 implementation.
        """
        if world_to_tip_matrix is None:
            return
        try:
            raw_pos_world = np.array(
                [world_to_tip_matrix.GetElement(i, 3) for i in range(3)],
                dtype=float,
            )
            if self.base_to_tip_is_calibrated and self.base_to_tip_calibration:
                T_world_to_tip = self.vtk_to_numpy(world_to_tip_matrix)
                T_platform_to_tip = self.vtk_to_numpy(self.base_to_tip_calibration)
                T_world_to_platform = T_world_to_tip @ np.linalg.inv(
                    T_platform_to_tip
                )
                raw_line_start = T_world_to_platform[:3, 3]
                raw_line_dir = -1.0 * T_world_to_platform[:3, 2]
            else:
                probe_z = np.array(
                    [world_to_tip_matrix.GetElement(i, 2) for i in range(3)],
                    dtype=float,
                )
                raw_line_start = raw_pos_world - probe_z * 150.0
                raw_line_dir = -1.0 * probe_z

            norm = np.linalg.norm(raw_line_dir)
            if norm <= 1e-6:
                return
            raw_line_dir = raw_line_dir / norm
            raw_line_start, raw_line_dir = self._stabilize_ray_measurement(
                self.display_ray_stable_start_world,
                self.display_ray_stable_dir_world,
                raw_line_start,
                raw_line_dir,
            )
            self.display_ray_stable_start_world = raw_line_start.copy()
            self.display_ray_stable_dir_world = raw_line_dir.copy()

            if self.smoothed_pos is None:
                self.smoothed_pos = raw_line_start.copy()
            else:
                self.smoothed_pos = (
                    self.smoothed_pos * (1.0 - self.filter_alpha)
                    + raw_line_start * self.filter_alpha
                )
            if self.smoothed_dir is None:
                self.smoothed_dir = raw_line_dir.copy()
            else:
                self.smoothed_dir = (
                    self.smoothed_dir * (1.0 - self.filter_alpha)
                    + raw_line_dir * self.filter_alpha
                )
            direction_norm = np.linalg.norm(self.smoothed_dir)
            if direction_norm <= 1e-6:
                return
            self.smoothed_dir = self.smoothed_dir / direction_norm

            line_start_world = self.smoothed_pos.copy()
            line_direction_world = self.smoothed_dir.copy()
            ray_length = 500.0
            line_end_world = line_start_world + line_direction_world * ray_length
            mat_world_to_ras = self.get_world_to_ras_matrix()
            start_ras = np.asarray(
                mat_world_to_ras.MultiplyPoint([*line_start_world, 1.0])[:3],
                dtype=float,
            )
            end_ras = np.asarray(
                mat_world_to_ras.MultiplyPoint([*line_end_world, 1.0])[:3],
                dtype=float,
            )

            self.coordinate_display_latest_raw_pos_world = raw_pos_world.copy()
            self.coordinate_display_latest_line_start_world = line_start_world
            self.coordinate_display_latest_line_direction_world = line_direction_world
            self.coordinate_display_latest_line_start_ras = start_ras
            self.coordinate_display_latest_line_end_ras = end_ras
            self.coordinate_display_virtual_line_valid = True

            line_name = "Calculated_Platform_Line"
            line_node = slicer.mrmlScene.GetFirstNodeByName(line_name)
            if not line_node:
                line_node = slicer.mrmlScene.AddNewNodeByClass(
                    "vtkMRMLMarkupsLineNode", line_name
                )
                line_node.CreateDefaultDisplayNodes()
                line_node.GetDisplayNode().SetSelectedColor(1, 0, 1)
                line_node.GetDisplayNode().SetPropertiesLabelVisibility(False)
            line_node.RemoveAllControlPoints()
            line_node.AddControlPoint(start_ras)
            line_node.AddControlPoint(end_ras)
        except Exception as exc:
            self.coordinate_display_virtual_line_valid = False
            print(f"Virtual-line update error: {exc}")

    def _refresh_coordinate_display(self):
        if not hasattr(self, 'ui') or not hasattr(self.ui, 'coordinateTextEdit'):
            return
        matrix = self.coordinate_display_latest_matrix
        quality = self.coordinate_display_latest_quality
        if matrix is None:
            self._render_coordinate_display(quality, None)
            return

        # Preserve the last valid coordinates during short NDI gaps.  The
        # renderer adds HOLD/STALE state text instead of clearing the panel.
        self._render_coordinate_display(quality, matrix)

    def _render_coordinate_display(self, quality, world_to_tip_matrix):
        if not hasattr(self.ui, 'coordinateTextEdit'): return

        # Geometry is updated by _update_virtual_line_geometry() on every NDI
        # callback.  The renderer only consumes that cache; this keeps the
        # coordinate panel smooth without introducing a 100-ms virtual-line
        # lag.  The legacy rendering code remains below for reference but is
        # intentionally bypassed.
        text = "Control Mode: MIMO Feedback\n"
        text += f"Internal State: {np.round(self.current_axis_state, 2)}\n\n"
        if world_to_tip_matrix is not None:
            last_update = float(getattr(
                self, 'coordinate_display_latest_monotonic', np.nan
            ))
            age = (
                max(0.0, time.monotonic() - last_update)
                if np.isfinite(last_update) else np.inf
            )
            if self._ndi_dropout_data_unavailable() or getattr(
                self, 'missing_detection_counter', 0
            ) > 0:
                state = (
                    'HOLD (last valid frame)'
                    if age <= float(self.coordinate_display_stale_timeout_s)
                    else 'STALE (holding last valid frame)'
                )
            else:
                state = (
                    'LIVE' if age <= float(self.coordinate_display_stale_timeout_s)
                    else 'STALE (holding last valid frame)'
                )
            text += f"NDI Display: {state}, age={age:.2f} s\n\n"
        else:
            text += "NDI Display: NO VALID FRAME (holding previous display)\n\n"

        if self.is_calibrated:
            try:
                fk = self.forward_kinematics(self.current_axis_state)
                text += f"Forward Kinematics (Model):\nPos={np.round(fk[:3], 2)}\n\n"
            except Exception:
                pass

        if world_to_tip_matrix is not None:
            raw_pos_world = self.coordinate_display_latest_raw_pos_world
            line_start_world = self.coordinate_display_latest_line_start_world
            if raw_pos_world is None:
                raw_pos_world = np.array([
                    world_to_tip_matrix.GetElement(i, 3) for i in range(3)
                ])
            text += f"NDI Measurement (World):\nPos: {np.round(raw_pos_world, 2)}\n"
            if line_start_world is not None:
                text += (
                    f"Platform (Smoothed):\n"
                    f"Pos: {np.round(line_start_world, 2)}\n"
                )
            if self.cached_error_text:
                text += "\n=== Static Error (Last 'Send') ===\n"
                text += self.cached_error_text
            if self.is_calibrated and self.world_to_base_matrix:
                try:
                    pos_base = self.calculate_tip_in_base_position(world_to_tip_matrix)
                    text += f"NDI Measurement (Base):\nPos: {np.round(pos_base, 2)}\n"
                except Exception:
                    pass
            text += "Matrix:\n"
            for i in range(4):
                row = [f"{world_to_tip_matrix.GetElement(i, j):.2f}" for j in range(4)]
                text += f" [{', '.join(row)}]\n"

        if text != self.coordinate_display_last_text:
            self.ui.coordinateTextEdit.setPlainText(text)
            self.coordinate_display_last_text = text
        return

        text = f"Control Mode: MIMO Feedback\n"
        text += f"Internal State: {np.round(self.current_axis_state, 2)}\n\n"

        if world_to_tip_matrix is not None:
            last_update = float(
                getattr(self, 'coordinate_display_latest_monotonic', np.nan)
            )
            age = (
                max(0.0, time.monotonic() - last_update)
                if np.isfinite(last_update) else np.inf
            )
            if self._ndi_dropout_data_unavailable() or getattr(
                self, 'missing_detection_counter', 0
            ) > 0:
                display_state = (
                    'HOLD (last valid frame)'
                    if age <= float(self.coordinate_display_stale_timeout_s)
                    else 'STALE (holding last valid frame)'
                )
            else:
                display_state = (
                    'LIVE' if age <= float(self.coordinate_display_stale_timeout_s)
                    else 'STALE (holding last valid frame)'
                )
            text += f"NDI Display: {display_state}, age={age:.2f} s\n\n"
        else:
            text += "NDI Display: NO VALID FRAME (holding previous display)\n\n"

        if self.is_calibrated:
            fk = self.forward_kinematics(self.current_axis_state)
            text += f"Forward Kinematics (Model):\nPos={np.round(fk[:3], 2)}\n\n"

        if world_to_tip_matrix is not None:
            # --- 1. 获取 World 坐标系下的 原始 基础数据 ---
            raw_pos_world = np.array([world_to_tip_matrix.GetElement(i, 3) for i in range(3)])
            # ...

            # --- [修改] 2. 计算并平滑 虚拟直线 (World) ---
            try:
                # A. 先算出原始的 Start 和 Direction
                raw_line_start = None
                raw_line_dir = None

                # (1) 根据标定情况计算原始值
                if self.base_to_tip_is_calibrated and self.base_to_tip_calibration:
                    T_World_to_Tip = self.vtk_to_numpy(world_to_tip_matrix)
                    T_Platform_to_Tip = self.vtk_to_numpy(self.base_to_tip_calibration)

                    T_Tip_to_Platform = np.linalg.inv(T_Platform_to_Tip)
                    T_World_to_Platform = T_World_to_Tip @ T_Tip_to_Platform

                    raw_line_start = T_World_to_Platform[:3, 3]
                    raw_line_dir = -1.0 * T_World_to_Platform[:3, 2]  # -Z
                else:
                    # 默认回退
                    probe_z = np.array([world_to_tip_matrix.GetElement(i, 2) for i in range(3)])
                    raw_line_start = raw_pos_world - (probe_z * 150.0)
                    raw_line_dir = -1.0 * probe_z

                # 归一化原始方向
                if np.linalg.norm(raw_line_dir) > 1e-6:
                    raw_line_dir /= np.linalg.norm(raw_line_dir)

                raw_line_start, raw_line_dir = self._stabilize_ray_measurement(
                    self.display_ray_stable_start_world,
                    self.display_ray_stable_dir_world,
                    raw_line_start,
                    raw_line_dir,
                )
                self.display_ray_stable_start_world = raw_line_start.copy()
                self.display_ray_stable_dir_world = raw_line_dir.copy()

                # --- [核心修改] B. 执行指数平滑 (Low-Pass Filter) ---
                # 初始化
                if self.smoothed_pos is None: self.smoothed_pos = raw_line_start
                if self.smoothed_dir is None: self.smoothed_dir = raw_line_dir

                # 平滑公式: Out = Old * (1-alpha) + New * alpha

                self.smoothed_pos = self.smoothed_pos * (1 - self.filter_alpha) + raw_line_start * self.filter_alpha
                self.smoothed_dir = self.smoothed_dir * (1 - self.filter_alpha) + raw_line_dir * self.filter_alpha

                # 再次归一化方向 (因为平滑可能会改变向量长度)
                if np.linalg.norm(self.smoothed_dir) > 1e-6:
                    self.smoothed_dir /= np.linalg.norm(self.smoothed_dir)

                # --- C. 将平滑后的值赋给变量，供后续使用 ---
                line_start_world = self.smoothed_pos
                line_direction_world = self.smoothed_dir

                # 显示文本
                text += f"NDI Measurement (World):\nPos: {np.round(raw_pos_world, 2)}\n"  # 原始读数
                text += f"Platform (Smoothed):\nPos: {np.round(line_start_world, 2)}\n"  # 平滑后


                mat_raw_to_ras = vtk.vtkMatrix4x4()
                ref_node = slicer.util.getNode('ReferenceToRas')
                if ref_node:
                    ref_node.GetMatrixTransformToParent(mat_raw_to_ras)
                else:
                    mat_raw_to_ras.Identity()

                mat_raw_to_world = self.T_Ref_to_W
                mat_world_to_raw = vtk.vtkMatrix4x4()
                mat_world_to_raw.DeepCopy(mat_raw_to_world)
                mat_world_to_raw.Invert()

                mat_world_to_ras = vtk.vtkMatrix4x4()
                vtk.vtkMatrix4x4.Multiply4x4(mat_raw_to_ras, mat_world_to_raw, mat_world_to_ras)

                # 转换直线
                ray_length = 500.0
                line_end_world = line_start_world + (line_direction_world * ray_length)

                start_ras_h = mat_world_to_ras.MultiplyPoint([*line_start_world, 1.0])
                end_ras_h = mat_world_to_ras.MultiplyPoint([*line_end_world, 1.0])
                start_ras = np.array(start_ras_h[:3])
                end_ras = np.array(end_ras_h[:3])

                # 显示缓存的误差
                if self.cached_error_text:
                    text += f"\n=== Static Error (Last 'Send') ===\n"
                    text += self.cached_error_text

                # 可视化直线
                line_name = "Calculated_Platform_Line"
                line_node = slicer.mrmlScene.GetFirstNodeByName(line_name)
                if not line_node:
                    line_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", line_name)
                    line_node.CreateDefaultDisplayNodes()
                    line_node.GetDisplayNode().SetSelectedColor(1, 0, 1)
                    line_node.GetDisplayNode().SetPropertiesLabelVisibility(False)

                line_node.RemoveAllControlPoints()
                line_node.AddControlPoint(start_ras)
                line_node.AddControlPoint(end_ras)


            except Exception as e:
                print(f"Update error: {e}")

            if self.is_calibrated and self.world_to_base_matrix:
                try:
                    pos_base = self.calculate_tip_in_base_position(world_to_tip_matrix)
                    text += f"NDI Measurement (Base):\nPos: {np.round(pos_base, 2)}\n"
                except Exception as e:
                    pass

            text += "Matrix:\n"
            for i in range(4):
                row = [f"{world_to_tip_matrix.GetElement(i, j):.2f}" for j in range(4)]
                text += f" [{', '.join(row)}]\n"

        if text != self.coordinate_display_last_text:
            self.ui.coordinateTextEdit.setPlainText(text)
            self.coordinate_display_last_text = text

    def visualize_point(self, name, pos, color, visible=True):
        node = slicer.mrmlScene.GetFirstNodeByName(name)
        if not node:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
            node.CreateDefaultDisplayNodes()
            node.GetDisplayNode().SetGlyphScale(2.0)

        if not visible:
            node.RemoveAllControlPoints()
            return

        node.GetDisplayNode().SetSelectedColor(color[0], color[1], color[2])
        node.RemoveAllControlPoints()
        node.AddControlPoint(pos)


    def calculate_tip_in_base_position(self, world_to_tip_matrix):
        if not self.is_calibrated or self.world_to_base_matrix is None: return [0, 0, 0]
        try:
            world_to_base_inverse = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Invert(self.world_to_base_matrix, world_to_base_inverse)
            base_to_tip_matrix = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Multiply4x4(world_to_base_inverse, world_to_tip_matrix, base_to_tip_matrix)
            return [base_to_tip_matrix.GetElement(i, 3) for i in range(3)]
        except Exception:
            return [0, 0, 0]

    def cleanup(self):
        launcher = getattr(self, 'launcher', None)
        if launcher is not None:
            try:
                launcher.shutdown()
            except Exception as exc:
                print('[module1] launcher shutdown:', exc)
            self.launcher = None
        if getattr(self, 'head_follow_active', False):
            self._stop_continuous_head_follow('aborted', '模块清理')
        self._paper_shutdown()
        self.onCancelAnalysisJobButton()
        self._pose_sampler_active = False
        if getattr(self, '_analysis_timer', None): self._analysis_timer.stop()
        self._cancel_final_sampling('module cleanup')
        self._end_control_attempt('aborted', 'module cleanup')
        self.disconnectNDI()
        if self.serial_controller: self.serial_controller.close()
        if hasattr(self, 'serial_timer'): self.serial_timer.stop()
        if hasattr(self, 'control_timer'): self.control_timer.stop()
        if getattr(self, 'ndi_dropout_watchdog_timer', None):
            self.ndi_dropout_watchdog_timer.stop()
        if getattr(self, 'coordinate_display_timer', None):
            self.coordinate_display_timer.stop()
        if getattr(self, 'sequence_sample_timer', None):
            self.sequence_sample_timer.stop()
        if getattr(self, 'goto_debounce_timer', None):
            self.goto_debounce_timer.stop()
        if getattr(self, 'audit_timer', None):
            self.audit_timer.stop()
        if getattr(self, 'attempt_journal', None):
            self.attempt_journal.close(wait=False)
        self.removeObservers()

    def save_base_to_tip_matrix(self, matrix_to_save):
        if matrix_to_save is None: return False
        try:
            reference = getattr(self, '_fixed_tool_reference', None)
            if reference and (not np.array_equal(matrix_array(matrix_to_save), reference['X'])
                              or geometry_config.dz_mm != reference['geometry'].dz_mm):
                raise ValueError('固定工具模式禁止覆盖 X 或 dz。')
            filepath = os.path.join(self.calibration_save_dir, self.calibration_file_name)
            with open(os.path.abspath(__file__), 'rb') as source:
                source_hash = hashlib.sha256(source.read()).hexdigest()
            metadata = dict(getattr(self, 'calibration_metadata', {}))
            metadata['source_sha256'] = source_hash
            metadata['validation_status'] = getattr(self, 'calibration_validation_status', 'unverified')
            data_to_save = calibration_document(matrix_array(matrix_to_save),
                None if self.world_to_base_matrix is None else matrix_array(self.world_to_base_matrix),
                geometry_config, metadata)
            backup = atomic_save_calibration(filepath, data_to_save)
            if hasattr(self.ui, 'logTextEdit'): self.ui.logTextEdit.append(f"Saved to: {filepath}")
            if backup and hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(f"Previous calibration preserved: {backup}")
            return True
        except Exception as e:
            print(f"Error saving: {e}")
            if hasattr(self.ui, 'logTextEdit'): self.ui.logTextEdit.append(f"Calibration save failed: {e}")
            return False

    def _calibration_geometry_changed(self):
        """Existing artifact compatibility uses the actual X,Y,dz digest."""
        if hasattr(getattr(self, 'ui', None), 'geometryDzSpin'):
            self.ui.geometryDzSpin.setValue(float(geometry_config.dz_mm))
        self.calibration_metadata['geometry_version'] = geometry_config.version
        self.calibration_metadata['artifact_compatibility'] = (
            'operator_fixed_tool_explicit_digest_override' if getattr(self, '_fixed_tool_reference', None)
            else 'requires_current_calibration_digest')
        if getattr(self, 'gpr_training_calibration_version', None):
            tool_version = str(getattr(self, 'gpr_training_tool_calibration_version', '') or '')
            compatible = (tool_version == self._gpr_tool_signature()) if tool_version else (
                self.gpr_training_calibration_version == self._gpr_calibration_signature())
            if not compatible and hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    '用户固定工具模式：CAL/TEST 可显式跳过模型标定摘要比较，报告保留覆盖记录。'
                    if getattr(self, '_fixed_tool_reference', None) else
                    '标定/几何已更改：已有模型须重新核对适用性；标定摘要不匹配时禁止采用模型。')
        if getattr(self, 'ukf', None) is not None:
            self.ukf.set_geometry(matrix_array(self.base_to_tip_calibration),
                None if self.world_to_base_matrix is None else matrix_array(self.world_to_base_matrix), dz)

    def _refresh_fixed_tool_ui(self):
        if not getattr(self, '_fixed_tool_reference', None):
            return
        ready = bool(getattr(self, '_base_frame_calibrated_this_start', False)
                     and self.is_calibrated and self.world_to_base_matrix is not None)
        if hasattr(self.ui, 'fixedToolModeLabel'):
            self.ui.fixedToolModeLabel.text = '固定旧工具 X：用户指定，跳过工具物理验收；每次启动须标定 Base Frame。'
        if hasattr(self.ui, 'baseToTipCalibrationStatusLabel'):
            self.ui.baseToTipCalibrationStatusLabel.text = '工具 X：固定旧矩阵（用户指定）'
        if hasattr(self.ui, 'calibrationStatusLabel'):
            self.ui.calibrationStatusLabel.text = ('Base Frame：本次启动已标定' if ready
                                                   else 'Base Frame：待标定，请先 HOME 再点“标定 Base Frame”')
        for name in ('calibrateBaseToTipButton', 'calibrateDzButton', 'jointOptimizationButton',
                     'applyNominalGeometryButton', 'geometryDzSpin', 'toolReuseCheckButton'):
            if hasattr(self.ui, name):
                getattr(self.ui, name).setEnabled(False)
        if hasattr(self.ui, 'toolReuseStatusLabel'):
            self.ui.toolReuseStatusLabel.text = '用户固定旧 X，跳过工具复用检查'

    def _fixed_tool_state_snapshot(self):
        reference = getattr(self, '_fixed_tool_reference', None)
        if not reference:
            return {'active': False}
        return dict(active=True, mode='operator_fixed_tool', tool_validation_bypassed=True,
                    reference_sha256=reference['reference_sha256'],
                    tool_calibration_version=reference['tool_reference_hash'],
                    base_frame_calibrated_this_start=bool(self._base_frame_calibrated_this_start),
                    requires_base_frame_each_start=True)

    def _fixed_tool_compatibility_override(self):
        reference = getattr(self, '_fixed_tool_reference', None)
        if not reference:
            return None
        if self._gpr_tool_signature() != reference['tool_reference_hash']:
            raise ValueError('当前工具 X/dz 已偏离用户固定参考。')
        return dict(enabled=True, mode='operator_fixed_tool',
                    tool_calibration_version=reference['tool_reference_hash'],
                    reference_sha256=reference['reference_sha256'],
                    reason='user_requested_fixed_tool_reuse_skip_tool_validation')

    def _guard_fixed_tool_replacement(self, action):
        if not getattr(self, '_fixed_tool_reference', None):
            return True
        slicer.util.warningDisplay('已固定旧工具 X/dz，不能' + str(action) + '；每次启动只需标定 Base Frame。')
        return False

    def _invalidate_fixed_base_frame(self):
        if not getattr(self, '_fixed_tool_reference', None):
            return
        self._base_frame_calibrated_this_start = False
        self.world_to_base_matrix = None
        self.is_calibrated = False
        self._calibration_geometry_changed()
        self._refresh_fixed_tool_ui()

    def _load_fixed_tool_reference(self):
        global dz, geometry_config
        path = os.path.join(self.calibration_save_dir, 'fixed_tool_reference.json')
        if not os.path.isfile(path):
            return False
        with open(path, encoding='utf-8') as stream:
            reference = parse_fixed_tool_reference(json.load(stream))
        if reference is None:
            return False
        reference['reference_sha256'] = sha256_file(path)
        reference['metadata'].update(reference_path=path,
            reference_sha256=reference['reference_sha256'], requires_base_frame_each_start=True)
        candidate = self._numpy_to_vtk_matrix(reference['X'])
        self._fixed_tool_reference = reference
        self.base_to_tip_calibration.DeepCopy(candidate)
        self.base_to_tip_actual.DeepCopy(candidate)
        geometry_config, dz = reference['geometry'], reference['geometry'].dz_mm
        self.world_to_base_matrix = None  # Never reuse a prior process's Y.
        self.base_to_tip_is_calibrated = True
        self.is_calibrated = False
        self._base_frame_calibrated_this_start = False
        self.calibration_validation_status = 'operator_fixed_tool'
        self.calibration_metadata = dict(reference['metadata'])
        self._calibration_geometry_changed()
        self._refresh_fixed_tool_ui()
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append('已加载用户固定旧工具 X；跳过工具物理验收。请 HOME 后标定 Base Frame。')
        return True

    def load_base_to_tip_matrix(self):
        global dz, geometry_config
        if self._experiment_is_busy():
            slicer.util.warningDisplay('当前运动或实验尚未结束，不能加载标定。')
            return False
        try:
            if self._load_fixed_tool_reference():
                return True
            filepath = os.path.join(self.calibration_save_dir, self.calibration_file_name)
            if not os.path.exists(filepath): return False
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            loaded = parse_calibration_document(data, geometry_config)
            if loaded['validation_status'] == 'operator_fixed_tool':
                raise ValueError('用户固定工具标定必须启用 fixed_tool_reference.json，并在本次启动重新标定 Base Frame。')
            # Validate the entire document before changing a trusted runtime value.
            candidate_X = self._numpy_to_vtk_matrix(loaded['X'])
            candidate_Y = None if loaded['Y'] is None else self._numpy_to_vtk_matrix(loaded['Y'])
            self.base_to_tip_calibration.DeepCopy(candidate_X)
            self.base_to_tip_actual.DeepCopy(self.base_to_tip_calibration)
            geometry_config, dz = loaded['geometry'], loaded['geometry'].dz_mm
            self.world_to_base_matrix = candidate_Y
            self.base_to_tip_is_calibrated = loaded['ready']
            self.is_calibrated = loaded['ready'] and candidate_Y is not None
            self.calibration_validation_status = loaded['validation_status']
            self.calibration_metadata = loaded['metadata'] if not loaded['legacy'] else {
                'method': 'legacy_import_no_direction_guess', 'sample_source': [],
                'migration': {'source_file': filepath, 'original_metadata': loaded['metadata']}}
            self._calibration_geometry_changed()
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(f"\n[Calibration Loaded] dz={dz}; status={self.calibration_validation_status}")
                if loaded['legacy']:
                    self.ui.logTextEdit.append('旧文件已导入且原文件未改写；方向未经闭环验收，尚未就绪。请重新全位姿标定或执行明确阈值的导入闭环验收。')
            return True
        except Exception as e:
            print(f"Load error: {e}")
            return False

    # --- DZ Calibration Methods (新增) ---
    def onCalibrateDzButton(self):
        """
        启动 dz 校准流程 (已缩小采样范围以适应短行程联轴器)
        """
        if getattr(self, '_fixed_tool_reference', None) and not self._guard_fixed_tool_replacement('重新标定 dz'):
            return
        if self._experiment_is_busy():
            slicer.util.warningDisplay("请先使用 STOP 停止当前运动或实验。")
            return
        if not self.serial_controller or not self.serial_controller.connected:
            slicer.util.warningDisplay("请连接串口")
            return
        if not self.tracker: slicer.util.warningDisplay("请连接 NDI Tracker"); return
        if not self.is_calibrated: slicer.util.warningDisplay("请先完成 Base Frame 校准"); return
        if not self.base_to_tip_is_calibrated: slicer.util.warningDisplay("请先完成 Base-to-Tip 校准"); return
        self.calibration_in_progress = True

        # [修改说明]
        # 原范围: Max 18mm, Inner 10mm, Diag 12mm
        # 新范围: Max 10mm, Inner 5mm,  Diag 7mm
        self.dz_calibration_points = [
            (0, 0),  # 中心点
            (5, 0), (-5, 0), (0, 5), (0, -5),  # 内圈 (小幅度)
            (10, 0), (-10, 0), (0, 10), (0, -10),  # 外圈 (最大幅度 10mm)
            (7, 7), (-7, 7), (7, -7), (-7, -7)  # 对角线
        ]

        self.dz_data_collection = []
        self.current_dz_step = 0
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append("\n=== 开始 dz 参数优化校准 (短行程模式) ===")
        self.run_dz_calibration_step()

    def run_dz_calibration_step(self):
        """
        执行一步 DZ 校准移动
        """
        if not getattr(self, 'calibration_in_progress', False):
            return
        # 1. 检查是否完成
        if self.current_dz_step >= len(self.dz_calibration_points):
            self.compute_optimized_dz()
            return

        # 2. 获取目标点
        x1, y1 = self.dz_calibration_points[self.current_dz_step]
        target_state = np.array([float(x1), float(y1), 0.0, 0.0])

        # 3. 发送指令
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                f"\nDZ Step {self.current_dz_step + 1}/{len(self.dz_calibration_points)}: Moving to [{x1}, {y1}]...")

        plan = self._plan_goto_command(target_state)
        if plan.no_motion:
            token = self.run_lifecycle.token
            qt.QTimer.singleShot(500, lambda: self.collect_dz_sample()
                if self.calibration_in_progress and self.run_lifecycle.token == token else None)
            return
        if not self.send_goto_command(plan):
            self.finish_calibration(False, 'dz calibration command rejected')
            return

        # 4. [关键修改] 设置标志位，等待 "GOTO DONE"
        # 不再使用 QTimer.singleShot(3000, ...) 强制跳转
        self.waiting_for_dz_move = True

    def collect_dz_sample(self):
        if not self.calibration_in_progress: return
        state = np.asarray(self.current_axis_state,float).copy()
        def finished(matrix):
            if not self.calibration_in_progress: return
            if matrix is None or not self._accept_calibration_pose_boundary(matrix):
                self.finish_calibration(False,'No qualified fresh dz boundary'); return
            self.dz_data_collection.append({'state':state,'measured_pos':np.asarray(self.calculate_tip_in_base_position(matrix))})
            self.current_dz_step += 1
            self.run_dz_calibration_step()
        self._collect_pose_async(finished)

    def compute_optimized_dz(self):
        global dz, geometry_config
        self.calibration_in_progress = False
        self.waiting_for_dz_move = False
        if not self.dz_data_collection:
            self.finish_calibration(False, 'no valid dz samples')
            return
        if hasattr(self.ui, 'logTextEdit'): self.ui.logTextEdit.append("\n数据采集完成，正在优化 dz...")

        def objective_function(dz_guess):
            error_sum_sq = 0.0
            count = 0
            for data in self.dz_data_collection:
                axis_state = data['state']
                measured_pos = data['measured_pos']
                predicted_pos = forward_kinematics_opt(axis_state, self.base_to_tip_calibration, dz_guess)
                error_sum_sq += np.sum((predicted_pos - measured_pos) ** 2)
                count += 1
            return np.sqrt(error_sum_sq / count)

        res = minimize_scalar(objective_function, bounds=geometry_config.dz_bounds_mm, method='bounded')
        def residuals_at(value):
            return np.concatenate([forward_kinematics_opt(data['state'], self.base_to_tip_calibration, value[0])
                                   - np.asarray(data['measured_pos']) for data in self.dz_data_collection])
        diagnosis = jacobian_diagnostics(numerical_jacobian(residuals_at, [res.x],
            bounds=([geometry_config.dz_bounds_mm[0]], [geometry_config.dz_bounds_mm[1]])))

        if res.success and diagnosis['identifiable'] and np.isfinite(res.fun):
            candidate = geometry_config.calibrated(res.x, 'dedicated_dz_calibration')
            metadata = dict(self.calibration_metadata)
            metadata['prior_geometry_residuals'] = metadata.pop('residuals', None)
            metadata['dz_calibration'] = {'method':'bounded_position_scalar',
                'residual_rmse_mm':float(res.fun),'diagnostics':diagnosis,'sample_count':len(self.dz_data_collection)}
            try:
                self._commit_calibration_candidate(matrix_array(self.base_to_tip_calibration),
                    matrix_array(self.world_to_base_matrix),candidate,metadata,'numeric_validated')
            except Exception as exc:
                self.finish_calibration(False,'dz persistence failed: '+str(exc)); return
            self.ui.logTextEdit.append(f'dz 已保存并应用：{dz:.4f} mm；RMSE={res.fun:.4f} mm')
            if getattr(self, '_audit_attempt_kind', '') == 'calibration':
                self._after_attempt_end_action = self.onReturnZeroButton
                self._end_control_attempt('complete', 'dedicated dz calibration complete')
        else:
            slicer.util.errorDisplay("dz 优化失败或激励不足，保留原几何配置。")
            if getattr(self, '_audit_attempt_kind', '') == 'calibration':
                self._end_control_attempt('aborted', 'dz optimization failed or insufficient excitation')

    # --- Joint Optimization (Fixed Syntax) ---
    def onJointOptimizationButton(self):
        """
        执行联合标定
        """
        global dz, geometry_config
        if getattr(self, '_fixed_tool_reference', None) and not self._guard_fixed_tool_replacement('执行位置细化'):
            return
        if self._experiment_is_busy():
            slicer.util.warningDisplay('当前运动或实验尚未结束，不能进行位置细化。')
            return
        if not self.base_to_tip_is_calibrated or not self.is_calibrated:
            slicer.util.warningDisplay('必须先完成经过验证的全位姿标定和 Base Frame，再固定工具旋转进行位置细化。')
            return

        if sum(bool(p.get('valid', False)) for p in self.calibration_points) < 5:
            slicer.util.warningDisplay("至少需要5个有效全位姿标定点；实际可辨识性由雅可比秩检查。")
            return

        calibrator = JointCalibrator()
        valid_points = [p for p in self.calibration_points if p.get('valid', False)]
        hold_indices = set(range(0, len(valid_points), 5)) if len(valid_points) >= 8 else set()
        if any('state_cmd' not in p for p in valid_points):
            slicer.util.warningDisplay('标定样本缺少原始四轴状态，不能用当前状态替代。')
            return
        for index, pt in enumerate(valid_points):
            if index in hold_indices:
                continue
            ndi_mat = pt['A_matrix']
            if isinstance(ndi_mat, vtk.vtkMatrix4x4):
                pos = [ndi_mat.GetElement(i, 3) for i in range(3)]
            else:
                pos = ndi_mat[:3, 3]
            state = pt['state_cmd']
            calibrator.add_point(state, pos)

        init_dz = dz
        init_bt = self.base_to_tip_calibration
        init_wb = self.world_to_base_matrix if self.world_to_base_matrix else vtk.vtkMatrix4x4()

        success, new_dz, new_T_BT_np, new_T_WB_np = calibrator.optimize(init_dz, init_bt, init_wb)

        if success:
            candidate_geometry = geometry_config.calibrated(new_dz,'position_refinement_fixed_tool_rotation')
            metadata = dict(self.calibration_metadata)
            metadata.update({'method':'position_refinement_fixed_tool_rotation',
                'position_refinement':{key:value for key,value in calibrator.diagnostics.items()
                                       if key not in ('X','Y','geometry')}})
            residuals = {}
            for role in ('training','heldout'):
                points=[point for i,point in enumerate(valid_points) if (i in hold_indices)==(role=='heldout')]
                residuals[role]=(closure_metrics([point['A_matrix'] for point in points],
                    [platform_pose(point['state_cmd'],candidate_geometry) for point in points],
                    new_T_BT_np,new_T_WB_np) if points else None)
            metadata['residuals']=residuals
            try:
                self._commit_calibration_candidate(new_T_BT_np,new_T_WB_np,candidate_geometry,metadata,'numeric_validated')
            except Exception as exc:
                slicer.util.errorDisplay('位置细化未提交：'+str(exc)); return

            result_str = (f"位置细化成功（工具旋转固定）!\nNew dz: {dz:.3f}\n"
                f"Position RMSE: {calibrator.diagnostics['position_rmse_mm']:.4f} mm\n"
                f"Jacobian rank: {calibrator.diagnostics['diagnostics']['rank']}/10")
            slicer.util.infoDisplay(result_str)
            if hasattr(self.ui, 'logTextEdit'): self.ui.logTextEdit.append(result_str)
        else:
            slicer.util.warningDisplay('位置细化被拒绝：' + calibrator.diagnostics.get('error', '不可辨识'))

    # --- GPR & Vectors ---
    _fit_multioutput_gpr = EventLearning._fit_multioutput_gpr

    def _gpr_calibration_signature(self):
        """Return a short digest of the geometry used for this session."""
        values = []
        for matrix in (self.base_to_tip_calibration, self.world_to_base_matrix):
            if matrix is None:
                values.extend([np.nan] * 16)
                continue
            values.extend(
                matrix.GetElement(row, col)
                for row in range(4)
                for col in range(4)
            )
        values.append(float(dz))
        payload = np.asarray(values, dtype='<f8').tobytes()
        return hashlib.sha256(payload).hexdigest()[:16]

    def _gpr_tool_signature(self):
        """Digest of the base-to-tip tool transform only (world placement excluded)."""
        values = []
        matrix = self.base_to_tip_calibration
        if matrix is None:
            values.extend([np.nan] * 16)
        else:
            values.extend(
                matrix.GetElement(row, col)
                for row in range(4)
                for col in range(4)
            )
        values.append(float(dz))
        payload = np.asarray(values, dtype='<f8').tobytes()
        return hashlib.sha256(payload).hexdigest()[:16]

    _gpr_event_csv_fieldnames = staticmethod(EventLearning._gpr_event_csv_fieldnames)

    _gpr_sweep_replay_fieldnames = staticmethod(EventLearning._gpr_sweep_replay_fieldnames)

    _gpr_event_required_fieldnames = classmethod(lambda cls: set(cls._gpr_event_csv_fieldnames()).difference(cls._gpr_sweep_replay_fieldnames()))

    def record_gpr_data_point(
        self,
        sample_index=None,
        command_send_time=np.nan,
        command_send_monotonic=np.nan,
        command_done_time=np.nan,
        command_done_monotonic=np.nan,
        settle_end_monotonic=np.nan,
        frame_id_at_done=-1,
        measurement_valid=True,
        invalid_reason='',
        world_to_tip_override=None,
        averaging_metadata=None,
    ):
        """Record one settled boundary of the command-event data sequence."""
        self.last_gpr_record_measurement_valid = False
        self.last_gpr_record_invalid_reason = ''
        self.last_gpr_csv_write_error = ''
        if not self.gpr_pose_data_file:
            self.last_gpr_csv_write_error = 'GPR CSV path is empty'
            return False

        requested_valid = bool(measurement_valid)
        frame_valid, frame_reason = self._gpr_boundary_measurement_status(
            minimum_receive_monotonic=(
                settle_end_monotonic if np.isfinite(settle_end_monotonic) else None
            ),
            minimum_frame_id=(frame_id_at_done if int(frame_id_at_done) >= 0 else None),
        )
        measurement_valid = bool(requested_valid and frame_valid)
        if requested_valid and not frame_valid:
            invalid_reason = frame_reason
        elif not requested_valid and not invalid_reason:
            invalid_reason = 'measurement_rejected_by_caller'
        # A supplied averaged transform is evidence even when the caller marks
        # it invalid.  Keep its Act_* values and express rejection exclusively
        # through MeasurementValid/InvalidReason.
        world_to_tip = world_to_tip_override
        if measurement_valid and world_to_tip is None:
            world_to_tip = self.calculate_latest_raw_world_to_tip_transform()
        if measurement_valid and world_to_tip is None:
            measurement_valid = False
            invalid_reason = 'raw_world_to_tip_composition_failed'

        state = np.asarray(self.current_axis_state, dtype=float).reshape(4)
        motion_mismatch_max_abs_mm = np.nan
        if world_to_tip is not None:
            # 1. 提取原始 Tip 位姿 (原封不动记录入 CSV，保留最原始证据)
            pos_actual = [world_to_tip.GetElement(i, 3) for i in range(3)]
            rot_mat = np.eye(3)
            for r in range(3):
                for c in range(3): rot_mat[r, c] = world_to_tip.GetElement(r, c)
            rotation = R.from_matrix(rot_mat)
            rot_vec = rotation.as_rotvec()
            quaternion = rotation.as_quat()

            # --- [极其核心的修复：使用虚拟直线 (Platform) 替代探针末端进行 IK 解算] ---
            try:
                q_measured = self._axis_state_from_world_to_tip(world_to_tip)
                act_x1, act_y1, act_x2, act_y2 = q_measured
            except Exception as e:
                print(f"GPR 记录时 IK 解算失败: {e}")
                measurement_valid = False
                invalid_reason = 'axis_reconstruction_failed'
                act_x1, act_y1, act_x2, act_y2 = np.nan, np.nan, np.nan, np.nan
            if np.all(np.isfinite([act_x1, act_y1, act_x2, act_y2])):
                q_measured = np.asarray(q_measured, dtype=float).reshape(4)
                previous_valid_q = getattr(
                    self, 'sweep_last_valid_q_m', None
                )
                previous_valid_command = getattr(
                    self, 'sweep_last_valid_command_state', None
                )
                if previous_valid_q is not None and previous_valid_command is not None:
                    measured_motion = (
                        q_measured
                        - np.asarray(previous_valid_q, dtype=float).reshape(4)
                    )
                    commanded_motion = (
                        state
                        - np.asarray(
                            previous_valid_command, dtype=float
                        ).reshape(4)
                    )
                    motion_mismatch_max_abs_mm = float(np.max(np.abs(
                        measured_motion - commanded_motion
                    )))
                    if motion_mismatch_max_abs_mm > float(
                        self.gpr_ndi_max_boundary_jump_mm
                    ):
                        mismatch_reason = (
                            'ndi_motion_mismatch:'
                            f'{motion_mismatch_max_abs_mm:.6g}mm'
                        )
                        measurement_valid = False
                        invalid_reason = (
                            f'{invalid_reason}|{mismatch_reason}'
                            if invalid_reason else mismatch_reason
                        )
                if measurement_valid:
                    self.sweep_last_valid_q_m = q_measured.copy()
            # -----------------------------------------------------------------
        else:
            measurement_valid = False
            pos_actual = [np.nan, np.nan, np.nan]
            rot_vec = [np.nan, np.nan, np.nan]
            quaternion = [np.nan, np.nan, np.nan, np.nan]
            act_x1, act_y1, act_x2, act_y2 = np.nan, np.nan, np.nan, np.nan

        boundary_index = int(sample_index if sample_index is not None else -1)
        event_role = str(getattr(
            self, 'sweep_current_event_role', 'sweep'
        ) or 'sweep')
        visibility_cell = self._gpr_visibility_cell_label(
            self._gpr_visibility_cell(state)
        )
        boundary_record_wall = time.time()
        boundary_record_monotonic = time.monotonic()
        average_info = dict(averaging_metadata or {})
        default_frame_count = 1 if measurement_valid else 0
        average_frame_count = int(average_info.get(
            'frame_count', default_frame_count
        ))
        average_target_count = int(average_info.get(
            'target_frame_count', default_frame_count
        ))
        average_start_frame = int(average_info.get(
            'start_frame_id',
            getattr(self, 'latest_ndi_frame_id', -1)
            if measurement_valid else -1,
        ))
        average_end_frame = int(average_info.get(
            'end_frame_id',
            getattr(self, 'latest_ndi_frame_id', -1)
            if measurement_valid else -1,
        ))
        data_row = {
            'SchemaVersion': self.gpr_data_schema_version,
            'SampleMode': 'command_event_done',
            'SessionId': self.sweep_session_id,
            'BoundaryIndex': boundary_index,
            'SweepPhaseGenerator': self.gpr_sweep_phase_generator,
            'SweepSeed': int(self.gpr_sweep_seed),
            'SweepCandidateCount': int(self.gpr_sweep_phase_candidate_count),
            'SweepSelectedCandidate': int(self.gpr_sweep_selected_candidate),
            'SweepCoverageBinsPerAxis': int(
                self.gpr_sweep_coverage_bins_per_axis
            ),
            'SweepCoverageCells': int(self.gpr_sweep_coverage_cells),
            'SweepCoverageTotalCells': int(
                self.gpr_sweep_coverage_total_cells
            ),
            'SweepCoverageFraction': float(
                self.gpr_sweep_coverage_fraction
            ),
            'SweepMaxAbsAxisCorrelation': float(
                self.gpr_sweep_max_abs_correlation
            ),
            'EventRole': event_role,
            'SegmentId': int(getattr(self, 'sweep_segment_id', 0)),
            'VisibilityCell': visibility_cell,
            'RecoveryReason': '',   # no recovery rows: every event is a planned sweep command
            'CommandStepCapMm': float(getattr(
                self, 'sweep_current_step_cap_mm', np.nan
            )),
            'PreviousCommandId': boundary_index - 1 if boundary_index > 0 else -1,
            'MeasurementValid': int(bool(measurement_valid)),
            'InvalidReason': '' if measurement_valid else str(invalid_reason),
            'CommandSendWallTime': float(command_send_time),
            'CommandSendMonoTime': float(command_send_monotonic),
            'CommandDoneWallTime': float(command_done_time),
            'CommandDoneMonoTime': float(command_done_monotonic),
            'SettleEndMonoTime': float(settle_end_monotonic),
            'BoundaryRecordWallTime': boundary_record_wall,
            'BoundaryRecordMonoTime': boundary_record_monotonic,
            'NdiFrameId': int(getattr(self, 'latest_ndi_frame_id', -1)),
            'NdiDeviceTimestamp': getattr(self, 'latest_ndi_timestamp', np.nan),
            'NdiReceiveWallTime': getattr(self, 'latest_ndi_receive_time', np.nan),
            'NdiReceiveMonoTime': getattr(self, 'latest_ndi_receive_monotonic', np.nan),
            **self._paper_boundary_clock_fields(average_info),
            'NdiFrameIdAtDone': int(frame_id_at_done),
            'TrackingQuality': getattr(self, 'latest_ndi_quality', np.nan),
            'NdiAverageFrameCount': average_frame_count,
            'NdiAverageTargetFrameCount': average_target_count,
            'NdiAverageStartFrameId': average_start_frame,
            'NdiAverageEndFrameId': average_end_frame,
            'NdiAverageSpanMs': float(average_info.get('span_ms', 0.0)),
            'NdiAverageTranslationRmsMm': float(average_info.get(
                'translation_rms_mm', 0.0 if measurement_valid else np.nan
            )),
            'NdiAverageRotationRmsDeg': float(average_info.get(
                'rotation_rms_deg', 0.0 if measurement_valid else np.nan
            )),
            'NdiAverageQualityMean': float(average_info.get(
                'quality_mean',
                getattr(self, 'latest_ndi_quality', np.nan)
                if measurement_valid else np.nan,
            )),
            'NdiAverageAxisRmsMaxMm': float(average_info.get(
                'axis_rms_max_mm', np.nan
            )),
            'NdiAverageAxisRangeMaxMm': float(average_info.get(
                'axis_range_max_mm', np.nan
            )),
            'MotionMismatchMaxAbsMm': float(motion_mismatch_max_abs_mm),
            'MotionMismatchLimitMm': float(
                self.gpr_ndi_max_boundary_jump_mm
            ),
            'X1': state[0], 'Y1': state[1], 'X2': state[2], 'Y2': state[3],
            'Act_X': pos_actual[0], 'Act_Y': pos_actual[1], 'Act_Z': pos_actual[2],
            'Act_Qx': quaternion[0], 'Act_Qy': quaternion[1],
            'Act_Qz': quaternion[2], 'Act_Qw': quaternion[3],
            'Act_Rx': rot_vec[0], 'Act_Ry': rot_vec[1], 'Act_Rz': rot_vec[2],
            'Act_q1': act_x1, 'Act_q2': act_y1,
            'Act_q3': act_x2, 'Act_q4': act_y2,
            'SpeedSetting': self.gpr_speed_setting,
            'AccelerationSetting': self.gpr_acceleration_setting,
            'LoadCondition': self.gpr_load_condition,
            'CalibrationVersion': self._gpr_calibration_signature(),
            'ToolCalibrationVersion': self._gpr_tool_signature(),
            'AcquisitionStrategy': getattr(self, 'gpr_acquisition_strategy', 'legacy'),
            'ActiveSelectionId': int((getattr(self, 'p1_last_selection', None) or {}).get('selection_index', 0)),
            'ActiveScore': float((getattr(self, 'p1_last_selection', None) or {}).get('score', np.nan)),
            'ActiveGeometryGain': float((getattr(self, 'p1_last_selection', None) or {}).get('geometry_gain', np.nan)),
            'ActivePhysicalGain': float((getattr(self, 'p1_last_selection', None) or {}).get('physical_gain', np.nan)),
            'ActiveTaskVariance': float((getattr(self, 'p1_last_selection', None) or {}).get('predictive_task_variance', np.nan)),
            'PlannedSettleMs': float(self.gpr_sweep_settle_ms),
            'P2FeatureQueryMonoTime': float(getattr(self,'sweep_feature_query_monotonic',command_send_monotonic)),
            'P2MemoryVersion': P2_MEMORY_VERSION,
            'P2PlayRadiusSmallMm': float(self.p2_play_radii_mm[0]),
            'P2PlayRadiusLargeMm': float(self.p2_play_radii_mm[1]),
        }
        for axis in range(4):
            data_row[f'SweepCarrierPhase{axis + 1}'] = float(
                self.gpr_sweep_carrier_phase[axis]
            )
            data_row[f'SweepModulationPhase{axis + 1}'] = float(
                self.gpr_sweep_modulation_phase[axis]
            )

        try:
            file_exists = os.path.exists(self.gpr_pose_data_file)
            fieldnames = self._gpr_event_csv_fieldnames()
            with open(
                self.gpr_pose_data_file,
                'a',
                encoding='utf-8',
                newline='',
            ) as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()
                data_row['MeasurementPolicy'] = str(self.gpr_measurement_policy)
                writer.writerow(data_row)
            self.sweep_boundary_audit_rows.append(dict(data_row))
            self._update_p1p2_after_csv(data_row)
            self.last_gpr_record_measurement_valid = bool(measurement_valid)
            self.last_gpr_record_invalid_reason = (
                '' if measurement_valid else str(invalid_reason)
            )
            return True
        except Exception as e:
            self.last_gpr_csv_write_error = (
                f'{self.gpr_pose_data_file}: {type(e).__name__}: {e}'
            )
            print(f"GPR 数据写入失败: {self.last_gpr_csv_write_error}")
            return False

    def get_theoretical_pose_in_base(self, axis_state):
        if not self.base_to_tip_is_calibrated:
            return np.eye(4)

        x1, y1, x2, y2 = axis_state
        T_CD = calculateT_CD(x1, y1, x2, y2)

        translation1 = np.eye(4)
        translation1[:3, 3] = [x2, y2, 0]

        T_Platform_to_Tip = self.vtk_to_numpy(self.base_to_tip_calibration)

        # 纯机构运动学：Base -> Platform -> Tip
        T_Tip_in_Base = translation1 @ T_CD @ T_Platform_to_Tip

        return T_Tip_in_Base

    def _populate_gpr_data_legacy_single_session(self):
        """Build audited [q_m_i, q_m_i-1, u_i, u_i-1] -> d_i samples."""
        import csv
        import glob

        audited = glob.glob(os.path.join(
            self.calibration_save_dir, 'gpr_pose_data_event_v5_*.csv'
        ))
        if audited:
            self.gpr_pose_data_file = max(audited, key=os.path.getmtime)
        else:
            slicer.util.warningDisplay(
                "未找到按命令事件采集的数据，请先点击“开始扫频采集”。"
            )
            return

        self.gpr_X = []
        self.gpr_y = []
        self.gpr_reversal_sample_counts = np.zeros(4, dtype=int)

        try:
            with open(self.gpr_pose_data_file, 'r', encoding='utf-8') as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) < 4:
                raise ValueError("按命令事件记录不足")

            def validate_audited_rows():
                required_fields = self._gpr_event_required_fieldnames()
                missing_fields = required_fields.difference(rows[0])
                if missing_fields:
                    raise ValueError(
                        f"Schema-v5 event CSV is missing fields: {sorted(missing_fields)}"
                    )
                for row in rows:
                    if int(row.get('SchemaVersion', -1)) != self.gpr_data_schema_version:
                        raise ValueError("GPR 命令事件数据格式版本不匹配")
                    if row.get('SampleMode') != 'command_event_done':
                        raise ValueError("GPR 数据不是命令完成事件模式")
                session_ids = {row['SessionId'] for row in rows}
                if len(session_ids) != 1:
                    raise ValueError("单个训练文件包含多个命令事件会话")
                calibration_versions = {
                    row['CalibrationVersion'].strip() for row in rows
                }
                if '' in calibration_versions or len(calibration_versions) != 1:
                    raise ValueError(
                        "A command-event session must use one calibration version"
                    )
                event_index = np.array([int(row['BoundaryIndex']) for row in rows], dtype=int)
                if not np.all(np.diff(event_index) == 1):
                    raise ValueError("命令事件编号不连续")
                if event_index[0] != 0:
                    raise ValueError("The first command-event boundary must be index 0")
                previous_command_id = np.array([
                    int(row['PreviousCommandId']) for row in rows
                ], dtype=int)
                expected_previous_id = event_index - 1
                expected_previous_id[0] = -1
                if not np.array_equal(previous_command_id, expected_previous_id):
                    raise ValueError("PreviousCommandId does not match boundary indexing")

                validity_code = np.array([
                    int(row['MeasurementValid']) for row in rows
                ], dtype=int)
                if np.any((validity_code != 0) & (validity_code != 1)):
                    raise ValueError("MeasurementValid must be either 0 or 1")
                row_valid = validity_code.astype(bool)
                invalid_reason = np.array([
                    row['InvalidReason'].strip() for row in rows
                ], dtype=object)
                if np.any(~row_valid & (invalid_reason == '')):
                    raise ValueError("Invalid boundaries must include InvalidReason")
                # A complete sweep may start with NDI unavailable. Invalid B0
                # is audited and downstream samples exclude its history.
                frame_id = np.array([int(row['NdiFrameId']) for row in rows], dtype=int)
                ndi_timestamp = np.array([
                    float(row['NdiDeviceTimestamp']) for row in rows
                ], dtype=float)
                receive_time = np.array([
                    float(row['NdiReceiveMonoTime']) for row in rows
                ], dtype=float)
                record_time = np.array([
                    float(row['BoundaryRecordMonoTime']) for row in rows
                ], dtype=float)
                send_time = np.array([
                    float(row['CommandSendMonoTime']) for row in rows
                ], dtype=float)
                done_time = np.array([
                    float(row['CommandDoneMonoTime']) for row in rows
                ], dtype=float)
                settle_end_time = np.array([
                    float(row['SettleEndMonoTime']) for row in rows
                ], dtype=float)
                frame_id_at_done = np.array([
                    int(row['NdiFrameIdAtDone']) for row in rows
                ], dtype=int)
                if np.any(~np.isfinite(record_time)):
                    raise ValueError("Every boundary is missing its host record time")
                if np.any(np.diff(record_time) <= 0.0):
                    raise ValueError("Boundary record times must be strictly increasing")
                if (
                    np.isfinite(send_time[0])
                    or np.isfinite(done_time[0])
                    or np.isfinite(settle_end_time[0])
                    or frame_id_at_done[0] >= 0
                ):
                    raise ValueError(
                        "The initial boundary cannot reference a preceding command"
                    )
                if np.any(row_valid & (
                    (frame_id < 0)
                    | ~np.isfinite(ndi_timestamp)
                    | ~np.isfinite(receive_time)
                    | ~np.isfinite(record_time)
                )):
                    raise ValueError("有效事件缺少可审计的 NDI 时间信息")
                frame_age = record_time - receive_time
                if np.any(row_valid & (
                    (frame_age < -1e-3)
                    | (frame_age > self.gpr_max_ndi_frame_age_s)
                )):
                    raise ValueError("有效事件的 NDI 帧超过新鲜度阈值")
                valid_indices = np.flatnonzero(row_valid)
                if len(valid_indices) >= 2:
                    if np.any(np.diff(frame_id[valid_indices]) <= 0):
                        raise ValueError("有效事件中存在重复或倒序 NDI 帧")
                    if np.any(np.diff(ndi_timestamp[valid_indices]) < 0.0):
                        raise ValueError("NDI 时间戳不是严格递增")
                    if np.any(np.diff(receive_time[valid_indices]) <= 0.0):
                        raise ValueError("NDI 本机接收时间不是严格递增")
                # Row i contains the state after command i-1. The first row
                # has no preceding command; all later rows must have one.
                if np.any(~np.isfinite(send_time[1:])):
                    raise ValueError("命令事件缺少发送或完成时间")
                if np.any(row_valid[1:] & ~np.isfinite(done_time[1:])):
                    raise ValueError("A valid event is missing command completion time")
                completed_event = np.isfinite(done_time[1:])
                incomplete_rows = np.flatnonzero(~completed_event) + 1
                if len(incomplete_rows):
                    if (
                        len(incomplete_rows) != 1
                        or incomplete_rows[0] != len(rows) - 1
                        or row_valid[incomplete_rows[0]]
                        or invalid_reason[incomplete_rows[0]]
                           != 'command_completion_timeout'
                    ):
                        raise ValueError(
                            "Only a terminal command-completion timeout may lack DONE"
                        )
                if np.any(completed_event & (done_time[1:] < send_time[1:])):
                    raise ValueError("命令完成时间早于发送时间")
                if np.any(completed_event & (record_time[1:] < done_time[1:])):
                    raise ValueError("事件量测时间早于命令完成时间")
                if np.any(completed_event & ~np.isfinite(settle_end_time[1:])):
                    raise ValueError("Completed events are missing settling-end times")
                if np.any(completed_event & np.isfinite(settle_end_time[1:]) & (
                    settle_end_time[1:] < done_time[1:]
                )):
                    raise ValueError("Settling ends before command completion")
                if np.any(row_valid[1:] & (receive_time[1:] < settle_end_time[1:])):
                    raise ValueError("A valid NDI frame was received before settling ended")
                if np.any(row_valid[1:] & (frame_id[1:] <= frame_id_at_done[1:])):
                    raise ValueError("A valid boundary frame is not newer than the done frame")
                command_duration = done_time[1:] - send_time[1:]
                if np.any(completed_event & (command_duration <= 0.0)):
                    raise ValueError("Command duration must be positive")
                if np.any(completed_event & (
                    command_duration > float(self.gpr_command_timeout_s)
                )):
                    raise ValueError("Command duration exceeds the configured timeout")
                return row_valid

            row_valid = validate_audited_rows()

            q_m = np.array([
                [float(row['Act_q1']), float(row['Act_q2']),
                 float(row['Act_q3']), float(row['Act_q4'])]
                for row in rows
            ], dtype=float)
            q_c = np.array([
                [float(row['X1']), float(row['Y1']),
                 float(row['X2']), float(row['Y2'])]
                for row in rows
            ], dtype=float)
            row_valid &= np.all(np.isfinite(q_m), axis=1)
            row_valid &= np.all(np.isfinite(q_c), axis=1)

            command = q_c[1:] - q_c[:-1]
            command_valid = (
                np.all(np.isfinite(command), axis=1)
                & (np.max(np.abs(command), axis=1) <= self.gpr_training_max_increment)
            )
            realized = q_m[1:] - q_m[:-1]
            residual = command - realized
            motion_mismatch_valid = (
                np.all(np.isfinite(residual), axis=1)
                & (
                    np.max(np.abs(residual), axis=1)
                    <= float(self.gpr_ndi_max_boundary_jump_mm)
                )
            )

            for i in range(1, len(rows) - 1):
                if not (row_valid[i - 1] and row_valid[i] and row_valid[i + 1]):
                    continue
                if not (
                    command_valid[i - 1] and command_valid[i]
                    and motion_mismatch_valid[i - 1]
                    and motion_mismatch_valid[i]
                ):
                    continue
                self.gpr_X.append(np.concatenate([
                    q_m[i], q_m[i - 1], command[i], command[i - 1]
                ]))
                self.gpr_y.append(residual[i])
                self.gpr_reversal_sample_counts += (
                    (np.abs(command[i]) > self.gpr_reversal_command_epsilon)
                    & (np.abs(command[i - 1]) > self.gpr_reversal_command_epsilon)
                    & (command[i] * command[i - 1] < 0.0)
                ).astype(int)

            if len(self.gpr_X) < 5:
                raise ValueError("有效按命令事件样本少于 5 个")
            if np.any(
                self.gpr_reversal_sample_counts
                < self.gpr_min_reversal_samples_per_axis
            ):
                raise ValueError(
                    "命令事件数据换向覆盖不足: "
                    f"per-axis={self.gpr_reversal_sample_counts.tolist()}, "
                    f"required={self.gpr_min_reversal_samples_per_axis}"
                )
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    f"单 GPR 命令事件数据集: samples={len(self.gpr_X)}, "
                    f"reversals={self.gpr_reversal_sample_counts.tolist()}, "
                    f"file={os.path.basename(self.gpr_pose_data_file)}"
                )
        except Exception as exc:
            print(f"解析 GPR 命令事件数据失败: {exc}")
            self.gpr_X = []
            self.gpr_y = []
            self.gpr_model = None
            self.gpr_scaler = None
            self.gpr_reversal_sample_counts = np.zeros(4, dtype=int)
            self.is_gpr_trained = False
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(f"GPR 数据拒绝训练: {exc}")

    def _available_gpr_session_paths(self):
        patterns = [
            os.path.join(self.gpr_session_data_dir, 'gpr_pose_data_event_v5_*.csv'),
            os.path.join(self.calibration_save_dir, 'gpr_pose_data_event_v5_*.csv'),
        ]
        paths = []
        for pattern in patterns:
            paths.extend(glob.glob(pattern))
        return sorted(set(map(os.path.abspath, paths)), key=os.path.getmtime)

    def _update_gpr_selection_label(self):
        if not hasattr(self.ui, 'gprSessionSelectionLabel'):
            return
        if self.gpr_selected_training_files:
            self.ui.gprSessionSelectionLabel.text = (
                f'已选择训练会话：{len(self.gpr_selected_training_files)}'
            )
        else:
            available = len(self._available_gpr_session_paths())
            self.ui.gprSessionSelectionLabel.text = (
                f'已选择训练会话：0（可用 {available} 个）'
            )
        if hasattr(self.ui, 'gprCalibrationSelectionLabel'):
            count = len(self.gpr_uncertainty_calibration_files)
            self.ui.gprCalibrationSelectionLabel.text = (
                f'不确定性校准会话：{count}'
            )

    @staticmethod
    def _normalize_qfiledialog_paths(selected):
        """Normalize PyQt/PythonQt single- and multi-file dialog results."""
        if selected is None:
            return []
        # PyQt commonly returns (QStringList, selectedFilter), whereas
        # Slicer/PythonQt may return a bare string when exactly one file was
        # chosen.  A bare string must be treated as one path, not an iterable
        # of path characters.
        if isinstance(selected, tuple):
            selected = selected[0] if selected else []
        if isinstance(selected, (str, bytes, os.PathLike)):
            selected = [selected]
        else:
            try:
                selected = list(selected)
            except TypeError:
                selected = [selected]
        return sorted({
            os.path.abspath(os.fsdecode(path))
            for path in selected
            if os.fsdecode(path).strip()
        })

    def onSelectGprTrainingSessionsButton(self):
        if not self._guard_runtime_mutation('选择训练会话'):
            return
        if getattr(self, 'sweep_active', False):
            slicer.util.warningDisplay('请先结束当前 GPR 数据采集会话。')
            return
        self._ensure_experiment_data_dirs()
        selected = qt.QFileDialog.getOpenFileNames(
            None,
            '选择 schema-v5 训练会话',
            self.gpr_session_data_dir,
            'Command-event CSV (*.csv)',
        )
        paths = self._normalize_qfiledialog_paths(selected)
        if paths:
            self.gpr_selected_training_files = paths
        self._update_gpr_selection_label()
        if paths and hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                f'已选择 {len(self.gpr_selected_training_files)} 个训练会话。'
            )

    def onSelectGprCalibrationSessionsButton(self):
        if not self._guard_runtime_mutation('选择校准会话'):
            return
        if self._experiment_is_busy():
            slicer.util.warningDisplay('请先停止当前运动或实验。')
            return
        selected = qt.QFileDialog.getOpenFileNames(
            None,
            '选择不确定性校准会话',
            self.gpr_session_data_dir,
            'Command-event CSV (*.csv)',
        )
        paths = self._normalize_qfiledialog_paths(selected)
        if paths:
            self.gpr_uncertainty_calibration_files = paths
        self._update_gpr_selection_label()
        if paths and hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                f'已选择 {len(paths)} 个不确定性校准会话。'
            )

    _build_gpr_samples_from_csvs = EventLearning._build_gpr_samples_from_csvs

    def populate_gpr_data(self):
        """Merge explicitly selected, compatible schema-v5 sessions."""
        csv_paths = list(self.gpr_selected_training_files)
        if not csv_paths:
            self.gpr_pose_data_file = None
            self.gpr_X = []
            self.gpr_y = []
            self.gpr_model = None
            self.gpr_scaler = None
            self.gpr_reversal_sample_counts = np.zeros(4, dtype=int)
            self.gpr_training_source_files = []
            self.gpr_training_session_ids = []
            self.gpr_training_condition_signature = []
            self.gpr_training_calibration_version = None
            self.gpr_training_raw_sample_count = 0
            self.is_gpr_trained = False
            slicer.util.warningDisplay(
                "尚未选择训练会话。请点击“选择训练会话”。"
            )
            return

        try:
            samples, metadata = self._build_gpr_samples_from_csvs(csv_paths)
            if len(samples) < 5:
                raise ValueError('有效按命令事件样本少于 5 个')

            reversal_counts = np.zeros(4, dtype=int)
            for sample in samples:
                features = np.asarray(sample['features'], dtype=float)
                current = features[12:16]
                previous = features[16:20]
                reversal_counts += (
                    (np.abs(current) > self.gpr_reversal_command_epsilon)
                    & (np.abs(previous) > self.gpr_reversal_command_epsilon)
                    & (current * previous < 0.0)
                ).astype(int)
            if np.any(
                reversal_counts < self.gpr_min_reversal_samples_per_axis
            ):
                raise ValueError(
                    '命令事件数据换向覆盖不足: '
                    f'per-axis={reversal_counts.tolist()}, '
                    f'required={self.gpr_min_reversal_samples_per_axis}'
                )

            self.gpr_training_raw_sample_count = len(samples)
            fit_samples = self._select_session_balanced_gpr_samples(samples)
            fit_reversal_counts = np.zeros(4, dtype=int)
            for sample in fit_samples:
                features = np.asarray(sample['features'], dtype=float)
                current = features[12:16]
                previous = features[16:20]
                fit_reversal_counts += (
                    (np.abs(current) > self.gpr_reversal_command_epsilon)
                    & (np.abs(previous) > self.gpr_reversal_command_epsilon)
                    & (current * previous < 0.0)
                ).astype(int)
            if np.any(
                fit_reversal_counts < self.gpr_min_reversal_samples_per_axis
            ):
                raise ValueError(
                    '会话均衡下采样后的换向覆盖不足: '
                    f'{fit_reversal_counts.tolist()}'
                )
            self.gpr_X = [sample['features'] for sample in fit_samples]
            self.gpr_y = [sample['target_delta_d'] for sample in fit_samples]
            self.gpr_reversal_sample_counts = fit_reversal_counts.astype(int)
            self.gpr_pose_data_file = csv_paths[-1]
            self.gpr_training_source_files = list(metadata['source_files'])
            self.gpr_training_session_ids = list(metadata['session_ids'])
            self.gpr_training_condition_signature = list(
                metadata['condition_signature']
            )
            self.gpr_training_calibration_version = metadata[
                'calibration_version'
            ]
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    '合并 GPR 命令事件数据集: '
                    f'sessions={len(self.gpr_training_session_ids)}, '
                    f'raw_samples={self.gpr_training_raw_sample_count}, '
                    f'fit_samples={len(self.gpr_X)}, '
                    f'reversals={self.gpr_reversal_sample_counts.tolist()}'
                )
        except Exception as exc:
            print(f'解析 GPR 多 session 命令事件数据失败: {exc}')
            self.gpr_X = []
            self.gpr_y = []
            self.gpr_model = None
            self.gpr_scaler = None
            self.gpr_reversal_sample_counts = np.zeros(4, dtype=int)
            self.gpr_training_source_files = []
            self.gpr_training_session_ids = []
            self.gpr_training_condition_signature = []
            self.gpr_training_calibration_version = None
            self.gpr_training_raw_sample_count = 0
            self.is_gpr_trained = False
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(f'GPR 数据拒绝训练: {exc}')

    def _select_session_balanced_gpr_samples(self, samples):
        """Deterministically cap exact-GP cost while retaining every session."""
        limit = max(int(self.gpr_training_max_samples), 5)
        if len(samples) <= limit:
            return list(samples)
        groups = {}
        for sample in samples:
            groups.setdefault(str(sample['session_id']), []).append(sample)
        session_ids = sorted(groups)
        if len(session_ids) > limit:
            raise ValueError(
                '会话数量超过精确 GPR 的最大拟合样本数，请提高上限或减少会话。'
            )
        base_quota, remainder = divmod(limit, len(session_ids))
        selected = []
        for group_index, session_id in enumerate(session_ids):
            group = groups[session_id]
            quota = base_quota + (1 if group_index < remainder else 0)
            quota = min(max(quota, 1), len(group))
            indices = np.linspace(0, len(group) - 1, quota, dtype=int)
            selected.extend(group[index] for index in np.unique(indices))
        return selected


    def _predict_gpr_samples(self, samples, apply_calibration=True):
        features = np.asarray([sample['features'] for sample in samples])
        if features.shape[1] != int(self.gpr_scaler.n_features_in_):
            raise ValueError('evaluation feature width does not match loaded model')
        truth = np.asarray([sample['target_delta_d'] for sample in samples])
        prediction = np.zeros_like(truth)
        std = np.zeros_like(truth)
        for index, feature in enumerate(features):
            mean_i, variance_i = self._predict_multioutput_gp(
                self.gpr_model, self.gpr_scaler, feature,
                apply_calibration=apply_calibration,
            )
            prediction[index] = mean_i
            std[index] = np.sqrt(np.maximum(variance_i, 0.0))
        return truth, prediction, std

    def _validate_gpr_evaluation_metadata(self, metadata, role):
        reused_sessions = set(metadata['session_ids']).intersection(
            map(str, self.gpr_training_session_ids)
        )
        if reused_sessions:
            raise ValueError(
                f'{role}数据包含训练时使用的 SessionId: '
                + ', '.join(sorted(reused_sessions))
            )
        tool_version = str(getattr(self, 'gpr_training_tool_calibration_version', '') or '').strip()
        data_tool = str(metadata.get('tool_calibration_version', '') or '').strip()
        if tool_version and data_tool:
            compatible = tool_version == data_tool
        else:
            compatible = metadata['calibration_version'] == self.gpr_training_calibration_version
        if not compatible:
            raise ValueError(f'{role}会话与模型的标定版本不一致')
        if tuple(metadata['condition_signature']) != tuple(
            self.gpr_training_condition_signature
        ):
            raise ValueError(f'{role}会话与模型的速度、加速度或负载条件不一致')


    def load_gpr_model(self, model_path=None):
        """Validate a complete candidate before replacing any trusted runtime state."""
        if not self._guard_runtime_mutation('加载模型'):
            return False
        candidate_path = str(self.gpr_model_file if model_path is None else model_path)
        try:
            import io
            # Deserialize the exact bytes whose digest will identify the live model.
            with open(candidate_path, 'rb') as stream:
                payload = stream.read()
            source_digest = hashlib.sha256(payload).hexdigest()
            bundle = joblib.load(io.BytesIO(payload))
            if isinstance(bundle, dict) and not str(
                    bundle.get('tool_calibration_version', '') or '').strip():
                sidecar_path = candidate_path + '.tool_calibration.json'
                if os.path.isfile(sidecar_path):
                    try:
                        with open(sidecar_path, encoding='utf-8') as handle:
                            sidecar_digest = str(json.load(handle).get(
                                'tool_calibration_version', '') or '').strip()
                        if sidecar_digest:
                            bundle = dict(bundle)
                            bundle['tool_calibration_version'] = sidecar_digest
                    except (OSError, ValueError):
                        pass
            if isinstance(bundle, (list, tuple)) and len(bundle) == 2:
                raise ValueError("拒绝加载旧 GPR 工件：其输入不是命令事件量测特征")
            if not isinstance(bundle, dict) or int(
                bundle.get('format_version', -1)
            ) not in (8, 9, 10):
                raise ValueError("GPR 工件不是单个按命令事件模型")
            if bundle.get('target') != 'direct_command_event_residual':
                raise ValueError("GPR 目标不是直接命令事件残差")
            if bundle.get('sample_mode') != 'command_event_done':
                raise ValueError("GPR 工件不是命令完成事件模式")
            if bundle.get('data_schema_version') != self.gpr_data_schema_version:
                raise ValueError("GPR artifact data schema does not match schema v5")
            model_format_version = int(bundle['format_version'])
            expected_order = (
                ['q_m_i', 'q_m_im1', 'candidate_u_i', 'u_im1']
                if model_format_version == 8
                else [
                    'q_m_i', 'q_m_im1', 'q_m_im2',
                    'candidate_u_i', 'u_im1', 'u_im2',
                    'tracking_error_i', 'reversal_i',
                ]
            )
            if model_format_version == 10:expected_order = P2_FEATURE_ORDER
            if bundle.get('feature_order') != expected_order:
                raise ValueError("GPR 特征顺序不匹配")

            condition_signature = bundle.get('condition_signature')
            if not isinstance(condition_signature, (list, tuple)) or len(condition_signature) != 3:
                raise ValueError("GPR artifact 缺少速度/加速度/负载条件签名")
            condition_key(condition_signature)  # Validate numeric speed/acceleration.
            calibration_version = str(bundle.get('calibration_version', '')).strip()
            tool_version = str(bundle.get('tool_calibration_version', '') or '').strip()
            if not calibration_version:
                raise ValueError("GPR artifact 缺少标定版本")

            reversal_counts = np.asarray(
                bundle.get('reversal_sample_counts', []), dtype=int
            )
            if reversal_counts.shape != (4,):
                raise ValueError("模型缺少四通道换向覆盖统计")
            if np.any(reversal_counts < self.gpr_min_reversal_samples_per_axis):
                raise ValueError("模型训练数据未覆盖足够的逐通道换向样本")

            model = bundle['model']
            scaler = bundle['scaler']
            model_family = str(
                bundle.get('model_family', 'gpr')
            ).strip().lower()
            if model_family not in ('gpr', 'axiswise_hybrid_v1', 'physical_memory_gpr', 'memory_gpr'):
                raise ValueError(
                    f'不支持的残差模型类型: {model_family}'
                )
            expected_feature_count = {8:16, 9:32, 10:P2_FEATURE_COUNT}[model_format_version]
            if (model_format_version == 10) != (model_family in ('physical_memory_gpr','memory_gpr')):
                raise ValueError('physical-memory model format/family mismatch')
            radii = np.asarray(self.p2_play_radii_mm, dtype=float)
            relaxation = float(self.p2_relaxation_s)
            if model_format_version == 10:
                physical = bundle.get('physical_memory') or {}
                ablation = str(physical.get('ablation','none'))
                if ablation not in ('none','no_stop','no_dwell') or getattr(model,'p2_ablation_','none')!=ablation:
                    raise ValueError('P2 mechanism mask does not match model metadata')
                if (physical.get('version') != P2_MEMORY_VERSION
                        or getattr(model, 'memory_version_', '') != P2_MEMORY_VERSION):
                    raise ValueError('physical-memory state version mismatch')
                coefficients = np.asarray(getattr(model,'physical_mean_coefficients_',[]))
                if coefficients.shape != (4,5) or not np.all(np.isfinite(coefficients)):
                    raise ValueError('invalid physical mean coefficients')
                radii = np.asarray(physical.get('play_radii_mm',[]),dtype=float)
                if radii.shape != (2,) or np.any(~np.isfinite(radii)) or np.any(radii<=0):
                    raise ValueError('invalid physical-memory radii')
                if not np.array_equal(radii, np.asarray(model.play_radii_mm_)):
                    raise ValueError('model/memory radii mismatch')
                relaxation = float(physical.get('relaxation_s',0))
                if relaxation <= 0 or not np.isfinite(relaxation) or relaxation != model.relaxation_s_:
                    raise ValueError('invalid physical relaxation time')
            if int(getattr(scaler, 'n_features_in_', -1)) != expected_feature_count:
                raise ValueError(
                    f"残差模型标准化器不是 {expected_feature_count} 维"
                )
            if len(getattr(model, 'estimators_', [])) != 4:
                raise ValueError("GPR 输出维度不是 4")
            if model_family == 'axiswise_hybrid_v1':
                if str(getattr(scaler, 'portable_kind_', '')) != (
                    'standard_scaler_numpy_v1'
                ):
                    raise ValueError('混合残差模型没有使用便携 NumPy 标准化器')
                portable_kinds = {
                    str(getattr(estimator, 'portable_kind_', ''))
                    for estimator in model.estimators_
                }
                if not portable_kinds.issubset({
                    'ridge_numpy_v1',
                    'hist_gradient_boosting_numpy_v1',
                }):
                    raise ValueError('混合残差模型包含不兼容的估计器')
                predictive_std = np.asarray(
                    getattr(model, 'predictive_std_', []), dtype=float
                )
                if (
                    predictive_std.shape != (4,)
                    or np.any(~np.isfinite(predictive_std))
                    or np.any(predictive_std <= 0.0)
                ):
                    raise ValueError(
                        '混合残差模型缺少四轴 blocked-CV 标准差'
                    )
            zero_command_taper_mm = float(bundle.get(
                'zero_command_taper_mm',
                getattr(model, 'zero_command_taper_mm_', 0.0),
            ))
            if not np.isfinite(zero_command_taper_mm) or zero_command_taper_mm < 0.0:
                raise ValueError('残差模型零命令渐消阈值无效')

            measurement_policy = str(bundle.get('measurement_policy','legacy_mixed_v0'))
            if measurement_policy not in ('raw_single_v1','legacy_mixed_v0'):
                raise ValueError('Unsupported model measurement policy')
            std_scale = np.asarray(bundle.get('std_calibration_scale', np.ones(4)), dtype=float)
            if (std_scale.shape != (4,) or np.any(~np.isfinite(std_scale))
                    or np.any(std_scale <= 0)):
                raise ValueError('GPR 工件中的不确定性校准尺度无效')
            axis_strength = validate_axis_component_strength_bundle(bundle)
            memory = PhysicalEventMemory(radii.tolist())
            candidate = dict(
                gpr_model_file=candidate_path, gpr_model=model, gpr_scaler=scaler,
                gpr_model_format_version=model_format_version,
                gpr_sample_feature_version=model_format_version, gpr_model_family=model_family,
                gpr_model_measurement_policy=measurement_policy,
                gpr_zero_command_taper_mm=zero_command_taper_mm,
                gpr_reversal_sample_counts=reversal_counts.copy(),
                gpr_training_source_files=list(bundle.get('training_files', [])),
                gpr_training_session_ids=list(bundle.get('source_sessions', [])),
                gpr_training_condition_signature=list(condition_signature),
                gpr_training_calibration_version=calibration_version,
                gpr_training_tool_calibration_version=tool_version,
                gpr_std_calibration_scale=np.maximum(std_scale, 1.0),
                gpr_axis_component_strength=axis_strength['config'],
                gpr_axis_strength_requires_calibration=axis_strength['requires_calibration'],
                p2_play_radii_mm=radii.tolist(), p2_relaxation_s=relaxation,
                p2_ablation=ablation if model_format_version==10 else 'none',
                p2_memory=memory, p2_pending_motion=None, p2_query_monotonic=None,
                p2_memory_reset_reason='loaded_model', is_gpr_trained=True,
                gpr_model_fit_wall_seconds=bundle.get('training_environment',{}).get('fit_wall_seconds'),
                _loaded_model_path=os.path.realpath(candidate_path),
                _loaded_model_sha256=source_digest,
                gpr_model_signature_cache=source_digest[:16],
                gpr_model_signature_cache_key=None,
            )
        except Exception as exc:
            print(f"加载模型失败: {exc}")
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(f"候选模型未采用，原运行模型保留: {exc}")
            return False
        # No validation, deserialization or file operation remains after this commit.
        self.__dict__.update(candidate)
        if hasattr(self, '_sync_axis_component_strength_controls'):
            try:
                self._sync_axis_component_strength_controls()
            except Exception as exc:
                logging.warning('模型已加载，但轴别强度控件刷新失败：%s', exc)
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                f"已加载命令事件残差模型：v{model_format_version}, family={model_family}, "
                f"id={source_digest[:16]}。")
        return True

    def onSendVectorsButton(self):
        """Send one uncompensated inverse-kinematic target."""
        self._dispatch_open_loop_target(use_gpr_compensation=False)

    def onSendVectorsGprButton(self):
        """Send one target with command-event GPR feedforward."""
        self._dispatch_open_loop_target(use_gpr_compensation=True)

    def _clear_pending_open_loop(self, clear_event_history=False):
        """Clear an uncommitted open-loop move and optionally its event history."""
        self.waiting_for_open_loop_done = False
        self.pending_open_loop_state = None
        self.pending_open_loop_q_m = None
        self.pending_open_loop_command = None
        self.pending_open_loop_uses_gpr = False
        self.open_loop_command_send_monotonic = np.nan
        if clear_event_history:
            self._reset_physical_memory('cleared_event_history')
            self.gpr_prev_q_m = None
            self.gpr_prev_prev_q_m = None
            self.prev_delta_q_cmd = np.zeros(4)
            self.prev_prev_delta_q_cmd = np.zeros(4)

    def _require_gpr_compensation_model(self,action_name):
        self._read_measurement_policy()
        try:
            validate_reference_model(self)
            return True
        except (ValueError,OSError,TypeError) as exc:
            slicer.util.warningDisplay(str(action_name)+'：'+str(exc))
            return False

    def _current_axis_measurement_for_open_loop_gpr(self):
        if not self.tracker or not self.base_to_tip_is_calibrated:
            raise ValueError("GPR 开环补偿需要 NDI 和 Base-to-Tip 标定")
        if not self._latest_ndi_frame_is_fresh():
            raise ValueError("当前没有可用的新鲜 NDI 帧")
        world_to_tip = self.calculate_latest_raw_world_to_tip_transform()
        if world_to_tip is None:
            raise ValueError("无法组合当前原始 NDI 位姿")
        state = self._axis_state_from_world_to_tip(world_to_tip)
        had_pending = getattr(self, 'p2_pending_motion', None) is not None
        accepted = self._accept_physical_memory_boundary(True)
        if had_pending and not accepted:
            raise ValueError('当前帧尚未形成DONE后合格边界')
        return state

    def _dispatch_open_loop_target(self, use_gpr_compensation=False):
        continuing = bool(getattr(self,"_paper_open_loop_continuing",False))
        if not continuing and not self._guard_runtime_mutation('发送开环目标'):
            return
        if not continuing:
            try:
                self._paper_preflight_guidance("open_loop_gpr" if use_gpr_compensation else "open_loop")
                self._paper_initialize_runtime_memory()
            except (ValueError,OSError) as error:
                slicer.util.warningDisplay("实验协议未满足："+str(error)); return
        self._read_measurement_policy()
        if (
            self.control_active
            or getattr(self, 'sweep_active', False)
            or getattr(self, 'is_motor_moving', False)
            or getattr(self, 'waiting_for_open_loop_done', False)
            or self._sequence_busy()
        ):
            slicer.util.warningDisplay("当前仍有运动或控制任务，不能发送开环目标。")
            return
        if not hasattr(self.ui, 'vector1Edit') or not hasattr(self.ui, 'vector2Edit'):
            return
        if not self.is_calibrated or self.world_to_base_matrix is None:
            slicer.util.warningDisplay("请先完成 Base Frame 校准。")
            return
        if not self.serial_controller or not self.serial_controller.connected:
            slicer.util.warningDisplay("串口未连接。")
            return
        if use_gpr_compensation and not self._require_gpr_compensation_model(
            "Send Vectors + GPR"
        ):
            return

        world_target_pos = self.parse_vector(self.ui.vector1Edit.text.strip())
        world_target_dir = self.parse_vector(self.ui.vector2Edit.text.strip())
        if world_target_pos is None or world_target_dir is None:
            slicer.util.warningDisplay("目标点或方向格式错误。")
            return

        world_target_pos = np.asarray(world_target_pos, dtype=float).reshape(3)
        world_target_dir = np.asarray(world_target_dir, dtype=float).reshape(3)
        direction_norm = float(np.linalg.norm(world_target_dir))
        if not np.isfinite(direction_norm) or direction_norm < 1e-9:
            slicer.util.warningDisplay("目标方向向量无效。")
            return
        world_target_dir /= direction_norm
        base_target_pos, base_target_dir = self.convert_vectors_to_base_coordinates(
            world_target_pos, world_target_dir
        )
        try:
            nominal_target = IK_checked(base_target_pos, base_target_dir)
        except ValueError as exc:
            slicer.util.warningDisplay(f"逆运动学求解失败: {exc}")
            return
        if np.any(np.abs(nominal_target) > float(self.control_travel_limit_mm)):
            slicer.util.warningDisplay("目标逆解超过当前冻结的各轴行程限制。")
            return

        command_state = np.asarray(
            self.current_axis_state, dtype=float
        ).reshape(4).copy()
        nominal_target = self._paper_clip_open_loop_event(nominal_target,command_state)
        q_m_current = None
        command_increment = nominal_target - command_state
        event_info = None

        if use_gpr_compensation:
            try:
                q_m_current = self._current_axis_measurement_for_open_loop_gpr()
                q_m_previous = (
                    q_m_current
                    if self.gpr_prev_q_m is None
                    else np.asarray(self.gpr_prev_q_m, dtype=float).reshape(4)
                )
                previous_command = (
                    np.zeros(4)
                    if self.gpr_prev_q_m is None
                    else np.asarray(self.prev_delta_q_cmd, dtype=float).reshape(4)
                )
                command_increment, event_info = (
                    self._solve_open_loop_gpr_increment(
                        nominal_target,
                        q_m_current,
                        command_state,
                        q_m_previous=q_m_previous,
                        previous_command=previous_command,
                    )
                )
            except (ValueError, FloatingPointError) as exc:
                slicer.util.warningDisplay(f"GPR 开环补偿无法执行: {exc}")
                return

        state_to_send = command_state + command_increment
        if not np.all(np.isfinite(state_to_send)):
            slicer.util.warningDisplay("开环命令包含非有限值，已拒绝发送。")
            return

        self.control_mode = 'open_loop_gpr' if use_gpr_compensation else 'open_loop'
        self.target_pose_world = {
            'pos': world_target_pos.copy(),
            'dir': world_target_dir.copy(),
        }
        self.visualize_pose(
            "Target", world_target_pos, world_target_dir, [0, 1, 0]
        )

        plan = (event_info.get('command_plan') if event_info is not None
                else self._plan_goto_command(state_to_send))
        if getattr(plan,'no_motion',False):
            self._paper_finish_no_motion_target()
            return
        state_to_send = np.asarray(plan.serialized_target, dtype=float)
        command_increment = np.asarray(plan.increment, dtype=float)
        self._target_motion_dispatch_pending = True
        try:
            send_ok = bool(self.send_goto_command(plan))
        finally:
            self._target_motion_dispatch_pending = False
        if not send_ok:
            slicer.util.warningDisplay("开环命令发送失败，内部状态未提交。")
            return

        self.control_mode = (
            "open_loop_gpr" if use_gpr_compensation else "open_loop"
        )
        self.pending_open_loop_state = state_to_send.copy()
        self.pending_open_loop_q_m = (
            None if q_m_current is None else q_m_current.copy()
        )
        self.pending_open_loop_command = command_increment.copy()
        self.pending_open_loop_uses_gpr = bool(use_gpr_compensation)
        self.waiting_for_open_loop_done = True
        self.is_motor_moving = True
        self.open_loop_command_id += 1
        self.open_loop_command_send_monotonic = time.monotonic()
        command_id = int(self.open_loop_command_id)
        qt.QTimer.singleShot(
            int(float(self.open_loop_command_timeout_s) * 1000.0),
            lambda command_id=command_id: self._check_open_loop_command_timeout(
                command_id
            ),
        )
        self.control_start_time = time.time()

        if hasattr(self.ui, 'logTextEdit'):
            label = "开环控制 + GPR 补偿" if use_gpr_compensation else "开环控制"
            self.ui.logTextEdit.append(
                f"\n=== 正在执行{label}，等待电机到位... ==="
            )
            if event_info is not None:
                self.ui.logTextEdit.append(
                    "[GPR Open Loop] nominal={} command={} residual={} "
                    "std={} confidence={:.3f} iterations={} fallback={}".format(
                        np.round(nominal_target, 4),
                        np.round(state_to_send, 4),
                        np.round(event_info['residual_mean'], 4),
                        np.round(event_info['residual_std'], 4),
                        float(event_info['confidence']),
                        int(event_info['iterations']),
                        event_info['fallback'] or 'none',
                    )
                )
                if event_info.get('outside_training_step', False):
                    self.ui.logTextEdit.append(
                        "警告: 本次命令增量超过训练时的逐轴步长范围；"
                        "已采用名义指令，未采用域外学习补偿。"
                    )

    def parse_vector(self, vector_text):
        try:
            parts = [float(p) for p in vector_text.split()]
            return parts if len(parts) == 3 else None
        except:
            return None

    def convert_vectors_to_base_coordinates(self, world_point, world_vector):
        if not self.is_calibrated or self.world_to_base_matrix is None: return world_point, world_vector
        try:
            inv_matrix = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Invert(self.world_to_base_matrix, inv_matrix)
            world_point_h = np.append(world_point, 1.0)
            base_point_h = inv_matrix.MultiplyPoint(world_point_h)
            base_point = np.array(base_point_h[:3]) / base_point_h[3] if base_point_h[3] != 0 else np.array(
                base_point_h[:3])
            base_vector = np.zeros(3)
            for i in range(3):
                for j in range(3): base_vector[i] += inv_matrix.GetElement(i, j) * world_vector[j]
            return base_point, base_vector
        except:
            return world_point, world_vector

    def onCalibrateBaseToTipButton(self):
        if getattr(self, '_fixed_tool_reference', None) and not self._guard_fixed_tool_replacement('重新估计工具 X/Y'):
            return
        if self._experiment_is_busy():
            slicer.util.warningDisplay("请先等待当前运动或实验结束。")
            return
        if not self.serial_controller or not self.serial_controller.connected:
            slicer.util.warningDisplay("请先连接串口。")
            return
        if not self.home_pressed:
            slicer.util.warningDisplay("请先按 HOME（回零）按钮。")
            return
        if not self.tracker:
            slicer.util.warningDisplay("请先连接 NDI 跟踪设备。")
            return
        if not self._latest_ndi_frame_is_fresh():
            slicer.util.warningDisplay("当前没有新鲜 NDI 帧，不能标定 Base-to-Tip。")
            return

        self.calibration_in_progress = True
        self.calibration_points = []
        self._skipped_calibration_poses = 0
        self.current_calibration_step = 0
        if hasattr(self.ui, 'calibrateBaseToTipButton'):
            self.ui.calibrateBaseToTipButton.enabled = False
            self.ui.calibrateBaseToTipButton.text = "正在标定……"
        self.start_calibration_process()

    def start_calibration_process(self):
        if not getattr(self, 'calibration_in_progress', False):
            return
        if self.current_calibration_step >= len(self.calibration_sample_points):
            self.calculate_base_to_tip_matrix()
            return
        x1, y1 = self.calibration_sample_points[self.current_calibration_step]
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(f"Pt {self.current_calibration_step + 1}: Move to {x1},{y1}")

        # 记录指令状态 (用于联合标定)
        plan = self._plan_goto_command([x1, y1, 0., 0.])
        if plan.no_motion:
            token = self.run_lifecycle.token
            qt.QTimer.singleShot(2000, lambda: self.collect_calibration_data()
                if self.calibration_in_progress and self.run_lifecycle.token == token else None)
            return
        if not self.send_goto_command(plan):
            self.finish_calibration(success=False, reason="Serial send failed")
            return
        self.waiting_for_calibration_move = True

    def collect_calibration_data(self):
        if not self.calibration_in_progress: return
        state = np.asarray(self.current_axis_state,float).copy()
        def finished(matrix):
            if not self.calibration_in_progress: return
            if matrix is None or not self._accept_calibration_pose_boundary(matrix):
                self.calibration_points.append({'valid':False})
                token=getattr(self,'_settling_transaction',None)
                self._settling_transaction=None
                if token is not None:
                    _epoch,_identifier,_cancel=token
                    try:
                        if self.serial_controller is not None:
                            self.serial_controller.accept_boundary(_identifier)
                    except Exception:
                        pass
                self._skipped_calibration_poses = int(getattr(self,'_skipped_calibration_poses',0)) + 1
                if hasattr(self.ui,'logTextEdit'):
                    self.ui.logTextEdit.append(
                        f"Pt {self.current_calibration_step+1} skipped: no qualified full-pose boundary; continuing")
                plan=self._plan_goto_command(np.zeros(4))
                if plan.no_motion:
                    self.after_return_home(); return
                if not self.send_goto_command(plan):
                    self.finish_calibration(False,'Return to nominal zero rejected'); return
                self.waiting_for_calibration_return_home=True
                return
            self.calibration_points.append({'A_matrix':matrix_array(matrix),'B_matrix':platform_pose(state,geometry_config),
                                            'valid':True,'state_cmd':state.copy()})
            plan=self._plan_goto_command(np.zeros(4))
            if plan.no_motion:
                self.after_return_home(); return
            if not self.send_goto_command(plan):
                self.finish_calibration(False,'Return to nominal zero rejected'); return
            self.waiting_for_calibration_return_home=True
        self._collect_pose_async(finished)

    def after_return_home(self):
        self.current_calibration_step += 1
        self.start_calibration_process()

    def calculate_base_to_tip_matrix(self):
        if getattr(self, '_fixed_tool_reference', None):
            self.finish_calibration(False, '用户已固定工具 X，取消 X/Y 重估。')
            return
        try:
            skipped = int(getattr(self, '_skipped_calibration_poses', 0))
            if skipped and hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(f'Calibration pose boundary skips: {skipped}')
            # A skipped acquisition cannot change the identity of held-out
            # configurations. E1 uses all nine prescribed poses, reserving 0/5.
            fitting,heldout,hold_indices = calibration_partition(self.calibration_points)
            valid_points = list(self.calibration_points)
            result = solve_calibration([p['A_matrix'] for p in fitting], [p['B_matrix'] for p in fitting],
                [p['A_matrix'] for p in heldout] if heldout else None,
                [p['B_matrix'] for p in heldout] if heldout else None)
            metadata = {'method': result['method'], 'diagnostics': result['diagnostics'],
                'validation_status': result['validation_status'],
                'residuals': {'training': result['training'], 'heldout': result['heldout']},
                'sample_source': [{'index': i, 'role': 'heldout' if i in hold_indices else 'fit',
                    'state_cmd': np.asarray(p.get('state_cmd', []), float).tolist(),
                    'A': matrix_array(p['A_matrix']).tolist(), 'B': matrix_array(p['B_matrix']).tolist()}
                    for i, p in enumerate(valid_points)],
                'acceptance': 'numerical_rigidity_and_rank_only; physical_thresholds_pending'}
            # Preserve the trusted runtime values if persistence rejects a candidate.
            previous = (matrix_array(self.base_to_tip_calibration),
                None if self.world_to_base_matrix is None else matrix_array(self.world_to_base_matrix),
                self.calibration_metadata, self.calibration_validation_status)
            self.world_to_base_matrix = self._numpy_to_vtk_matrix(result['Y'])
            self.base_to_tip_calibration.DeepCopy(self._numpy_to_vtk_matrix(result['X']))
            self.calibration_metadata = metadata
            self.calibration_validation_status = result['validation_status']
            if not self.save_base_to_tip_matrix(self.base_to_tip_calibration):
                self.base_to_tip_calibration.DeepCopy(self._numpy_to_vtk_matrix(previous[0]))
                self.world_to_base_matrix = None if previous[1] is None else self._numpy_to_vtk_matrix(previous[1])
                self.calibration_metadata, self.calibration_validation_status = previous[2:]
                raise ValueError('calibration solved but atomic persistence failed')
            self.base_to_tip_actual.DeepCopy(self.base_to_tip_calibration)
            self.calibration_solution = result
            self.is_calibrated = True
            self.base_to_tip_is_calibrated = True
            self._calibration_geometry_changed()
            if hasattr(self.ui, 'logTextEdit'):
                for label, metrics in [('fit', result['training']), ('heldout', result['heldout'])]:
                    if metrics:
                        self.ui.logTextEdit.append(f"{label}: translation RMSE={metrics['translation_rmse_mm']:.6f} mm; "
                            f"rotation RMSE={metrics['rotation_rmse_deg']:.6f} deg; N={metrics['count']}")
                self.ui.logTextEdit.append('代数标定已完成；真实仿体阈值与台架精度仍须独立验收。')
            self.finish_calibration(success=True)

        except Exception as e:
            self.finish_calibration(success=False, reason=str(e))

    def minimize_reprojection_error(self, R_A_list, t_A_list, R_B_list, t_B_list, R_X_init, t_X_init, R_Y_init,
                                    t_Y_init):
        """
        基于重投影误差最小化的手眼标定优化 (Robot-World Hand-Eye)
        求解等式: X * A = B * Y
        X = World_to_Base (cam2base)
        Y = Base_to_Tip (gripper2target)
        """
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation as R
        import numpy as np

        # 1. 将初始矩阵转换为 12 维参数向量 (旋转向量 3 + 平移 3) * 2
        r_X_init = R.from_matrix(R_X_init).as_rotvec()
        r_Y_init = R.from_matrix(R_Y_init).as_rotvec()

        # 初始状态向量: [r_X, t_X, r_Y, t_Y]
        initial_params = np.concatenate([r_X_init, t_X_init.flatten(), r_Y_init, t_Y_init.flatten()])

        # 2. 定义残差函数 (Reprojection Error)
        def cost_function(params):
            r_X, t_X = params[0:3], params[3:6]
            r_Y, t_Y = params[6:9], params[9:12]

            R_X = R.from_rotvec(r_X).as_matrix()
            R_Y = R.from_rotvec(r_Y).as_matrix()

            residuals = []
            for R_A, t_A, R_B, t_B in zip(R_A_list, t_A_list, R_B_list, t_B_list):
                t_A = t_A.flatten()
                t_B = t_B.flatten()

                # --- 平移残差 ---
                # 理论上 R_X * t_A + t_X = R_B * t_Y + t_B
                trans_err = (R_X @ t_A + t_X) - (R_B @ t_Y + t_B)

                # --- 旋转残差 ---
                # 理论上 R_X * R_A = R_B * R_Y => (R_B * R_Y)^T * (R_X * R_A) = I
                R_diff = (R_B @ R_Y).T @ (R_X @ R_A)
                # 使用旋转向量的模长作为角度误差
                rot_err = R.from_matrix(R_diff).as_rotvec()

                # 权重调整：在非线性优化中，适当放大旋转误差的权重 (例如乘上一个特征长度)
                # 这里假设空间尺度大约在 100mm 级别，以平衡平移(mm)和旋转(rad)的数量级差异
                weight_rot = 100.0

                residuals.extend(trans_err)
                residuals.extend(rot_err * weight_rot)

            return np.array(residuals)

        # 3. 使用 Levenberg-Marquardt 算法进行非线性最小二乘优化
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append("  [标定优化] 正在执行全局重投影误差最小化...")

        res = least_squares(cost_function, initial_params, method='lm', max_nfev=5000, ftol=1e-8, xtol=1e-8)

        # 4. 还原优化后的矩阵
        r_X_opt, t_X_opt = res.x[0:3], res.x[3:6]
        r_Y_opt, t_Y_opt = res.x[6:9], res.x[9:12]

        R_X_final = R.from_rotvec(r_X_opt).as_matrix()
        R_Y_final = R.from_rotvec(r_Y_opt).as_matrix()

        if hasattr(self.ui, 'logTextEdit'):
            rmse = np.sqrt(np.mean(res.fun ** 2))
            self.ui.logTextEdit.append(f"  [标定优化] 优化完成！最终残差 RMSE: {rmse:.4f}")

        return R_X_final, t_X_opt.reshape(3, 1), R_Y_final, t_Y_opt.reshape(3, 1)

    # def calculate_base_to_tip_matrix(self):
    #     if not self.CV2_AVAILABLE:
    #         slicer.util.errorDisplay("OpenCV not installed.");
    #         self.finish_calibration(success=False);
    #         return
    #
    #     try:
    #         valid_points = [p for p in self.calibration_points if p['valid']]
    #         if len(valid_points) < 5: raise ValueError(f"Need 5+ points, got {len(valid_points)}")
    #
    #         R_gripper2base_list = [];
    #         t_gripper2base_list = []
    #         R_target2cam_list = [];
    #         t_target2cam_list = []
    #
    #         for p in valid_points:
    #             B_i = p['B_matrix'];
    #             A_i = p['A_matrix']
    #             R_gripper2base_list.append(B_i[:3, :3]);
    #             t_gripper2base_list.append(B_i[:3, 3].reshape(3, 1))
    #             R_target2cam_list.append(A_i[:3, :3]);
    #             t_target2cam_list.append(A_i[:3, 3].reshape(3, 1))
    #
    #         # 执行手眼标定
    #         R_cam2base, t_cam2base, R_gripper2target, t_gripper2target = \
    #             cv2.calibrateRobotWorldHandEye(R_target2cam_list, t_target2cam_list, R_gripper2base_list,
    #                                            t_gripper2base_list, method=cv2.CALIB_HAND_EYE_TSAI)
    #
    #         # 1. 更新 World-to-Base
    #         if self.world_to_base_matrix is None: self.world_to_base_matrix = vtk.vtkMatrix4x4()
    #         self.world_to_base_matrix.Identity()
    #         for r in range(3):
    #             for c in range(3): self.world_to_base_matrix.SetElement(r, c, R_gripper2target[r, c])
    #             self.world_to_base_matrix.SetElement(r, 3, t_gripper2target[r, 0])
    #
    #         # 2. 计算原始 Base-to-Tip (Calculated Matrix)
    #         calculated_matrix = vtk.vtkMatrix4x4()
    #         calculated_matrix.Identity()
    #         t_platform_to_tip = [t_cam2base[r, 0] for r in range(3)]
    #
    #         for r in range(3):
    #             for c in range(3): calculated_matrix.SetElement(r, c, R_cam2base[r, c])
    #             calculated_matrix.SetElement(r, 3, t_platform_to_tip[r])
    #
    #         # --- [核心修改] 强制翻转 180 度 (绕 Z 轴) ---
    #         # 解决导向管显示在反光球一侧(反向)的问题
    #         flip_matrix = vtk.vtkMatrix4x4()
    #         flip_matrix.Identity()
    #         flip_matrix.SetElement(0, 0, -1)  # Flip X
    #         flip_matrix.SetElement(1, 1, -1)  # Flip Y
    #         # Z 保持 1 (不变)
    #
    #         # Final = Flip * Calculated
    #         # 这相当于将位置和方向在 Base 坐标系下进行了 180 度旋转
    #         self.base_to_tip_calibration.Identity()
    #         vtk.vtkMatrix4x4.Multiply4x4(flip_matrix, calculated_matrix, self.base_to_tip_calibration)
    #         # ---------------------------------------------
    #
    #         # 保存并完成
    #         self.base_to_tip_actual.DeepCopy(self.base_to_tip_calibration)
    #         self.save_base_to_tip_matrix(self.base_to_tip_calibration)
    #
    #         # 打印结果供检查
    #         if hasattr(self.ui, 'logTextEdit'):
    #             self.ui.logTextEdit.append("\n标定完成 (已应用180度修正):")
    #             pos = [self.base_to_tip_calibration.GetElement(i, 3) for i in range(3)]
    #             self.ui.logTextEdit.append(f"  Pos (Base->Tip): {np.round(pos, 2)}")
    #
    #         self.finish_calibration(success=True)
    #
    #     except Exception as e:
    #         self.finish_calibration(success=False, reason=str(e))

    def finish_calibration(self, success, reason=""):
        self.calibration_in_progress = False
        self.waiting_for_dz_move = False
        if success:
            self.base_to_tip_is_calibrated = True
        if hasattr(self.ui, 'calibrateBaseToTipButton'):
            self.ui.calibrateBaseToTipButton.enabled = not bool(getattr(self, '_fixed_tool_reference', None))
            self.ui.calibrateBaseToTipButton.text = "全位姿 X / Y 标定"
        if hasattr(self.ui, 'baseToTipCalibrationStatusLabel'):
            if success:
                skipped = int(getattr(self, '_skipped_calibration_poses', 0))
                suffix = f"（跳过 {skipped} 点）" if skipped else ""
                self.ui.baseToTipCalibrationStatusLabel.text = "Base-to-Tip：已标定" + suffix
                self.ui.baseToTipCalibrationStatusLabel.styleSheet = "color: green; font-weight: bold;"
                self.base_to_tip_is_calibrated = True
            else:
                self.ui.baseToTipCalibrationStatusLabel.text = f"标定失败（{reason}）"
                self.ui.baseToTipCalibrationStatusLabel.styleSheet = "color: red;"
        if hasattr(self.ui, 'logTextEdit'): self.ui.logTextEdit.append(f"Calib Finished: {success} {reason}")
        self.waiting_for_calibration_move = False
        self.waiting_for_calibration_return_home = False
        if getattr(self, '_audit_attempt_kind', '') == 'calibration':
            self._end_control_attempt('complete' if success else 'aborted', reason)
        if getattr(self, '_fixed_tool_reference', None):
            self._refresh_fixed_tool_ui()


    #point_to_point
    # def onCalculateAccuracyButton(self):
    #     """
    #     计算并显示完整的位姿精度 (位置 + 姿态矩阵)
    #     [已更新] 使用 forward_kinematics_matrix 和 calculate_pose_error
    #     """
    #     try:
    #         if not self.is_calibrated or not self.base_to_tip_is_calibrated:
    #             slicer.util.warningDisplay("请先完成所有校准")
    #             return
    #
    #         # 1. 获取实际矩阵 (NDI)
    #         world_to_tip_vtk = self.get_averaged_world_to_tip_transform(samples=100, delay_ms=20)
    #         if world_to_tip_vtk is None:
    #             slicer.util.warningDisplay("无法获取 NDI 数据")
    #             return
    #         T_Actual = self.vtk_to_numpy(world_to_tip_vtk)
    #
    #         # 2. 获取理论矩阵 (FK)
    #         # 使用界面输入的向量进行 IK -> FK 验证
    #         world_target_pos = self.parse_vector(self.ui.vector1Edit.text.strip())
    #         world_target_dir = self.parse_vector(self.ui.vector2Edit.text.strip())
    #
    #         if world_target_pos and world_target_dir:
    #             base_target_pos, base_target_dir = self.convert_vectors_to_base_coordinates(world_target_pos,
    #                                                                                         world_target_dir)
    #             x1, y1, x2, y2 = IK(base_target_pos, base_target_dir)
    #             target_state = np.array([x1, y1, x2, y2])
    #
    #             # [关键更新] 调用返回矩阵的 FK 函数
    #             T_Theoretical = self.forward_kinematics_matrix(target_state)
    #
    #             # 用于可视化的辅助点 (仅位置)
    #             expected_pos_world = T_Theoretical[:3, 3]
    #             expected_dir_world = T_Theoretical[:3, 2]
    #         else:
    #             # 如果没有输入，则对比当前指令状态
    #             T_Theoretical = self.forward_kinematics_matrix(self.current_axis_state)
    #             expected_pos_world = T_Theoretical[:3, 3]
    #             expected_dir_world = T_Theoretical[:3, 2]
    #
    #         # 3. 计算误差 (包含 Roll 角的完整姿态误差)
    #         pos_err, rot_err = self.calculate_pose_error(T_Actual, T_Theoretical)
    #
    #         # 实际位置方向用于下方可视化
    #         actual_pos_world = T_Actual[:3, 3]
    #         actual_dir_world = T_Actual[:3, 2]
    #
    #         # 4. 打印详细日志
    #         if hasattr(self.ui, 'logTextEdit'):
    #             self.ui.logTextEdit.append("\n=== 完整位姿精度分析 ===")
    #             self.ui.logTextEdit.append(f"位置误差 (Euclidean): {pos_err:.4f} mm")
    #             self.ui.logTextEdit.append(f"姿态误差 (Geodesic):  {rot_err:.4f} deg")
    #
    #             self.ui.logTextEdit.append("\n[理论矩阵 FK]:")
    #             self.print_matrix_to_log("", T_Theoretical)  # 复用现有的打印函数需要适配，这里直接简单打印
    #             for i in range(4): self.ui.logTextEdit.append(f"  {T_Theoretical[i]}")
    #
    #             self.ui.logTextEdit.append("\n[实际矩阵 NDI]:")
    #             for i in range(4): self.ui.logTextEdit.append(f"  {T_Actual[i]}")
    #             self.ui.logTextEdit.append("==========================")
    #
    #         # 5. 可视化 (保留旧的可视化逻辑，仅用于显示位置和Z轴方向)
    #         self.display_accuracy_results(actual_pos_world, actual_dir_world, expected_pos_world, expected_dir_world,
    #                                       pos_err, rot_err)
    #
    #     except Exception as e:
    #         import traceback
    #         traceback.print_exc()
    #         slicer.util.errorDisplay(f"计算出错: {e}")


    #line_to_line
    # def onCalculateAccuracyButton(self):
    #     try:
    #         if not self.is_calibrated or not self.base_to_tip_is_calibrated: slicer.util.warningDisplay(
    #             "请先校准"); return
    #         world_to_tip_matrix = self.get_averaged_world_to_tip_transform(samples=100, delay_ms=20)
    #         if not world_to_tip_matrix: return
    #
    #         actual_pos_world = np.array([world_to_tip_matrix.GetElement(i, 3) for i in range(3)])
    #         actual_dir_world = np.array([world_to_tip_matrix.GetElement(i, 2) for i in range(3)])
    #         if np.linalg.norm(actual_dir_world) > 1e-6: actual_dir_world /= np.linalg.norm(actual_dir_world)
    #
    #         world_target_pos = self.parse_vector(self.ui.vector1Edit.text.strip())
    #         world_target_dir = self.parse_vector(self.ui.vector2Edit.text.strip())
    #         if not world_target_pos or not world_target_dir: return
    #         world_target_dir = np.array(world_target_dir) / np.linalg.norm(world_target_dir)
    #
    #         base_target_pos, base_target_dir = self.convert_vectors_to_base_coordinates(world_target_pos,
    #                                                                                     world_target_dir)
    #         x1, y1, x2, y2 = IK(base_target_pos, base_target_dir)
    #
    #         expected_pose_world = self.forward_kinematics(np.array([x1, y1, x2, y2]))
    #         expected_pos_world = expected_pose_world[:3]
    #         expected_dir_world = expected_pose_world[3:]
    #
    #         pos_diff = np.linalg.norm(actual_pos_world - expected_pos_world)
    #         angle_diff = self.calculate_angle_between_vectors(actual_dir_world, expected_dir_world)
    #
    #         if hasattr(self.ui, 'logTextEdit'):
    #             self.ui.logTextEdit.append(f"\nPos Err: {pos_diff:.3f} mm, Ang Err: {angle_diff:.3f} deg")
    #
    #         self.display_accuracy_results(actual_pos_world, actual_dir_world, expected_pos_world, expected_dir_world,
    #                                       pos_diff, angle_diff)
    #
    #     except Exception as e:
    #         print(f"Accuracy Error: {e}")

    def onCalculateAccuracyButton(self):
        """精度测量 & 自动记录 (包含记录控制来源的 Mode)"""
        if not getattr(self, '_automatic_accuracy', False) and not self._guard_runtime_mutation('静态精度测量'):
            return
        if not hasattr(self.ui, 'logTextEdit'): return
        if not self._latest_ndi_frame_is_fresh():
            slicer.util.warningDisplay('当前没有控制侧可用的新鲜 NDI 帧。')
            return
        if not self.is_calibrated or not self.base_to_tip_is_calibrated:
            slicer.util.warningDisplay("请先完成所有标定 (Base Frame & Base-to-Tip)")
            return
        head = slicer.mrmlScene.GetFirstNodeByName('Head')
        if head is None or head.GetPolyData() is None:
            slicer.util.warningDisplay("请先加载名称为 Head 的刚性头模。")
            return

        p_vec = self.parse_vector(self.ui.vector1Edit.text.strip())
        d_vec = self.parse_vector(self.ui.vector2Edit.text.strip())
        target_pose = self._normalize_target_pose(p_vec, d_vec)
        if target_pose is None:
            slicer.util.warningDisplay(
                "目标点和方向必须各含 3 个有限数，且方向不能为零向量。"
            )
            return
        target_pos, target_dir = target_pose
        self.target_pose_world = {
            'pos': target_pos.copy(), 'dir': target_dir.copy()
        }

        run_token = self.run_lifecycle.token
        self.ui.logTextEdit.append("\n=== 开始精度测量 (采样中...) ===")
        slicer.app.processEvents()
        if run_token != self.run_lifecycle.token:
            return

        world_to_tip_vtk = self.calculate_world_to_tip_transform()
        if not world_to_tip_vtk:
            self.ui.logTextEdit.append("错误: 无法获取稳定的 NDI 数据")
            return

        try:
            T_World_to_Tip = self.vtk_to_numpy(world_to_tip_vtk)
            T_Platform_to_Tip = self.vtk_to_numpy(self.base_to_tip_calibration)
            T_Tip_to_Platform = np.linalg.inv(T_Platform_to_Tip)
            T_World_to_Platform = T_World_to_Tip @ T_Tip_to_Platform

            line_start_world = T_World_to_Platform[:3, 3]
            line_direction_world = -1.0 * T_World_to_Platform[:3, 2]
            if np.linalg.norm(line_direction_world) > 1e-6:
                line_direction_world /= np.linalg.norm(line_direction_world)

            mat_raw_to_ras = vtk.vtkMatrix4x4()
            ref_node = slicer.util.getNode('ReferenceToRas')
            if ref_node:
                ref_node.GetMatrixTransformToParent(mat_raw_to_ras)
            else:
                mat_raw_to_ras.Identity()

            mat_raw_to_world = self.T_Ref_to_W
            mat_world_to_raw = vtk.vtkMatrix4x4()
            mat_world_to_raw.DeepCopy(mat_raw_to_world)
            mat_world_to_raw.Invert()
            mat_world_to_ras = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Multiply4x4(mat_raw_to_ras, mat_world_to_raw, mat_world_to_ras)

            ray_length = 500.0
            line_end_world = line_start_world + (line_direction_world * ray_length)
            start_ras_h = mat_world_to_ras.MultiplyPoint([*line_start_world, 1.0])
            end_ras_h = mat_world_to_ras.MultiplyPoint([*line_end_world, 1.0])
            start_ras = np.array(start_ras_h[:3])
            end_ras = np.array(end_ras_h[:3])

            hit_pos_ras, _ = self._intersect_skull(line_start_world, line_direction_world)

            dot_product = np.clip(np.dot(line_direction_world, target_dir), -1.0, 1.0)
            ang_error = np.degrees(np.arccos(dot_product))
            if ang_error > 90.0: ang_error = 180.0 - ang_error

            dist_val = -1.0
            dist_error_str = "N/A (无交点)"
            tgt_ras = np.zeros(3)

            if hit_pos_ras is not None:
                tgt_ras_h = mat_world_to_ras.MultiplyPoint([*target_pos, 1.0])
                tgt_ras = np.array(tgt_ras_h[:3])
                dist_val = np.linalg.norm(hit_pos_ras - tgt_ras)
                self._last_accuracy_measurement = {
                    'FinalMeasurementValid': True, 'ValidFinalSamples': 1,
                    'MeasuredFinalError': float(dist_val), 'MeasuredFinalAngle': float(ang_error),
                    'FrameIds': [int(self.latest_ndi_frame_id)],
                    'ReferenceSource': 'NDI_surface_intersection_filtered_static',
                }
                dist_error_str = f"{dist_val:.4f} mm"
                self.visualize_point("Accuracy_Hit_Point", hit_pos_ras, [0, 1, 0])
            else:
                self.visualize_point("Accuracy_Hit_Point", [0, 0, 0], [0, 0, 0], visible=False)

            self.ui.logTextEdit.append(f"角度误差: {ang_error:.4f} deg")
            self.ui.logTextEdit.append(f"落点误差: {dist_error_str}")
            if hit_pos_ras is not None:
                self.ui.logTextEdit.append(f"  Tgt(RAS): {np.round(tgt_ras, 2)}")
                self.ui.logTextEdit.append(f"  Hit(RAS): {np.round(hit_pos_ras, 2)}")

            # --- CSV 文件保存 ---
            self._ensure_experiment_data_dirs()
            save_file = os.path.join(
                self.experiment_data_dir, 'accuracy_history.csv'
            )
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            context = self._experiment_context()
            context['run_id'] = (
                f"{context['experiment_session']}_"
                f"T{int(context['trial_index']):04d}_static_"
                f"{int(time.time() * 1000)}"
            )

            tgt_ras_str = [f"{v:.4f}" for v in tgt_ras] if hit_pos_ras is not None else ["NaN", "NaN", "NaN"]
            hit_ras_str = [f"{v:.4f}" for v in hit_pos_ras] if hit_pos_ras is not None else ["NaN", "NaN", "NaN"]
            dist_val_str = f"{dist_val:.4f}" if hit_pos_ras is not None else "NaN"

            # [新增] 提取当前的模式(OPEN_LOOP, DLS, UKF, LQR)
            mode_str = getattr(self, 'control_mode', 'UNKNOWN').upper()

            data_row = [
                timestamp,
                context['experiment_session'], str(context['trial_index']),
                context['run_id'],
                context['head_model'], context['calibration_version'],
                context['gpr_model_version'],
                tgt_ras_str[0], tgt_ras_str[1], tgt_ras_str[2],
                hit_ras_str[0], hit_ras_str[1], hit_ras_str[2],
                f"{target_dir[0]:.4f}", f"{target_dir[1]:.4f}", f"{target_dir[2]:.4f}",
                f"{line_direction_world[0]:.4f}", f"{line_direction_world[1]:.4f}", f"{line_direction_world[2]:.4f}",
                dist_val_str,
                f"{ang_error:.4f}",
                mode_str  # 新增 Mode 列
            ]

            try:
                file_exists = os.path.exists(save_file)
                header = (
                    "Time,ExperimentSession,TrialIndex,RunId,HeadModel,CalibrationVersion,"
                    "GprModelVersion,Tgt_RAS_X,Tgt_RAS_Y,Tgt_RAS_Z,"
                    "Hit_RAS_X,Hit_RAS_Y,Hit_RAS_Z,"
                    "Tgt_Dir_WX,Tgt_Dir_WY,Tgt_Dir_WZ,"
                    "Act_Dir_WX,Act_Dir_WY,Act_Dir_WZ,"
                    "Err_Pos_mm,Err_Ang_deg,Mode"
                )
                if file_exists:
                    with open(save_file, 'r', encoding='utf-8') as old_stream:
                        old_header = old_stream.readline().strip()
                    if old_header and old_header != header:
                        backup = os.path.join(
                            self.experiment_data_dir,
                            f"accuracy_history_legacy_{time.strftime('%Y%m%d_%H%M%S')}.csv",
                        )
                        os.replace(save_file, backup)
                        file_exists = False
                with open(save_file, 'a', encoding='utf-8', newline='') as f:
                    if not file_exists:
                        f.write(header + '\n')
                    f.write(",".join(data_row) + "\n")

                msg = f"记录已保存至:\n{save_file}"
                self.ui.logTextEdit.append(msg)

            except Exception as e:
                self.ui.logTextEdit.append(f"保存CSV失败: {e}")

        except Exception as e:
            self.ui.logTextEdit.append(f"计算出错: {e}")

    def display_accuracy_results(self, actual_pos, actual_dir, expected_pos, expected_dir, pos_diff, angle_diff):
        try:
            actual_node = slicer.mrmlScene.GetFirstNodeByName("ActualPoint")
            if not actual_node:
                actual_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "ActualPoint")
                actual_node.CreateDefaultDisplayNodes();
                actual_node.GetDisplayNode().SetSelectedColor(1, 0, 0)
            actual_node.RemoveAllControlPoints();
            actual_node.AddControlPoint(actual_pos, "Actual")

            expected_node = slicer.mrmlScene.GetFirstNodeByName("ExpectedPoint")
            if not expected_node:
                expected_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "ExpectedPoint")
                expected_node.CreateDefaultDisplayNodes();
                expected_node.GetDisplayNode().SetSelectedColor(0, 1, 0)
            expected_node.RemoveAllControlPoints();
            expected_node.AddControlPoint(expected_pos, "Expected")
        except:
            pass

    def print_matrix_to_log(self, name, matrix):
        if not hasattr(self.ui, 'logTextEdit'): return
        log_text = f"{name}:\n"
        for i in range(4):
            row = [f"{matrix.GetElement(i, j):.4f}" for j in range(4)]
            log_text += f"  [{', '.join(row)}]\n"
        self.ui.logTextEdit.append(log_text)

    def onOpenRegistrationDialog(self):
        """打开配准对话框"""
        if self.registrationDialog:
            self.update_ui_labels()  # 打开时刷新标签
            self.registrationDialog.show()
        else:
            slicer.util.errorDisplay("配准对话框未成功加载。")

    def get_markups_node(self):
        """获取或创建 Markups 节点，并确保 Observer 存在"""
        # 1. 检查对象有效性
        if self.markups_node is not None:
            try:
                self.markups_node.GetID()
                if not slicer.mrmlScene.GetNodeByID(self.markups_node.GetID()):
                    self.markups_node = None
            except:
                self.markups_node = None

        # 2. 如果不存在，创建新节点
        if not self.markups_node:
            self.markups_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode",
                                                                   "RegistrationModelPoints")
            self.markups_node.GetDisplayNode().SetGlyphScale(1.0)
            self.markups_node.GetDisplayNode().SetTextScale(0)
            self.markups_node.GetDisplayNode().SetSelectedColor(0, 0, 1)  # 蓝色
            self.markups_observer = None  # 新节点肯定没有旧观察者

        # 3. [关键修复] 使用 ID 管理观察者，不再使用 HasObserver(callback)
        if self.markups_observer is not None:
            self.markups_node.RemoveObserver(self.markups_observer)

        self.markups_observer = self.markups_node.AddObserver(
            slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent,
            self.onModelPointAdded
        )

        return self.markups_node

    def update_ui_labels(self):
        """更新配准对话框中的所有坐标标签 (模型点 + 探针点)"""
        # 1. 检查对话框是否有效
        if not self.registrationDialog or not hasattr(self, 'ui_reg'):
            return
        if hasattr(self.ui_reg, 'registrationPointCountLabel'):
            self.ui_reg.registrationPointCountLabel.text = (
                f"拟合点 {len(self.registration_model_points)} / {len(self.registration_target_points)}；"
                f"独立检查点 {len(self.registration_check_model_points)} / {len(self.registration_check_target_points)}")

        # --- 更新模型点 (Model Points) ---
        if hasattr(self.ui_reg, 'Pick_ModelPoint1_label'):
            # 获取当前已选取的模型点数量
            n_model = self.markups_node.GetNumberOfControlPoints() if self.markups_node else 0

            # 定义标签列表
            model_labels = [
                self.ui_reg.Pick_ModelPoint1_label,
                self.ui_reg.Pick_ModelPoint2_label,
                self.ui_reg.Pick_ModelPoint3_label
            ]

            # 循环更新3个标签
            for i in range(3):
                if i < n_model:
                    # 如果该点存在，显示坐标
                    pos = [0.0, 0.0, 0.0]
                    self.markups_node.GetNthControlPointPosition(i, pos)
                    model_labels[i].text = f"点{i + 1}: {pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}"
                    model_labels[i].styleSheet = "color: green; font-weight: bold;"
                else:
                    # 如果该点不存在，显示未选取
                    model_labels[i].text = f"点{i + 1}: 未选取"
                    model_labels[i].styleSheet = "color: black;"

        # --- 更新探针点 (Target/Probe Points) ---
        if hasattr(self.ui_reg, 'Pick_TargetPoint1_label'):
            # 获取当前已采集的探针点数量
            n_target = len(self.registration_target_points)

            # 定义标签列表
            target_labels = [
                self.ui_reg.Pick_TargetPoint1_label,
                self.ui_reg.Pick_TargetPoint2_label,
                self.ui_reg.Pick_TargetPoint3_label
            ]

            # 循环更新3个标签
            for i in range(3):
                if i < n_target:
                    # 如果该点已采集，显示坐标
                    pos = self.registration_target_points[i]
                    target_labels[i].text = f"点{i + 1}: {pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}"
                    target_labels[i].styleSheet = "color: blue; font-weight: bold;"
                else:
                    # 如果该点未采集
                    target_labels[i].text = f"点{i + 1}: 未采集"
                    target_labels[i].styleSheet = "color: black;"

    def onPickModelPointButton(self):
        """开始顺序选取模型点"""
        if not self._guard_runtime_mutation('模型配准点选取'):
            return
        # 获取配准专用节点
        node = self.get_markups_node()
        n = node.GetNumberOfControlPoints()

        self.repick_index = None  # 标记为普通模式

        # [修改] 将节点传给通用函数
        self.start_place_mode(node)

    def repick_specific_point(self, index):
        """单独重选第 index 个点"""
        if not self._guard_runtime_mutation('模型配准点重选'):
            return
        node = self.get_markups_node()

        if index >= node.GetNumberOfControlPoints():
            slicer.util.warningDisplay(f"点 {index + 1} 尚未选取，请先按顺序选取。")
            return

        self.repick_index = index

        # [修改] 将节点传给通用函数
        self.start_place_mode(node)

        slicer.util.showStatusMessage(f"请点击 3D 窗口以更新点 {index + 1} 的位置...", 3000)

    def start_place_mode(self, node):
        """
        启动交互放置模式 (通用版)
        :param node: 要进行放置操作的 Markups 节点对象
        """
        if not node:
            return

        # 获取 Slicer 的交互和选择节点
        interaction_node = slicer.app.applicationLogic().GetInteractionNode()
        selection_node = slicer.app.applicationLogic().GetSelectionNode()

        # 1. 设置要放置的节点类型
        selection_node.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsFiducialNode")

        # 2. [关键] 设置当前活动的节点 ID (告诉 Slicer 点要加到哪个节点里)
        selection_node.SetActivePlaceNodeID(node.GetID())

        # 3. 切换到放置模式
        interaction_node.SetCurrentInteractionMode(slicer.vtkMRMLInteractionNode.Place)

    def onModelPointAdded(self, caller, event):
        """当用户在3D视图点击后触发"""
        node = caller
        total_points = node.GetNumberOfControlPoints()

        # 获取刚刚添加的点的索引（通常是最后一个）
        new_point_index = total_points - 1
        pos = [0.0, 0.0, 0.0]
        node.GetNthControlPointPosition(new_point_index, pos)

        try:
            if self.repick_index is not None:
                # === [重选模式] ===
                print(f"执行重选逻辑：将点 {new_point_index} 移至 {self.repick_index}")

                # 1. 更新目标点的坐标
                node.SetNthControlPointPosition(self.repick_index, pos)
                node.SetNthControlPointLabel(self.repick_index, f"P{self.repick_index + 1}")

                # 2. 删除刚刚点击产生的那个多余点
                node.RemoveNthControlPoint(new_point_index)

                # 3. 停止放置模式 (重选是一次性操作)
                # 使用 QTimer 确保在事件处理完成后再切换模式，避免 Slicer 崩溃
                qt.QTimer.singleShot(0, self.stop_place_mode)

            else:
                # === [普通顺序添加模式] ===
                node.SetNthControlPointLabel(new_point_index, f"P{new_point_index + 1}")
                if total_points >= 3:
                    # 如果选够了3个点，停止放置
                    qt.QTimer.singleShot(0, self.stop_place_mode)

                # Additional landmarks are accepted when pick mode is entered again.

        except Exception as e:
            print(f"Error in onModelPointAdded: {e}")
            import traceback
            traceback.print_exc()

        finally:
            # 无论如何，如果是重选模式，操作结束后必须退出重选状态
            if self.repick_index is not None:
                self.repick_index = None

            # 同步数据和UI
            self.update_model_data_list()
            self.update_ui_labels()

    def stop_place_mode(self):
        interaction_node = slicer.app.applicationLogic().GetInteractionNode()
        interaction_node.SetCurrentInteractionMode(slicer.vtkMRMLInteractionNode.ViewTransform)

    def update_model_data_list(self):
        """更新内存中的点列表供计算使用"""
        if not self.markups_node: return
        self.registration_model_points = []
        n = self.markups_node.GetNumberOfControlPoints()
        for i in range(n):
            pos = [0.0, 0.0, 0.0]
            self.markups_node.GetNthControlPointPosition(i, pos)
            self.registration_model_points.append(pos)


    def onResetRegistrationButton(self):
        """重置所有配准数据"""
        self.registration_model_points = []
        self.registration_target_points = []
        self.model_point_count = 0
        self.target_point_count = 0

        if self.markups_node: self.markups_node.RemoveAllControlPoints()

        target_fid = slicer.mrmlScene.GetFirstNodeByName("RegistrationTargetPoints")
        if target_fid: target_fid.RemoveAllControlPoints()

        # [修正] 使用正确的函数名 update_ui_labels
        self.update_ui_labels()


    def onPickTargetPointButton(self):
        """顺序记录当前探针位置"""
        if not self._guard_runtime_mutation('实测配准点采集'):
            return
        if len(self.registration_target_points) >= max(3, len(self.registration_model_points)):
            slicer.util.warningDisplay("实测点已与模型点数量一致；如需增加，请先增加模型点。")
            return

        # 顺序追加模式
        self._capture_target_point(append=True)

    def repick_specific_target_point(self, index):
        """重选指定索引的探针点"""
        if not self._guard_runtime_mutation('实测配准点重选'):
            return
        # 只能重选已经存在的点
        if index >= len(self.registration_target_points):
            slicer.util.warningDisplay(f"点 {index + 1} 尚未采集，请先按顺序采集。")
            return

        # 覆盖模式
        self._capture_target_point(append=False, index=index)

    def _capture_target_point(self,append=True,index=-1):
        self.calibration_in_progress=True
        def finished(matrix):
            self.calibration_in_progress=False
            if matrix is None:slicer.util.warningDisplay('没有足够的新鲜探针帧。');return
            pos=matrix_array(matrix)[:3,3].tolist()
            if append:self.registration_target_points.append(pos)
            elif 0<=index<len(self.registration_target_points):self.registration_target_points[index]=pos
            fid=slicer.mrmlScene.GetFirstNodeByName('RegistrationTargetPoints')
            if fid is None:
                fid=slicer.mrmlScene.AddNewNodeByClass('vtkMRMLMarkupsFiducialNode','RegistrationTargetPoints')
                fid.CreateDefaultDisplayNodes();fid.GetDisplayNode().SetSelectedColor(1,0,0)
            if append:fid.AddControlPoint(pos)
            elif index<fid.GetNumberOfControlPoints():fid.SetNthControlPointPosition(index,pos)
            self.update_ui_labels()
        self._collect_pose_async(finished,samples=20,interval_ms=10)

    def onPickCheckModelPointButton(self):
        if not self._guard_runtime_mutation('独立模型检查点选取'):
            return
        if self.registration_check_node is None:
            self.registration_check_node = slicer.mrmlScene.AddNewNodeByClass(
                'vtkMRMLMarkupsFiducialNode', 'RegistrationIndependentCheckModelPoints')
            self.registration_check_node.CreateDefaultDisplayNodes()
            self.registration_check_node.GetDisplayNode().SetSelectedColor(1., .7, 0.)
            self.addObserver(self.registration_check_node,
                slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent, self._on_check_model_point_defined)
        self.start_place_mode(self.registration_check_node)

    def _on_check_model_point_defined(self, caller, event):
        self.registration_check_model_points = []
        for i in range(caller.GetNumberOfControlPoints()):
            point = [0., 0., 0.]
            caller.GetNthControlPointPosition(i, point)
            self.registration_check_model_points.append(point)
            caller.SetNthControlPointLabel(i, f'Check{i+1}')
        qt.QTimer.singleShot(0, self.stop_place_mode)
        self.update_ui_labels()

    def onCaptureCheckProbePointButton(self):
        if not self._guard_runtime_mutation('独立检查点采集'):return
        if len(self.registration_check_target_points)>=len(self.registration_check_model_points):
            slicer.util.warningDisplay('请先选取新的独立模型检查点。');return
        self.calibration_in_progress=True
        def finished(matrix):
            self.calibration_in_progress=False
            if matrix is None:slicer.util.warningDisplay('独立检查点没有足够的新鲜帧。');return
            self.registration_check_target_points.append(validate_rigid(matrix_array(matrix))[:3,3].tolist())
            self.update_ui_labels()
        self._collect_pose_async(finished,samples=20,interval_ms=10)

    def onResetCheckPointsButton(self):
        if not self._guard_runtime_mutation('独立检查点重置'):
            return
        self.registration_check_model_points = []
        self.registration_check_target_points = []
        if self.registration_check_node is not None:
            self.registration_check_node.RemoveAllControlPoints()
        self.update_ui_labels()

    def onCalculateRegistrationButton(self):
        if not self._guard_runtime_mutation('刚性配准'): return
        candidate_node=None
        try:
            cm=getattr(self,'registration_check_model_points',[]);ct=getattr(self,'registration_check_target_points',[])
            result=register_points(self.registration_model_points,self.registration_target_points,
                                   cm if cm or ct else None,ct if cm or ct else None)
            raw_to_world=validate_rigid(matrix_array(self.T_Ref_to_W),'Raw_to_World')
            final=np.linalg.inv(result['matrix'])@raw_to_world
            candidate_node=slicer.mrmlScene.AddNewNodeByClass('vtkMRMLLinearTransformNode','RegistrationCandidate')
            candidate_node.SetMatrixTransformToParent(self._numpy_to_vtk_matrix(final))
            self._persist_registration_candidate(candidate_node,result)
            ref_node=slicer.mrmlScene.GetFirstNodeByName('ReferenceToRas')
            if ref_node is None: ref_node=slicer.mrmlScene.AddNewNodeByClass('vtkMRMLLinearTransformNode','ReferenceToRas')
            ref_node.SetMatrixTransformToParent(self._numpy_to_vtk_matrix(final))
            if self.transform_node: self.transform_node.SetAndObserveTransformNodeID(ref_node.GetID())
            self.registration_result=result
            self._ensure_head_tracking_nodes();self._invalidate_head_binding(reset_motion=True)
            text=f"配准已保存并应用。FRE={result['FRE_mm']:.3f} mm。"
            if result['independent_check'] is not None:
                text+=f"独立检查点 RMSE={result['independent_check']['check_point_rmse_mm']:.3f} mm。"
            else: text+='未提供独立检查点；FRE 不能替代定位误差或深部 TRE。'
            slicer.util.infoDisplay(text+'请在头模静止时单独绑定反光球组。')
        except Exception as exc:slicer.util.errorDisplay('配准未应用：'+str(exc))
        finally:
            if candidate_node is not None:slicer.mrmlScene.RemoveNode(candidate_node)

    def onResetRegistrationButton(self):
        """重置所有配准数据"""
        if not self._guard_runtime_mutation('配准重置'):
            return
        self._invalidate_head_binding(reset_motion=True)
        self.registration_model_points = []
        self.registration_target_points = []
        self.registration_check_model_points = []
        self.registration_check_target_points = []
        self.registration_result = None
        if self.registration_check_node is not None:
            self.registration_check_node.RemoveAllControlPoints()
        self.model_point_count = 0
        self.target_point_count = 0

        if self.markups_node: self.markups_node.RemoveAllControlPoints()

        target_fid = slicer.mrmlScene.GetFirstNodeByName("RegistrationTargetPoints")
        if target_fid: target_fid.RemoveAllControlPoints()

        self.update_ui_labels()

    def get_vector_line_node(self):
        """获取或创建用于向量拾取的 Line Node"""
        # 1. 检查节点有效性
        if self.vector_line_node is not None:
            try:
                if not slicer.mrmlScene.GetNodeByID(self.vector_line_node.GetID()):
                    self.vector_line_node = None
            except:
                self.vector_line_node = None

        # 2. 创建或获取节点
        if self.vector_line_node is None:
            # 使用 LineNode (直线) 而不是 FiducialNode (点)
            self.vector_line_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", "TargetVectorLine")
            self.vector_line_node.GetDisplayNode().SetSelectedColor(1, 0.8, 0)  # 设置为橙黄色
            self.vector_line_node.GetDisplayNode().SetPropertiesLabelVisibility(False) # 隐藏距离标签


            self.addObserver(self.vector_line_node, slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent, self.onVectorPointAdded)
            # 监听点的移动 (用于拖动点时实时更新数值)
            self.addObserver(self.vector_line_node, slicer.vtkMRMLMarkupsNode.PointModifiedEvent, self.onVectorPointModified)

        self._bind_markup_node_to_head_motion(self.vector_line_node)
        return self.vector_line_node

    def onVectorPointModified(self, caller, event):
        if self.head_bound_target_refresh_active:
            return
        self.update_vector_inputs()

    def update_vector_inputs(self):
        """
        [3D -> UI] 当用户拖动3D直线时，更新UI数值并实时更新目标位姿
        """
        if self._experiment_is_busy(): return
        if not self.vector_line_node: return
        if self.updating_node: return

        self.updating_ui = True  # [上锁]

        try:
            n = self.vector_line_node.GetNumberOfControlPoints()
            if n < 2: return

            # 1. 获取 RAS 坐标
            p1_ras = self._get_markup_point_world(self.vector_line_node, 0)
            p2_ras = self._get_markup_point_world(self.vector_line_node, 1)

            # --- 2. 构建逆变换矩阵 (RAS -> World) ---
            # 公式: T_RAS_to_World = T_Raw_to_World * inv(T_Raw_to_RAS)
            mat_raw_to_world = self.T_Ref_to_W

            mat_raw_to_ras = vtk.vtkMatrix4x4()
            ref_node = slicer.util.getNode('ReferenceToRas')
            if ref_node:
                ref_node.GetMatrixTransformToParent(mat_raw_to_ras)
            else:
                mat_raw_to_ras.Identity()

            mat_ras_to_raw = vtk.vtkMatrix4x4()
            mat_ras_to_raw.DeepCopy(mat_raw_to_ras)
            mat_ras_to_raw.Invert()

            mat_ras_to_world = vtk.vtkMatrix4x4()
            vtk.vtkMatrix4x4.Multiply4x4(mat_raw_to_world, mat_ras_to_raw, mat_ras_to_world)

            # --- 3. 变换坐标 ---
            p1_world_h = mat_ras_to_world.MultiplyPoint([*p1_ras, 1.0])
            p2_world_h = mat_ras_to_world.MultiplyPoint([*p2_ras, 1.0])

            p1_world = np.array(p1_world_h[:3])
            p2_world = np.array(p2_world_h[:3])

            # 计算方向向量
            vec_world = p2_world - p1_world

            # --- [关键新增] 实时更新目标位姿 (用于实时误差计算) ---
            norm = np.linalg.norm(vec_world)
            if norm > 1e-6:
                self.target_pose_world = {
                    'pos': p1_world,
                    'dir': vec_world / norm
                }
            # --------------------------------------------------

            # --- 4. 填入 UI ---
            if hasattr(self.ui, 'vector1Edit'):
                self.ui.vector1Edit.setText(f"{p1_world[0]:.2f} {p1_world[1]:.2f} {p1_world[2]:.2f}")

            if hasattr(self.ui, 'vector2Edit'):
                self.ui.vector2Edit.setText(f"{vec_world[0]:.2f} {vec_world[1]:.2f} {vec_world[2]:.2f}")

        finally:
            self.updating_ui = False  # [解锁]

    def onVectorInputChanged(self, text=None):
        """
        [UI -> 3D] 当UI输入框变化时，更新3D直线并实时更新目标位姿
        """
        if self._experiment_is_busy(): return
        if self.updating_ui: return
        self.updating_node = True  # [上锁]

        try:
            p_text = self.ui.vector1Edit.text
            v_text = self.ui.vector2Edit.text

            p_vec = self.parse_vector(p_text)
            d_vec = self.parse_vector(v_text)

            if p_vec is not None and d_vec is not None:
                start_world = np.array(p_vec)
                vec_world = np.array(d_vec)
                end_world = start_world + vec_world

                # --- [关键新增] 实时更新目标位姿 (用于实时误差计算) ---
                norm = np.linalg.norm(vec_world)
                if norm > 1e-6:
                    self.target_pose_world = {
                        'pos': start_world,
                        'dir': vec_world / norm
                    }
                # --------------------------------------------------

                # --- 转换并更新 3D 可视化 (World -> RAS) ---
                mat_raw_to_ras = vtk.vtkMatrix4x4()
                ref_node = slicer.util.getNode('ReferenceToRas')
                if ref_node:
                    ref_node.GetMatrixTransformToParent(mat_raw_to_ras)
                else:
                    mat_raw_to_ras.Identity()

                mat_raw_to_world = self.T_Ref_to_W

                mat_world_to_raw = vtk.vtkMatrix4x4()
                mat_world_to_raw.DeepCopy(mat_raw_to_world)
                mat_world_to_raw.Invert()

                mat_world_to_ras = vtk.vtkMatrix4x4()
                vtk.vtkMatrix4x4.Multiply4x4(mat_raw_to_ras, mat_world_to_raw, mat_world_to_ras)

                start_ras_h = mat_world_to_ras.MultiplyPoint([*start_world, 1.0])
                end_ras_h = mat_world_to_ras.MultiplyPoint([*end_world, 1.0])

                start_ras = np.array(start_ras_h[:3])
                end_ras = np.array(end_ras_h[:3])

                line_node = self.get_vector_line_node()
                while line_node.GetNumberOfControlPoints() < 2:
                    line_node.AddControlPoint([0, 0, 0])

                self._set_markup_point_world(line_node, 0, start_ras)
                line_node.SetNthControlPointLabel(0, "Start")
                self._set_markup_point_world(line_node, 1, end_ras)
                line_node.SetNthControlPointLabel(1, "End")
                line_node.GetDisplayNode().SetSelectedColor(0, 1, 1)

        except Exception as e:
            pass
        finally:
            self.updating_node = False  # [解锁]

    def onVectorPointAdded(self, caller, event):
        """当用户在视图中点击添加点时触发"""
        node = caller
        n = node.GetNumberOfControlPoints()

        # 每次加点都更新一下 UI
        self.update_vector_inputs()

        # 直线只需要两个点。如果已经有了2个点，强制结束放置模式。
        if n >= 2:
            interactionNode = slicer.app.applicationLogic().GetInteractionNode()
            interactionNode.SetCurrentInteractionMode(slicer.vtkMRMLInteractionNode.ViewTransform)
            slicer.util.showStatusMessage("直线绘制完成", 2000)

    def get_target_pos_node(self):
        """获取或创建用于单点拾取的 Fiducial Node"""
        if self.target_pos_node is None:
            # 使用 FiducialNode (点) 而不是 LineNode
            self.target_pos_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "TargetPosPoint")
            self.target_pos_node.GetDisplayNode().SetSelectedColor(1, 0, 0)  # 红色
            self.target_pos_node.GetDisplayNode().SetGlyphScale(2.0)  # 设置点的大小
            self.target_pos_node.GetDisplayNode().SetTextScale(0)  # 隐藏标签文字

            # 添加监听器：监听点的添加 (用于处理放置逻辑)
            self.target_pos_observer_added = self.target_pos_node.AddObserver(
                slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent,
                self.onTargetPosAdded
            )
            # 添加监听器：监听点的移动 (用于实时拖拽更新)
            self.target_pos_observer_modified = self.target_pos_node.AddObserver(
                slicer.vtkMRMLMarkupsNode.PointModifiedEvent,
                self.onTargetPosModified
            )
        self._bind_markup_node_to_head_motion(self.target_pos_node)
        return self.target_pos_node

    def onPickTargetPosButton(self):
        if not self._guard_runtime_mutation('编辑目标'):
            return
        """点击按钮：开始绘制直线"""
        node = self.get_vector_line_node()

        # 1. 清空旧线，准备画新线
        node.RemoveAllControlPoints()

        slicer.util.showStatusMessage("请在 3D 视图中点击两次：[起点] -> [终点]", 3000)

        # 2. 启动放置模式
        selectionNode = slicer.app.applicationLogic().GetSelectionNode()
        # 设置为 LineNode，这样 Slicer 会自动处理“两点成线”的交互
        selectionNode.SetReferenceActivePlaceNodeClassName("vtkMRMLMarkupsLineNode")
        selectionNode.SetActivePlaceNodeID(node.GetID())

        interactionNode = slicer.app.applicationLogic().GetInteractionNode()
        interactionNode.SetCurrentInteractionMode(slicer.vtkMRMLInteractionNode.Place)

    def onTargetPosAdded(self, caller, event):
        """当用户在视图中点击添加点时触发"""
        node = caller

        # 更新 UI
        self.update_ui_from_point()

        # 添加完一个点后，立即退出放置模式，防止用户连续点多个点
        qt.QTimer.singleShot(0, lambda: slicer.app.applicationLogic().GetInteractionNode().SetCurrentInteractionMode(
            slicer.vtkMRMLInteractionNode.ViewTransform))

    def onTargetPosModified(self, caller, event):
        """当用户拖动点时触发（实时更新）。"""
        if self.head_bound_target_refresh_active:
            return
        self.update_ui_from_point()

    def update_ui_from_point(self):
        """将点的坐标填入 Vector1 输入框"""
        if self._experiment_is_busy(): return
        if not self.target_pos_node: return

        n = self.target_pos_node.GetNumberOfControlPoints()
        if n > 0:
            pos_ras = self._get_markup_point_world(self.target_pos_node, n - 1)
            pos = self.convert_point_ras_to_world(pos_ras)

            # 填入 Vector1 (Point) 输入框
            if hasattr(self.ui, 'vector1Edit'):
                self.ui.vector1Edit.setText(f"{pos[0]:.2f} {pos[1]:.2f} {pos[2]:.2f}")

    def convert_point_ras_to_world(self, ras_point):
        """Convert one Slicer RAS point to the calibrated NDI world frame."""
        mat_world_to_ras = self.get_world_to_ras_matrix()
        mat_ras_to_world = vtk.vtkMatrix4x4()
        vtk.vtkMatrix4x4.Invert(mat_world_to_ras, mat_ras_to_world)
        point_h = mat_ras_to_world.MultiplyPoint([
            float(ras_point[0]),
            float(ras_point[1]),
            float(ras_point[2]),
            1.0,
        ])
        point = np.asarray(point_h[:3], dtype=float)
        if abs(float(point_h[3])) > 1e-8:
            point /= float(point_h[3])
        return point

    def convert_point_world_to_ras(self, world_point):
        """Convert one calibrated NDI world point to Slicer RAS."""
        point_h = self.get_world_to_ras_matrix().MultiplyPoint([
            float(world_point[0]),
            float(world_point[1]),
            float(world_point[2]),
            1.0,
        ])
        point = np.asarray(point_h[:3], dtype=float)
        if abs(float(point_h[3])) > 1e-8:
            point /= float(point_h[3])
        return point

    def _sequence_busy(self):
        return bool(
            getattr(self, 'sequence_motion_active', False)
            or getattr(self, 'waiting_for_sequence_move', False)
        )

    def get_target_sequence_node(self):
        """Return the persistent fiducial list used for ordered targets."""
        if self.target_sequence_node is not None:
            try:
                if not slicer.mrmlScene.GetNodeByID(
                    self.target_sequence_node.GetID()
                ):
                    self.target_sequence_node = None
            except Exception:
                self.target_sequence_node = None

        if self.target_sequence_node is None:
            self.target_sequence_node = slicer.mrmlScene.GetFirstNodeByName(
                "TargetSequencePoints"
            )
            if self.target_sequence_node is None:
                self.target_sequence_node = slicer.mrmlScene.AddNewNodeByClass(
                    "vtkMRMLMarkupsFiducialNode", "TargetSequencePoints"
                )
            self.target_sequence_node.CreateDefaultDisplayNodes()
            display = self.target_sequence_node.GetDisplayNode()
            if display:
                display.SetSelectedColor(1.0, 0.75, 0.1)
                display.SetGlyphScale(1.4)
                display.SetTextScale(0.55)
            self.addObserver(
                self.target_sequence_node,
                slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent,
                self.onTargetSequencePointChanged,
            )
            self.addObserver(
                self.target_sequence_node,
                slicer.vtkMRMLMarkupsNode.PointModifiedEvent,
                self.onTargetSequencePointChanged,
            )
        self._bind_markup_node_to_head_motion(self.target_sequence_node)
        return self.target_sequence_node

    def onPickTargetSequenceButton(self):
        if not self._guard_runtime_mutation('编辑路径'):
            return
        """Pick the ordered endpoints of one or more straight segments."""
        if self._sequence_busy():
            slicer.util.warningDisplay("路径实验运行中，不能修改目标点。")
            return
        node = self.get_target_sequence_node()
        self._refresh_target_sequence_cache()
        selection = slicer.app.applicationLogic().GetSelectionNode()
        selection.SetReferenceActivePlaceNodeClassName(
            "vtkMRMLMarkupsFiducialNode"
        )
        selection.SetActivePlaceNodeID(node.GetID())
        interaction = slicer.app.applicationLogic().GetInteractionNode()
        interaction.SetPlaceModePersistence(1)
        interaction.SetCurrentInteractionMode(
            slicer.vtkMRMLInteractionNode.Place
        )
        self.update_target_sequence_status("请依次选择路径点，按 Esc 结束")

    def onTargetSequencePointChanged(self, caller, event):
        if self.head_bound_target_refresh_active:
            return
        if not self.sequence_updating_points and not self._sequence_busy():
            self._invalidate_sequence_measurements()
        self._refresh_target_sequence_cache()

    def _invalidate_sequence_measurements(self):
        """Discard old comparisons after the selected targets are edited."""
        self.sequence_measured_paths = {'open_loop': [], 'gpr': []}
        self.sequence_endpoint_errors = {'open_loop': [], 'gpr': []}
        self.sequence_path_records = {'open_loop': [], 'gpr': []}
        self.sequence_endpoint_records = {'open_loop': [], 'gpr': []}
        self.sequence_pass_context = {'open_loop': None, 'gpr': None}
        self.sequence_exported_files = {'open_loop': None, 'gpr': None}
        self.sequence_comparison_exported_path = None
        self.sequence_pass_complete = {'open_loop': False, 'gpr': False}
        self.sequence_comparison_results = None
        for node in self.sequence_path_nodes.values():
            if node is not None:
                node.RemoveAllControlPoints()

    def _refresh_target_sequence_cache(self):
        if self.sequence_updating_points:
            return
        node = self.target_sequence_node
        if node is None:
            self.target_sequence_points_ras = []
            self.target_sequence_points_world = []
            self.update_target_sequence_status()
            return

        self.sequence_updating_points = True
        try:
            points_ras = []
            points_world = []
            for index in range(node.GetNumberOfControlPoints()):
                point_ras = self._get_markup_point_world(node, index)
                if not np.all(np.isfinite(point_ras)):
                    continue
                points_ras.append(point_ras)
                points_world.append(self.convert_point_ras_to_world(point_ras))
                node.SetNthControlPointLabel(index, f"S{index + 1}")
            self.target_sequence_points_ras = points_ras
            self.target_sequence_points_world = points_world

            if points_world and hasattr(self.ui, 'vector1Edit'):
                last_point = points_world[-1]
                self.updating_ui = True
                try:
                    self.ui.vector1Edit.setText(
                        f"{last_point[0]:.2f} {last_point[1]:.2f} "
                        f"{last_point[2]:.2f}"
                    )
                finally:
                    self.updating_ui = False
        finally:
            self.sequence_updating_points = False
        self.update_target_sequence_status()

    def update_target_sequence_status(self, suffix=""):
        point_count = len(getattr(self, 'target_sequence_points_world', []))
        waypoint_count = len(getattr(self, 'sequence_target_states', []))
        text = f"Sequence: {point_count} picked points"
        if waypoint_count:
            text += f" / {waypoint_count} direct targets"
        if self._sequence_busy():
            index = min(self.sequence_motion_index, waypoint_count)
            phase_names = {
                'open_loop': 'open loop',
                'gpr': 'GPR',
            }
            phase = phase_names.get(self.sequence_compare_phase, 'moving')
            text += f" | {phase} {index}/{waypoint_count}"
        if suffix:
            text += f" | {suffix}"
        if hasattr(self.ui, 'targetSequenceStatusLabel'):
            self.ui.targetSequenceStatusLabel.text = text

    def _direct_sequence_world_points(self):
        """Return only user-picked endpoints; never create interpolation points."""
        picked = [
            np.asarray(point, dtype=float).reshape(3)
            for point in self.target_sequence_points_world
        ]
        if len(picked) < 2:
            raise ValueError("路径实验至少需要选择两个路径点")
        for index, (start, end) in enumerate(zip(picked[:-1], picked[1:])):
            if float(np.linalg.norm(end - start)) < 1e-6:
                raise ValueError(
                    f"相邻路径点 S{index + 1} 和 S{index + 2} 不能重合"
                )
        return [point.copy() for point in picked]

    def _build_sequence_targets(self):
        """Build picked endpoints shared by both comparison passes."""
        target_states = []
        target_world_points = []
        target_world_dirs = []
        target_points_ras = []
        direct_points = self._direct_sequence_world_points()
        for index, world_point in enumerate(direct_points):
            base_point, _ = self.convert_vectors_to_base_coordinates(
                world_point, np.array([0.0, 0.0, 1.0])
            )
            base_point = np.asarray(base_point, dtype=float).reshape(3)
            base_dir = -base_point
            norm = float(np.linalg.norm(base_dir))
            if norm < 1e-8:
                base_dir = np.array([0.0, 0.0, -1.0])
            else:
                base_dir /= norm
            state = np.asarray(
                IK_checked(base_point, base_dir), dtype=float
            ).reshape(4)
            if not np.all(np.isfinite(state)):
                raise ValueError(f"路径点 {index + 1} 的 IK 包含非有限值")
            if np.any(np.abs(state) > 20.0):
                raise ValueError(f"路径点 {index + 1} 超过轴限位 +/-20 mm")

            world_dir = np.asarray(
                self.convert_vector_base_to_world(base_dir), dtype=float
            ).reshape(3)
            world_dir_norm = float(np.linalg.norm(world_dir))
            if world_dir_norm < 1e-8:
                raise ValueError(f"路径点 {index + 1} 的方向无效")
            world_dir /= world_dir_norm

            planned_ras = None
            try:
                ray_start, ray_dir = self._get_theoretical_ray(state)
                planned_ras, _ = self._intersect_skull(ray_start, ray_dir)
            except Exception:
                planned_ras = None
            if planned_ras is None:
                planned_ras = self.convert_point_world_to_ras(world_point)

            target_states.append(state)
            target_world_points.append(world_point.copy())
            target_world_dirs.append(world_dir)
            target_points_ras.append(
                np.asarray(planned_ras, dtype=float).reshape(3)
            )

        if len(target_states) < 2:
            raise ValueError("请至少选择两个不同的头模目标点")
        if len(target_states) != len(self.target_sequence_points_world):
            raise RuntimeError(
                "直达路径约束失败：IK 目标数与用户选点数不一致"
            )
        self.sequence_target_states = target_states
        self.sequence_target_world_points = target_world_points
        self.sequence_target_world_dirs = target_world_dirs
        self.sequence_target_points_ras = target_points_ras
        self._prepare_sequence_target_curve()

    def _prepare_sequence_target_curve(self):
        name = "SequencePath_Target"
        node = slicer.mrmlScene.GetFirstNodeByName(name)
        if node is None:
            node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLMarkupsCurveNode", name
            )
            node.CreateDefaultDisplayNodes()
        self._bind_markup_node_to_head_motion(node)
        node.RemoveAllControlPoints()
        for point in self.sequence_target_points_ras:
            point_index = node.AddControlPoint(vtk.vtkVector3d(*map(float, point)))
            self._set_markup_point_world(node, point_index, point)
        display = node.GetDisplayNode()
        try:
            node.SetCurveTypeToLinear()
        except Exception:
            pass
        if display:
            display.SetSelectedColor(1.0, 0.75, 0.1)
            display.SetPropertiesLabelVisibility(False)
            display.SetGlyphScale(0.35)
            display.SetLineThickness(1.5)

    def _prepare_sequence_path_curve(self, path_key):
        names = {
            'open_loop': "SequencePath_OpenLoop",
            'gpr': "SequencePath_GPR",
        }
        colors = {
            'open_loop': (1.0, 0.15, 0.10),
            'gpr': (0.0, 0.80, 1.0),
        }
        node = slicer.mrmlScene.GetFirstNodeByName(names[path_key])
        if node is None:
            node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLMarkupsCurveNode", names[path_key]
            )
            node.CreateDefaultDisplayNodes()
        node.RemoveAllControlPoints()
        display = node.GetDisplayNode()
        if display:
            display.SetSelectedColor(*colors[path_key])
            display.SetPropertiesLabelVisibility(False)
            display.SetGlyphScale(0.40)
            display.SetLineThickness(2.5)
        try:
            # The measured samples must also be connected linearly.  Slicer's
            # default spline can visually add bends/overshoot that were never
            # present in the recorded NDI samples.
            node.SetCurveTypeToLinear()
        except Exception:
            pass
        self.sequence_path_nodes[path_key] = node
        self.sequence_path_node = node

    def _prepare_sequence_experiment(self, require_gpr):
        if self.control_active or getattr(self, 'sweep_active', False):
            slicer.util.warningDisplay("请先停止反馈控制或扫频采集。")
            return False
        if (
            getattr(self, 'is_motor_moving', False)
            or getattr(self, 'waiting_for_open_loop_done', False)
        ):
            slicer.util.warningDisplay("当前仍有运动命令未完成。")
            return False
        if not self.serial_controller or not self.serial_controller.connected:
            slicer.util.warningDisplay("请先连接串口。")
            return False
        if not self.tracker:
            slicer.util.warningDisplay("请先连接 NDI Tracker。")
            return False
        if not self.is_calibrated or not self.base_to_tip_is_calibrated:
            slicer.util.warningDisplay("请先完成 Base Frame 和 Base-to-Tip 标定。")
            return False
        if require_gpr and not self._require_gpr_compensation_model(
            "Open/GPR Path Comparison"
        ):
            return False
        if not self._latest_ndi_frame_is_fresh():
            slicer.util.warningDisplay("当前没有新鲜 NDI 帧，不能开始路径实验。")
            return False
        if np.any(np.abs(np.asarray(self.current_axis_state, dtype=float)) > 0.05):
            slicer.util.warningDisplay(
                "配对路径实验必须从原点开始。请先点击 ReturnZero，"
                "收到 GOTO DONE 后再启动本次路径。"
            )
            return False
        head = slicer.mrmlScene.GetFirstNodeByName("Head")
        if head is None or head.GetPolyData() is None:
            slicer.util.warningDisplay("未找到可用于求交的 Head 模型。")
            return False

        self.get_target_sequence_node()
        self._refresh_target_sequence_cache()
        try:
            self._build_sequence_targets()
        except (ValueError, FloatingPointError) as exc:
            slicer.util.errorDisplay(f"目标路径无效: {exc}")
            return False

        interaction = slicer.app.applicationLogic().GetInteractionNode()
        try:
            interaction.SetPlaceModePersistence(0)
        except Exception:
            pass
        interaction.SetCurrentInteractionMode(
            slicer.vtkMRMLInteractionNode.ViewTransform
        )
        return True

    def onMoveTargetSequenceButton(self):
        self._start_target_sequence_motion(use_gpr_compensation=False)

    def onMoveTargetSequenceGprButton(self):
        self._start_target_sequence_motion(use_gpr_compensation=True)

    def _sequence_pair_contract(self):
        points=[]
        node=self.target_sequence_node
        if node is not None:
            for index in range(node.GetNumberOfControlPoints()):
                point=[0.,0.,0.]
                node.GetNthControlPointPosition(index,point)
                points.append(np.asarray(point,float).tolist())
        return dict(
            calibration_version=self._gpr_calibration_signature(),
            condition=list(condition_key((self.gpr_speed_setting,
                self.gpr_acceleration_setting, self.gpr_load_condition))),
            measurement_policy=str(self.gpr_measurement_policy),
            axis_mask=np.asarray(self.sequence_command_axis_mask, bool).tolist(),
            sample_interval_ms=int(self.sequence_sample_interval_ms),
            endpoint_settle_ms=int(self.gpr_event_settle_ms),
            inter_waypoint_delay_ms=int(self.sequence_inter_waypoint_delay_ms),
            selected_local_points=points,
        )

    def _start_target_sequence_motion(self, use_gpr_compensation=False):
        if self._sequence_busy():self._abort_target_sequence('用户停止',send_stop=True);return
        if not self._guard_runtime_mutation('启动路径'):return
        self._read_measurement_policy()
        context=self._experiment_context()
        contract=self._sequence_pair_contract()
        context['path_pair_contract']=contract
        key='gpr' if use_gpr_compensation else 'open_loop'
        other='open_loop' if use_gpr_compensation else 'gpr'
        if self.sequence_pass_complete.get(key,False):
            slicer.util.warningDisplay('当前试次该段已经完成。请导出后进入下一试次。');return
        order_index=int(self.ui.pathOrderCombo.currentIndex) if hasattr(self.ui,'pathOrderCombo') else 0
        if order_index==0:order=('open_loop','gpr') if int(context['trial_index'])%2 else ('gpr','open_loop')
        elif order_index==1:order=('open_loop','gpr')
        elif order_index==2:order=('gpr','open_loop')
        else:order=None
        if order is not None and key==order[1] and not self.sequence_pass_complete.get(order[0],False):
            slicer.util.warningDisplay('当前试次请先运行 '+order[0]+' 段。');return
        frozen=None
        if self.sequence_pass_complete.get(other,False):
            prior=self.sequence_pass_context.get(other)
            if (not prior or prior['experiment_session']!=context['experiment_session'] or
                    int(prior['trial_index'])!=int(context['trial_index'])):
                slicer.util.warningDisplay('另一段与当前 Session / Trial 不一致。');return
            if prior.get('path_pair_contract') != contract:
                slicer.util.warningDisplay('路径配对条件已改变（标定、工况、测量或采样设置）。请进入新试次重新采集两段。');return
            if prior.get('path_order') != ('FREE' if order is None else ('AB' if order[0]=='open_loop' else 'BA')):
                slicer.util.warningDisplay('同一试次不能更改 AB / BA 顺序；请恢复原顺序或进入新试次。');return
            initial=np.asarray(getattr(self,'_sequence_pair_initial_state',self.current_axis_state),float)
            if np.max(np.abs(np.asarray(self.current_axis_state)-initial))>1e-4:
                slicer.util.warningDisplay('请先返回第一段记录的相同四轴起点后再运行第二段。');return
            # Reuse the exact nominal plan instead of rebuilding a subtly different
            # path from continuously refreshed head marker poses between passes.
            frozen=prior.get('path_pair_plan')
            if not frozen:
                slicer.util.warningDisplay('第一段缺少冻结路径，请进入新试次重新采集。');return
        if not self._prepare_sequence_experiment(use_gpr_compensation):return
        if frozen is not None:
            for name,values in frozen.items():
                setattr(self,name,[np.asarray(value,float).copy() for value in values])
            self._prepare_sequence_target_curve()
        else:self._sequence_pair_initial_state=np.asarray(self.current_axis_state,float).copy()
        context['path_pair_plan']={name:np.asarray(getattr(self,name),float).tolist() for name in
            ('sequence_target_states','sequence_target_world_points','sequence_target_world_dirs',
             'sequence_target_points_ras','target_sequence_points_ras')}
        context['path_pair_digest']=hashlib.sha256(json.dumps(
            dict(contract=contract,plan=context['path_pair_plan']),sort_keys=True).encode('utf-8')).hexdigest()
        context['path_order']='FREE' if order is None else ('AB' if order[0]=='open_loop' else 'BA')
        self.sequence_compare_phase=key
        self._start_sequence_pass(use_gpr_compensation,pass_context=context)

    def _start_sequence_pass(self, use_gpr_compensation, pass_context=None):
        path_key = 'gpr' if use_gpr_compensation else 'open_loop'
        self.sequence_compare_phase = path_key
        self.sequence_use_gpr_compensation = bool(use_gpr_compensation)
        self.sequence_motion_active = True
        self.sequence_motion_index = 0
        self.sequence_active_target_index = None
        self.waiting_for_sequence_move = False
        self.sequence_last_hit_ras = None
        self.sequence_last_sample_frame_id = -1
        self.sequence_visual_segment_samples = []
        self.sequence_measured_paths[path_key] = []
        self.sequence_endpoint_errors[path_key] = []
        self.sequence_path_records[path_key] = []
        self.sequence_endpoint_records[path_key] = []
        pass_context = (
            self._experiment_context()
            if pass_context is None else dict(pass_context)
        )
        pass_context['run_id'] = (
            f"{pass_context['experiment_session']}_"
            f"T{int(pass_context['trial_index']):04d}_{path_key}_"
            f"{int(time.time() * 1000)}"
        )
        axis_mask = np.asarray(
            self.sequence_command_axis_mask, dtype=bool
        ).reshape(4)
        self.sequence_locked_axis_state = np.asarray(
            self.current_axis_state, dtype=float
        ).reshape(4).copy()
        pass_context['moving_axes'] = ','.join(
            np.asarray(['X1', 'Y1', 'X2', 'Y2'])[axis_mask].tolist()
        )
        pass_context['locked_x2_mm'] = float(
            self.sequence_locked_axis_state[2]
        )
        pass_context['locked_y2_mm'] = float(
            self.sequence_locked_axis_state[3]
        )
        self.sequence_pass_context[path_key] = pass_context
        self.sequence_exported_files[path_key] = None
        self.sequence_pass_complete[path_key] = False
        self.sequence_pending_state = None
        self.sequence_pending_nominal_state = None
        self.sequence_pending_q_m = None
        self.sequence_pending_command = None
        self.sequence_pending_gpr_info = None
        self.sequence_waiting_for_fresh_ndi = False
        self.sequence_fresh_ndi_wait_deadline_monotonic = np.nan
        self.sequence_fresh_ndi_retry_scheduled = False
        self.sequence_comparison_results = None
        self.sequence_comparison_exported_path = None
        self.gpr_prev_q_m = None
        self.gpr_prev_prev_q_m = None
        self.prev_delta_q_cmd = np.zeros(4)
        self.prev_prev_delta_q_cmd = np.zeros(4)
        self.control_mode = (
            "sequence_gpr" if use_gpr_compensation else "sequence_open_loop"
        )
        self._prepare_sequence_path_curve(path_key)
        self._update_sequence_button_text()
        self.update_target_sequence_status()
        self._set_experiment_status(
            f"{'GPR 补偿' if use_gpr_compensation else '开环'}路径运行中："
            f"{self.sequence_pass_context[path_key]['experiment_session']} / "
            f"{self.sequence_pass_context[path_key]['trial_index']}"
        )
        if hasattr(self.ui, 'logTextEdit'):
            label = "GPR 开环" if use_gpr_compensation else "普通开环"
            point_count = len(self.sequence_target_states)
            self.ui.logTextEdit.append(
                f"=== {label}路径开始：{point_count} 个路径点，"
                f"{point_count - 1} 条选点间直线段；不生成中间路点，"
                f"总计发送 {point_count} 条 GOTO（含原点到首点）；"
                f"仅移动 X1/Y1，锁定 X2="
                f"{self.sequence_locked_axis_state[2]:.4f} mm、Y2="
                f"{self.sequence_locked_axis_state[3]:.4f} mm ==="
            )
        self.execute_next_sequence_target()

    def _retry_sequence_after_fresh_ndi_wait(self):
        """Resume a pending direct target after Qt has published another frame."""
        self.sequence_fresh_ndi_retry_scheduled = False
        if self.sequence_motion_active and not self.waiting_for_sequence_move:
            self.execute_next_sequence_target()

    def _wait_for_sequence_fresh_ndi(self):
        """Wait asynchronously for a fresh GPR boundary instead of aborting."""
        now = time.monotonic()
        if not self.sequence_waiting_for_fresh_ndi:
            self.sequence_waiting_for_fresh_ndi = True
            wait_ms = max(
                int(getattr(self, 'gpr_boundary_measurement_timeout_ms', 1000)),
                250,
            )
            self.sequence_fresh_ndi_wait_deadline_monotonic = (
                now + float(wait_ms) / 1000.0
            )
            self.update_target_sequence_status('等待新鲜 NDI 帧')
            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    '[GPR Path] 当前缓存帧已过期，等待下一帧后再求解；'
                    '尚未发送运动命令。'
                )

        deadline = float(self.sequence_fresh_ndi_wait_deadline_monotonic)
        if np.isfinite(deadline) and now >= deadline:
            self._abort_target_sequence(
                '等待新鲜 NDI 帧超时', send_stop=True
            )
            return
        if not self.sequence_fresh_ndi_retry_scheduled:
            self.sequence_fresh_ndi_retry_scheduled = True
            qt.QTimer.singleShot(20, self._retry_sequence_after_fresh_ndi_wait)

    def _prime_sequence_gpr_history(self, q_m_current):
        """Cold-start a sequence model without adding physical warm-up moves.

        Format-v9 needs two previous measurement/command boundaries.  A short
        picked path used to spend its first two GOTO commands in warm-up, so a
        two-point path could finish without one GPR prediction.  Repeating the
        current settled measurement with zero prior commands represents a
        stationary pre-history and makes the first direct GOTO model-enabled.
        """
        if int(self.gpr_model_format_version) >= 10:
            return False
        if self._event_model_history_ready():
            return False
        q_m_current = np.asarray(q_m_current, dtype=float).reshape(4)
        if not np.all(np.isfinite(q_m_current)):
            raise ValueError("GPR 冷启动量测包含非有限值")
        self.gpr_prev_q_m = q_m_current.copy()
        self.prev_delta_q_cmd = np.zeros(4)
        self.prev_prev_delta_q_cmd = np.zeros(4)
        if int(getattr(self, 'gpr_model_format_version', 8)) >= 9:
            self.gpr_prev_prev_q_m = q_m_current.copy()
        else:
            self.gpr_prev_prev_q_m = None
        return True

    def execute_next_sequence_target(self):
        if not self.sequence_motion_active or self.waiting_for_sequence_move:
            return
        if self._ndi_dropout_data_unavailable():
            self.update_target_sequence_status('NDI 丢帧：保持在当前路点')
            return
        if self.sequence_motion_index >= len(self.sequence_target_states):
            self._finish_sequence_pass("done")
            return
        if (
            self.sequence_use_gpr_compensation
            and not self._latest_ndi_frame_is_fresh()
        ):
            self._wait_for_sequence_fresh_ndi()
            return
        self.sequence_waiting_for_fresh_ndi = False
        self.sequence_fresh_ndi_wait_deadline_monotonic = np.nan

        index = int(self.sequence_motion_index)
        axis_mask = np.asarray(
            self.sequence_command_axis_mask, dtype=bool
        ).reshape(4)
        locked_state = np.asarray(
            self.sequence_locked_axis_state, dtype=float
        ).reshape(4)
        nominal_target = np.asarray(
            self.sequence_target_states[index], dtype=float
        ).reshape(4).copy()
        nominal_target[~axis_mask] = locked_state[~axis_mask]
        command_state = np.asarray(
            self.current_axis_state, dtype=float
        ).reshape(4).copy()
        command_increment = nominal_target - command_state
        q_m_current = None
        event_info = None

        if self.sequence_use_gpr_compensation:
            try:
                q_m_current = self._current_axis_measurement_for_open_loop_gpr()
                history_primed = self._prime_sequence_gpr_history(q_m_current)
                q_m_previous = np.asarray(
                    q_m_current if self.gpr_prev_q_m is None else self.gpr_prev_q_m, dtype=float
                ).reshape(4)
                previous_command = np.asarray(
                    self.prev_delta_q_cmd, dtype=float
                ).reshape(4)
                solve_started = time.perf_counter()
                command_increment, event_info = (
                    self._solve_open_loop_gpr_increment(
                        nominal_target,
                        q_m_current,
                        command_state,
                        q_m_previous=q_m_previous,
                        previous_command=previous_command,
                        command_axis_mask=axis_mask,
                    )
                )
                event_info = dict(event_info)
                event_info['solve_time_ms'] = 1000.0 * (
                    time.perf_counter() - solve_started
                )
                event_info['history_primed'] = bool(history_primed)
                event_info['model_applied'] = bool(
                    int(event_info.get('iterations', 0)) > 0
                    and event_info.get('fallback') is None
                )
                if (not event_info['model_applied']
                        and event_info.get('fallback') != 'v10_memory_warmup'
                        and not event_info.get('safe_nominal_fallback', False)):
                    fallback_detail = str(
                        event_info.get('fallback_detail', '')
                    ).strip()
                    raise ValueError(
                        "模型未产生有效补偿（"
                        f"{event_info.get('fallback') or 'unknown'}）"
                        + (f"：{fallback_detail}" if fallback_detail else '')
                    )
            except (ValueError, FloatingPointError) as exc:
                self._abort_target_sequence(
                    f"GPR 路点 {index + 1} 求解失败: {exc}",
                    send_stop=True,
                )
                return

        state_to_send = command_state + command_increment
        # Last-line invariant: continuous-path commands can never change the
        # locked channels, even if a future solver returns those components.
        state_to_send[~axis_mask] = locked_state[~axis_mask]
        command_increment = state_to_send - command_state
        if (
            not np.all(np.isfinite(state_to_send))
            or np.any(np.abs(state_to_send) > 20.0 + 1e-9)
        ):
            self._abort_target_sequence(
                f"路点 {index + 1} 的命令越界", send_stop=True
            )
            return

        world_point = self.sequence_target_world_points[index]
        world_dir = self.sequence_target_world_dirs[index]
        self.target_pose_world = {
            'pos': world_point.copy(),
            'dir': world_dir.copy(),
        }
        if hasattr(self.ui, 'vector1Edit') and hasattr(self.ui, 'vector2Edit'):
            self.updating_ui = True
            try:
                self.ui.vector1Edit.setText(
                    f"{world_point[0]:.2f} {world_point[1]:.2f} "
                    f"{world_point[2]:.2f}"
                )
                self.ui.vector2Edit.setText(
                    f"{world_dir[0]:.4f} {world_dir[1]:.4f} "
                    f"{world_dir[2]:.4f}"
                )
            finally:
                self.updating_ui = False
        self.visualize_pose(
            "SequenceTarget", world_point, world_dir, [1.0, 0.8, 0.1]
        )

        plan = (event_info.get('command_plan') if event_info is not None
                else self._plan_goto_command(state_to_send))
        if np.any(np.abs(np.asarray(plan.serialized_target)[~axis_mask] -
                         np.asarray([float(format(x, '.4f')) for x in locked_state])[~axis_mask]) > 1e-9):
            self._abort_target_sequence('量化计划改变了锁定轴', send_stop=True)
            return
        state_to_send = np.asarray(plan.serialized_target, dtype=float)
        command_increment = np.asarray(plan.increment, dtype=float)
        if not self.send_goto_command(plan):
            self._abort_target_sequence(
                f"路点 {index + 1} 命令发送失败", send_stop=True
            )
            return

        self.sequence_pending_state = state_to_send.copy()
        self.sequence_pending_nominal_state = nominal_target.copy()
        self.sequence_pending_q_m = (
            None if q_m_current is None else q_m_current.copy()
        )
        self.sequence_pending_command = command_increment.copy()
        self.sequence_pending_gpr_info = (
            None if event_info is None else dict(event_info)
        )
        self.sequence_active_target_index = index
        self.sequence_motion_index = index + 1
        self.waiting_for_sequence_move = True
        self.is_motor_moving = True
        self.sequence_command_id += 1
        self.sequence_command_send_monotonic = time.monotonic()
        command_id = int(self.sequence_command_id)
        qt.QTimer.singleShot(
            int(float(self.open_loop_command_timeout_s) * 1000.0),
            lambda command_id=command_id: self._check_sequence_command_timeout(
                command_id
            ),
        )
        self.update_target_sequence_status()

        if hasattr(self.ui, 'logTextEdit'):
            message = (
                f"[Direct GOTO {index + 1}/{len(self.sequence_target_states)}] "
                f"nominal={np.round(nominal_target, 4)} "
                f"command={np.round(state_to_send, 4)}"
            )
            if event_info is not None:
                correction = state_to_send - nominal_target
                message += (
                    f" gpr_applied={event_info['model_applied']}"
                    f" correction={np.round(correction, 4)}"
                    f" solver={event_info.get('solver', 'unknown')}"
                    f" solve_ms={float(event_info.get('solve_time_ms', np.nan)):.1f}"
                    f" confidence={float(event_info['confidence']):.3f} "
                    f"fallback={event_info['fallback'] or 'none'}"
                )
                if event_info.get('history_primed', False):
                    message += " history=stationary_prime"
                if event_info.get('outside_training_step', False):
                    message += " extrapolation=warning"
            self.ui.logTextEdit.append(message)

    def _complete_sequence_waypoint(self):
        index = self.sequence_active_target_index
        hit_ras = self.sample_sequence_intersection_path(force=True)
        self._accept_sequence_physical_boundary(hit_ras is not None)
        if index is not None and hit_ras is not None:
            target_ras = self.sequence_target_points_ras[int(index)]
            error = float(np.linalg.norm(hit_ras - target_ras))
            path_key = 'gpr' if self.sequence_use_gpr_compensation else 'open_loop'
            gpr_info = self.sequence_pending_gpr_info or {}
            nominal_state = (
                np.full(4, np.nan)
                if self.sequence_pending_nominal_state is None
                else np.asarray(
                    self.sequence_pending_nominal_state, dtype=float
                ).reshape(4)
            )
            command_state = (
                np.full(4, np.nan)
                if self.sequence_pending_state is None
                else np.asarray(
                    self.sequence_pending_state, dtype=float
                ).reshape(4)
            )
            correction = command_state - nominal_state
            residual_mean = np.asarray(
                gpr_info.get('residual_mean', np.full(4, np.nan)),
                dtype=float,
            ).reshape(4)
            self.sequence_endpoint_errors[path_key].append(error)
            if not hasattr(self, 'sequence_endpoint_records'):
                self.sequence_endpoint_records = {'open_loop': [], 'gpr': []}
            self.sequence_endpoint_records[path_key].append({
                'WaypointIndex': int(index),
                'DirectGotoCount': 1,
                'Target_RAS_X': float(target_ras[0]),
                'Target_RAS_Y': float(target_ras[1]),
                'Target_RAS_Z': float(target_ras[2]),
                'Hit_RAS_X': float(hit_ras[0]),
                'Hit_RAS_Y': float(hit_ras[1]),
                'Hit_RAS_Z': float(hit_ras[2]),
                'EndpointError_mm': error,
                'NdiFrameId': int(getattr(self, 'latest_ndi_frame_id', -1)),
                'NdiDeviceTimestamp': float(
                    getattr(self, 'latest_ndi_timestamp', np.nan)
                ),
                'GprApplied': int(bool(gpr_info.get('model_applied', False))),
                'GprHistoryPrimed': int(bool(
                    gpr_info.get('history_primed', False)
                )),
                'GprIterations': int(gpr_info.get('iterations', 0)),
                'GprSolver': str(gpr_info.get('solver', '')),
                'GprSolveTime_ms': float(
                    gpr_info.get('solve_time_ms', np.nan)
                ),
                'GprConfidence': float(gpr_info.get('confidence', np.nan)),
                'GprFallback': str(gpr_info.get('fallback') or ''),
                'Nominal_X1_mm': float(nominal_state[0]),
                'Nominal_Y1_mm': float(nominal_state[1]),
                'Nominal_X2_mm': float(nominal_state[2]),
                'Nominal_Y2_mm': float(nominal_state[3]),
                'Command_X1_mm': float(command_state[0]),
                'Command_Y1_mm': float(command_state[1]),
                'Command_X2_mm': float(command_state[2]),
                'Command_Y2_mm': float(command_state[3]),
                'GprCorrection_X1_mm': float(correction[0]),
                'GprCorrection_Y1_mm': float(correction[1]),
                'GprCorrection_X2_mm': float(correction[2]),
                'GprCorrection_Y2_mm': float(correction[3]),
                'GprResidual_X1_mm': float(residual_mean[0]),
                'GprResidual_Y1_mm': float(residual_mean[1]),
                'GprResidual_X2_mm': float(residual_mean[2]),
                'GprResidual_Y2_mm': float(residual_mean[3]),
            })

        if self.sequence_pending_state is not None:
            self.current_axis_state = np.asarray(
                self.sequence_pending_state, dtype=float
            ).copy()
        if (
            self.sequence_use_gpr_compensation
            and self.sequence_pending_q_m is not None
            and self.sequence_pending_command is not None
        ):
            self.gpr_prev_prev_q_m = (
                None
                if self.gpr_prev_q_m is None
                else np.asarray(
                    self.gpr_prev_q_m, dtype=float
                ).reshape(4).copy()
            )
            self.gpr_prev_q_m = np.asarray(
                self.sequence_pending_q_m, dtype=float
            ).copy()
            self.prev_prev_delta_q_cmd = np.asarray(
                self.prev_delta_q_cmd, dtype=float
            ).reshape(4).copy()
            self.prev_delta_q_cmd = np.asarray(
                self.sequence_pending_command, dtype=float
            ).copy()
        else:
            self.gpr_prev_q_m = None
            self.gpr_prev_prev_q_m = None
            self.prev_delta_q_cmd = np.zeros(4)
            self.prev_prev_delta_q_cmd = np.zeros(4)

        self.waiting_for_sequence_move = False
        self.sequence_active_target_index = None
        self.sequence_pending_state = None
        self.sequence_pending_nominal_state = None
        self.sequence_pending_q_m = None
        self.sequence_pending_command = None
        self.sequence_pending_gpr_info = None
        self.sequence_command_send_monotonic = np.nan
        self.sequence_waiting_for_fresh_ndi = False
        self.sequence_fresh_ndi_wait_deadline_monotonic = np.nan
        self.sequence_fresh_ndi_retry_scheduled = False
        if self.sequence_sample_timer:
            # The selected path begins at the first settled target.  Excluding
            # the home-to-first approach keeps both path metrics comparable.
            self.sequence_sample_timer.start()
        qt.QTimer.singleShot(
            int(self.sequence_inter_waypoint_delay_ms),
            self.execute_next_sequence_target,
        )

    def _check_sequence_command_timeout(self, command_id):
        """Compatibility entry point; epoch/host-ID transaction owns timeout."""
        token = getattr(self, '_motion_transaction_tokens', {}).get('sequence')
        if token is not None:
            self._check_serial_transaction_timeout(*token)

    def _current_sequence_hit_ras(self):
        if not self.tracker or not self.base_to_tip_is_calibrated:
            return None
        if not self._latest_ndi_frame_is_fresh():
            return None
        world_to_tip = self.calculate_latest_raw_world_to_tip_transform()
        if world_to_tip is None:
            return None
        try:
            ray_start, ray_dir = self._platform_line_from_world_to_tip(
                world_to_tip
            )
            hit_ras, _ = self._intersect_skull(ray_start, ray_dir)
        except Exception:
            return None
        if hit_ras is None:
            return None
        hit_ras = np.asarray(hit_ras, dtype=float).reshape(3)
        return hit_ras if np.all(np.isfinite(hit_ras)) else None

    def sample_sequence_intersection_path(self, force=False):
        if not self.sequence_motion_active:
            return None
        frame_id = int(getattr(self, 'latest_ndi_frame_id', -1))
        if not force and frame_id == self.sequence_last_sample_frame_id:
            return None
        hit_ras = self._current_sequence_hit_ras()
        if hit_ras is None:
            return None
        self.sequence_last_sample_frame_id = frame_id
        path_key = 'gpr' if self.sequence_use_gpr_compensation else 'open_loop'
        path = self.sequence_measured_paths[path_key]
        should_append = (
            self.sequence_last_hit_ras is None
            or np.linalg.norm(hit_ras - self.sequence_last_hit_ras) >= 0.02
        )
        if should_append:
            path.append(hit_ras.copy())
            self.sequence_path_records[path_key].append({
                'SampleIndex': len(path) - 1,
                'HostWallTime': time.time(),
                'HostMonoTime': time.monotonic(),
                'NdiFrameId': frame_id,
                'NdiDeviceTimestamp': float(
                    getattr(self, 'latest_ndi_timestamp', np.nan)
                ),
                'TrackingQuality': float(
                    getattr(self, 'latest_ndi_quality', np.nan)
                ),
                'RAS_X': float(hit_ras[0]),
                'RAS_Y': float(hit_ras[1]),
                'RAS_Z': float(hit_ras[2]),
            })
            self.sequence_last_hit_ras = hit_ras.copy()
            if not force and self.waiting_for_sequence_move:
                self.sequence_visual_segment_samples.append(hit_ras.copy())

        # Keep dense NDI samples for CSV/metrics. At each settled waypoint,
        # select only a few evenly spaced samples from this motion segment for
        # the visible curve, then append the settled endpoint itself.
        if force:
            node = self.sequence_path_nodes.get(path_key)
            if node is not None:
                candidates = self.sequence_visual_segment_samples
                maximum = max(
                    int(self.sequence_visual_max_intermediate_points), 0
                )
                if maximum > 0 and candidates:
                    if len(candidates) <= maximum:
                        selected = candidates
                    else:
                        indices = np.floor(np.linspace(
                            0.0,
                            float(len(candidates) + 1),
                            maximum + 2,
                        )[1:-1]).astype(int)
                        indices = np.clip(indices, 0, len(candidates) - 1)
                        selected = [candidates[index] for index in indices]
                    for point in selected:
                        node.AddControlPoint(
                            vtk.vtkVector3d(*map(float, point))
                        )
                node.AddControlPoint(vtk.vtkVector3d(*map(float, hit_ras)))
            self.sequence_visual_segment_samples = []
        return hit_ras

    @staticmethod
    def _nearest_path_metrics(samples, reference):
        samples = np.asarray(samples, dtype=float).reshape(-1, 3)
        reference = np.asarray(reference, dtype=float).reshape(-1, 3)
        if len(samples) == 0 or len(reference) == 0:
            return {'count': len(samples), 'rmse': np.nan, 'mean': np.nan, 'max': np.nan}
        if len(reference) == 1:
            nearest = np.linalg.norm(samples - reference[0], axis=1)
        else:
            segment_start = reference[:-1]
            segment_vector = reference[1:] - segment_start
            length_squared = np.sum(segment_vector ** 2, axis=1)
            nearest = np.full(len(samples), np.inf)
            for sample_index, sample in enumerate(samples):
                relative = sample - segment_start
                parameter = np.divide(
                    np.sum(relative * segment_vector, axis=1),
                    length_squared,
                    out=np.zeros_like(length_squared),
                    where=length_squared > 1e-12,
                )
                parameter = np.clip(parameter, 0.0, 1.0)
                projection = segment_start + parameter[:, None] * segment_vector
                nearest[sample_index] = float(np.min(
                    np.linalg.norm(sample - projection, axis=1)
                ))
        return {
            'count': int(len(samples)),
            'rmse': float(np.sqrt(np.mean(nearest ** 2))),
            'mean': float(np.mean(nearest)),
            'max': float(np.max(nearest)),
        }

    def _compute_sequence_comparison_results(self):
        target = self.sequence_target_points_ras
        open_path = self.sequence_measured_paths['open_loop']
        gpr_path = self.sequence_measured_paths['gpr']
        open_metrics = self._nearest_path_metrics(open_path, target)
        gpr_metrics = self._nearest_path_metrics(gpr_path, target)
        open_end = np.asarray(self.sequence_endpoint_errors['open_loop'], dtype=float)
        gpr_end = np.asarray(self.sequence_endpoint_errors['gpr'], dtype=float)

        def endpoint_metrics(values):
            if values.size == 0:
                return {'count': 0, 'rmse': np.nan, 'mean': np.nan, 'max': np.nan}
            return {
                'count': int(values.size),
                'rmse': float(np.sqrt(np.mean(values ** 2))),
                'mean': float(np.mean(values)),
                'max': float(np.max(values)),
            }

        path_delta = np.nan
        path_percent = np.nan
        if np.isfinite(open_metrics['rmse']) and np.isfinite(gpr_metrics['rmse']):
            path_delta = open_metrics['rmse'] - gpr_metrics['rmse']
            if open_metrics['rmse'] > 1e-12:
                path_percent = 100.0 * path_delta / open_metrics['rmse']
        results = {
            'open_loop_path': open_metrics,
            'gpr_path': gpr_metrics,
            'open_loop_endpoints': endpoint_metrics(open_end),
            'gpr_endpoints': endpoint_metrics(gpr_end),
            'path_rmse_improvement_mm': float(path_delta),
            'path_rmse_improvement_percent': float(path_percent),
        }
        self.sequence_comparison_results = results
        return results

    def _log_sequence_comparison_results(self):
        results = self._compute_sequence_comparison_results()
        if not hasattr(self.ui, 'logTextEdit'):
            return
        self.ui.logTextEdit.append("\n=== Open Loop vs GPR 路径对比 ===")
        for key, label in (
            ('open_loop_path', '普通开环路径'),
            ('gpr_path', 'GPR 路径'),
            ('open_loop_endpoints', '普通开环停稳点'),
            ('gpr_endpoints', 'GPR 停稳点'),
        ):
            item = results[key]
            self.ui.logTextEdit.append(
                f"{label}: N={item['count']}, RMSE={item['rmse']:.3f} mm, "
                f"Mean={item['mean']:.3f} mm, Max={item['max']:.3f} mm"
            )
        delta = results['path_rmse_improvement_mm']
        percent = results['path_rmse_improvement_percent']
        self.ui.logTextEdit.append(
            f"路径 RMSE 改善量（普通开环-GPR）: {delta:.3f} mm "
            f"({percent:.1f}%)"
        )
        self.ui.logTextEdit.append(
            "曲线颜色: 目标=黄色，普通开环=红色，GPR=青色。"
        )

    def _sequence_file_stem(self, path_key):
        context = self.sequence_pass_context.get(path_key)
        if context is None:
            context = self._experiment_context()
        return (
            f"path_{self._safe_file_token(path_key)}_"
            f"{self._safe_file_token(context.get('run_id', 'run'))}"
        )

    def _export_sequence_pass(self, path_key, completion_status='complete'):
        """Write raw NDI path samples and settled waypoint errors."""
        self._ensure_experiment_data_dirs()
        context = self.sequence_pass_context.get(path_key)
        if context is None:
            return None
        stem = self._sequence_file_stem(path_key)
        path_file = os.path.join(self.experiment_data_dir, stem + '_samples.csv')
        waypoint_file = os.path.join(
            self.experiment_data_dir, stem + '_waypoints.csv'
        )
        common = {
            'ExperimentSession': context['experiment_session'],
            'TrialIndex': context['trial_index'],
            'RunId': context.get('run_id', ''),
            'Mode': path_key,
            'HeadModel': context['head_model'],
            'CalibrationVersion': context['calibration_version'],
            'GprModelVersion': context['gpr_model_version'],
            'CompletionStatus': str(completion_status),
            'MovingAxes': context.get('moving_axes', 'X1,Y1'),
            'Locked_X2_mm': float(context.get('locked_x2_mm', np.nan)),
            'Locked_Y2_mm': float(context.get('locked_y2_mm', np.nan)),
        }
        sample_fields = list(common) + [
            'SampleIndex', 'HostWallTime', 'HostMonoTime', 'NdiFrameId',
            'NdiDeviceTimestamp', 'TrackingQuality', 'RAS_X', 'RAS_Y', 'RAS_Z',
        ]
        with open(path_file, 'w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=sample_fields)
            writer.writeheader()
            for record in self.sequence_path_records[path_key]:
                writer.writerow({**common, **record})
        endpoint_fields = list(common) + [
            'WaypointIndex', 'DirectGotoCount',
            'Target_RAS_X', 'Target_RAS_Y', 'Target_RAS_Z',
            'Hit_RAS_X', 'Hit_RAS_Y', 'Hit_RAS_Z', 'EndpointError_mm',
            'NdiFrameId', 'NdiDeviceTimestamp',
            'GprApplied', 'GprHistoryPrimed', 'GprIterations', 'GprSolver',
            'GprSolveTime_ms',
            'GprConfidence', 'GprFallback',
            'Nominal_X1_mm', 'Nominal_Y1_mm',
            'Nominal_X2_mm', 'Nominal_Y2_mm',
            'Command_X1_mm', 'Command_Y1_mm',
            'Command_X2_mm', 'Command_Y2_mm',
            'GprCorrection_X1_mm', 'GprCorrection_Y1_mm',
            'GprCorrection_X2_mm', 'GprCorrection_Y2_mm',
            'GprResidual_X1_mm', 'GprResidual_Y1_mm',
            'GprResidual_X2_mm', 'GprResidual_Y2_mm',
        ]
        with open(waypoint_file, 'w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=endpoint_fields)
            writer.writeheader()
            for record in self.sequence_endpoint_records[path_key]:
                writer.writerow({**common, **record})
        self.sequence_exported_files[path_key] = {
            'samples': path_file,
            'waypoints': waypoint_file,
        }
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(
                f'{path_key} raw path: {path_file}\n'
                f'{path_key} endpoints: {waypoint_file}'
            )
        return self.sequence_exported_files[path_key]

    def _export_sequence_comparison(self):
        if not all(self.sequence_pass_complete.values()):
            return None
        if self.sequence_comparison_exported_path:
            return self.sequence_comparison_exported_path
        open_context = self.sequence_pass_context.get('open_loop')
        gpr_context = self.sequence_pass_context.get('gpr')
        if open_context is None or gpr_context is None:
            return None
        if (
            open_context['experiment_session'] != gpr_context['experiment_session']
            or int(open_context['trial_index']) != int(gpr_context['trial_index'])
        ):
            raise ValueError('普通开环与 GPR 路径不属于同一 Session/Trial')
        if (not open_context.get('path_pair_digest')
                or open_context.get('path_pair_digest') != gpr_context.get('path_pair_digest')
                or open_context.get('path_order') != gpr_context.get('path_order')):
            raise ValueError('路径配对条件或顺序不一致，不能导出为配对比较')
        results = self._compute_sequence_comparison_results()
        summary_file = os.path.join(
            self.experiment_data_dir, 'path_comparison_summary_v2.csv'
        )
        fields = [
            'Time', 'ExperimentSession', 'TrialIndex', 'HeadModel',
            'CalibrationVersion', 'GprModelVersion', 'PickedPointCount',
            'OpenRunId', 'GprRunId', 'PathPairDigest', 'PathOrder',
            'WaypointCount', 'OpenPathSamples', 'GprPathSamples',
            'OpenPathRMSE_mm', 'GprPathRMSE_mm', 'PathImprovement_mm',
            'PathImprovement_percent', 'OpenEndpointRMSE_mm',
            'GprEndpointRMSE_mm', 'OpenEndpointMax_mm', 'GprEndpointMax_mm',
        ]
        row = {
            'Time': time.strftime('%Y-%m-%d %H:%M:%S'),
            'ExperimentSession': open_context['experiment_session'],
            'TrialIndex': open_context['trial_index'],
            'HeadModel': open_context['head_model'],
            'CalibrationVersion': open_context['calibration_version'],
            'GprModelVersion': gpr_context['gpr_model_version'],
            'OpenRunId': open_context.get('run_id', ''),
            'GprRunId': gpr_context.get('run_id', ''),
            'PathPairDigest': open_context['path_pair_digest'],
            'PathOrder': open_context['path_order'],
            'PickedPointCount': len(self.target_sequence_points_ras),
            'WaypointCount': len(self.sequence_target_points_ras),
            'OpenPathSamples': results['open_loop_path']['count'],
            'GprPathSamples': results['gpr_path']['count'],
            'OpenPathRMSE_mm': results['open_loop_path']['rmse'],
            'GprPathRMSE_mm': results['gpr_path']['rmse'],
            'PathImprovement_mm': results['path_rmse_improvement_mm'],
            'PathImprovement_percent': results['path_rmse_improvement_percent'],
            'OpenEndpointRMSE_mm': results['open_loop_endpoints']['rmse'],
            'GprEndpointRMSE_mm': results['gpr_endpoints']['rmse'],
            'OpenEndpointMax_mm': results['open_loop_endpoints']['max'],
            'GprEndpointMax_mm': results['gpr_endpoints']['max'],
        }
        exists = os.path.exists(summary_file)
        with open(summary_file, 'a', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(f'Path comparison summary: {summary_file}')
        self.sequence_comparison_exported_path = summary_file
        return summary_file

    def onExportPathComparisonButton(self):
        if self._sequence_busy():
            slicer.util.warningDisplay('请先等待当前路径运行结束。')
            return
        if not all(self.sequence_pass_complete.values()):
            slicer.util.warningDisplay('请先完成同一试次的普通开环和 GPR 两条路径。')
            return
        try:
            summary = self._export_sequence_comparison()
            self._set_experiment_status(f'Path comparison exported: {summary}')
        except Exception as exc:
            slicer.util.errorDisplay(f'路径对比导出失败: {exc}')

    def _finish_sequence_pass(self, reason="done"):
        if self.sequence_sample_timer:
            self.sequence_sample_timer.stop()
        self.sequence_motion_active = False
        self.waiting_for_sequence_move = False
        self.sequence_active_target_index = None
        self.sequence_pending_state = None
        self.sequence_pending_nominal_state = None
        self.sequence_pending_q_m = None
        self.sequence_pending_command = None
        self.sequence_pending_gpr_info = None
        self.sequence_command_send_monotonic = np.nan
        self.sequence_waiting_for_fresh_ndi = False
        self.sequence_fresh_ndi_wait_deadline_monotonic = np.nan
        self.sequence_fresh_ndi_retry_scheduled = False
        self.is_motor_moving = False
        path_key = 'gpr' if self.sequence_use_gpr_compensation else 'open_loop'

        if reason != "done":
            self._abort_target_sequence(reason, send_stop=True)
            return
        self.sequence_pass_complete[path_key] = True
        if hasattr(self, '_export_sequence_pass'):
            self._export_sequence_pass(path_key)
        if getattr(self, '_audit_attempt_kind', '') == 'path':
            self._end_control_attempt('complete', str(reason))
        self.sequence_compare_phase = None
        self.sequence_use_gpr_compensation = False
        self._update_sequence_button_text()
        self.update_target_sequence_status("完成")
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(f"=== {path_key} 路径完成 ===")
        if hasattr(self, '_set_experiment_status'):
            path_records = getattr(
                self, 'sequence_path_records', {'open_loop': [], 'gpr': []}
            )
            self._set_experiment_status(
                f"{'GPR 补偿' if path_key == 'gpr' else '开环'}路径完成："
                f"{len(path_records[path_key])} samples"
            )
        if (
            self.sequence_pass_complete['open_loop']
            and self.sequence_pass_complete['gpr']
        ):
            self._log_sequence_comparison_results()

    def _update_sequence_button_text(self):
        if hasattr(self.ui, 'moveTargetSequenceButton'):
            self.ui.moveTargetSequenceButton.text = (
                "停止目标点序列"
                if self.sequence_motion_active and not self.sequence_use_gpr_compensation
                else "运行开环路径"
            )
        if hasattr(self.ui, 'moveTargetSequenceGprButton'):
            self.ui.moveTargetSequenceGprButton.text = (
                "停止序列 + GPR"
                if self.sequence_motion_active and self.sequence_use_gpr_compensation
                else "运行 GPR 路径"
            )

    def _abort_target_sequence(self, reason="aborted", send_stop=False):
        if getattr(self, '_audit_attempt_kind', '') == 'path':
            self._end_control_attempt('aborted', str(reason))
        was_busy = self._sequence_busy()
        # A user pressing the active sequence button is a stop request.  Queue
        # STOP before exporting the potentially large partial path.
        if send_stop and self.serial_controller and self.serial_controller.connected:
            self.send_serial_command("STOP")
        path_key = (
            'gpr' if self.sequence_use_gpr_compensation else 'open_loop'
        )
        if (
            was_busy
            and self.sequence_pass_context.get(path_key) is not None
            and (
                self.sequence_path_records.get(path_key)
                or self.sequence_endpoint_records.get(path_key)
            )
        ):
            try:
                self._export_sequence_pass(
                    path_key, completion_status=f'aborted:{reason}'
                )
            except Exception as exc:
                print(f'保存中止路径失败: {exc}')
        if self.sequence_sample_timer:
            self.sequence_sample_timer.stop()
        self.sequence_motion_active = False
        self.sequence_compare_phase = None
        self.sequence_use_gpr_compensation = False
        self.sequence_active_target_index = None
        self.waiting_for_sequence_move = False
        self.sequence_pending_state = None
        self.sequence_pending_nominal_state = None
        self.sequence_pending_q_m = None
        self.sequence_pending_command = None
        self.sequence_pending_gpr_info = None
        self.sequence_command_send_monotonic = np.nan
        self.sequence_waiting_for_fresh_ndi = False
        self.sequence_fresh_ndi_wait_deadline_monotonic = np.nan
        self.sequence_fresh_ndi_retry_scheduled = False
        self.gpr_prev_q_m = None
        self.gpr_prev_prev_q_m = None
        self.prev_delta_q_cmd = np.zeros(4)
        self.prev_prev_delta_q_cmd = np.zeros(4)
        self.is_motor_moving = False
        self._update_sequence_button_text()
        self.update_target_sequence_status(reason)
        if was_busy and hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(f"=== 路径实验终止: {reason} ===")
        if was_busy:
            self._set_experiment_status(f'路径实验已停止：{reason}')

    def onClearTargetPickerButton(self):
        """清除按钮：删除线和清空输入框"""
        if not self._guard_runtime_mutation('清除目标'):
            return
        if self._sequence_busy():
            self._abort_target_sequence("目标已清除", send_stop=True)
        if self.vector_line_node:
            slicer.mrmlScene.RemoveNode(self.vector_line_node)
            self.vector_line_node = None

        if self.target_sequence_node:
            slicer.mrmlScene.RemoveNode(self.target_sequence_node)
            self.target_sequence_node = None
        for name in (
            "SequencePath_Target",
            "SequencePath_OpenLoop",
            "SequencePath_GPR",
        ):
            node = slicer.mrmlScene.GetFirstNodeByName(name)
            if node:
                slicer.mrmlScene.RemoveNode(node)
        self.target_sequence_points_ras = []
        self.target_sequence_points_world = []
        self.sequence_target_states = []
        self.sequence_target_world_points = []
        self.sequence_target_world_dirs = []
        self.sequence_target_points_ras = []
        self.sequence_path_nodes = {'open_loop': None, 'gpr': None}
        self.sequence_path_node = None
        self.sequence_measured_paths = {'open_loop': [], 'gpr': []}
        self.sequence_endpoint_errors = {'open_loop': [], 'gpr': []}
        self.sequence_path_records = {'open_loop': [], 'gpr': []}
        self.sequence_endpoint_records = {'open_loop': [], 'gpr': []}
        self.sequence_pass_context = {'open_loop': None, 'gpr': None}
        self.sequence_exported_files = {'open_loop': None, 'gpr': None}
        self.sequence_comparison_exported_path = None
        self.sequence_pass_complete = {'open_loop': False, 'gpr': False}
        self.sequence_comparison_results = None
        self.update_target_sequence_status()

        if hasattr(self.ui, 'vector1Edit'): self.ui.vector1Edit.setText("")
        if hasattr(self.ui, 'vector2Edit'): self.ui.vector2Edit.setText("")

        # --- [关键修复] 清空 UI 坐标时，同步清除全局目标记忆 ---
        self.target_pose_world = None

        # 退出可能的放置模式
        interactionNode = slicer.app.applicationLogic().GetInteractionNode()
        interactionNode.SetCurrentInteractionMode(slicer.vtkMRMLInteractionNode.ViewTransform)

    def visualize_pose(self, name, position, direction, color):
        """
        在3D空间中可视化一个位置和方向
        """
        try:
            # 1. 创建或获取 MarkupsLineNode
            node_name = f"Vis_{name}"
            line_node = slicer.mrmlScene.GetFirstNodeByName(node_name)
            if not line_node:
                line_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", node_name)
                line_node.CreateDefaultDisplayNodes()
                line_node.GetDisplayNode().SetSelectedColor(color[0], color[1], color[2])
                line_node.GetDisplayNode().SetPropertiesLabelVisibility(False)  # 隐藏距离标签

            # 2. 计算显示长度 (为了可视化方便，可以将方向向量延长)
            # 这里假设 direction 是方向向量，我们画一根 50mm 长的线表示方向
            pos_np = np.array(position)
            dir_np = np.array(direction)
            norm = np.linalg.norm(dir_np)
            if norm < 1e-6:
                return  # 向量太小不画

            # 归一化后延长 50mm，或者直接使用原始向量长度
            # 方案A: 使用原始长度 (如果 vector2Edit 输入的是位移)
            # end_np = pos_np + dir_np

            # 方案B: 固定长度可视化 (如果 vector2Edit 经常是单位向量，建议用这个)
            vis_length = 500.0
            end_np = pos_np + (dir_np / norm) * vis_length

            # 3. 更新点
            line_node.RemoveAllControlPoints()
            line_node.AddControlPoint(pos_np)
            line_node.AddControlPoint(end_np)

        except Exception as e:
            print(f"Visualization error: {e}")

    def _compute_feedback_metrics(
        self,
        trajectory_points=None,
        command_increment_history=None,
        control_sample_period_s=None,
        control_event_records=None,
    ):
        trajectory_points = trajectory_points if trajectory_points is not None else self.trajectory_points
        command_increment_history = command_increment_history if command_increment_history is not None else self.command_increment_history
        control_event_records = (
            control_event_records
            if control_event_records is not None
            else getattr(self, 'control_event_records', [])
        )
        dt = float(control_sample_period_s if control_sample_period_s is not None else getattr(self, 'control_sample_period_s', 0.1))
        dt = max(dt, 1e-6)

        if len(command_increment_history) == 0 and len(trajectory_points) == 0:
            return {
                'jerk_rms': 0.0,
                'control_effort': 0.0,
                'smoothness': 0.0,
                'effort': 0.0,
                'feedback_event_count': 0,
                'goto_duration_total_s': 0.0,
                'goto_duration_mean_s': 0.0,
            }

        command_increments = np.asarray(command_increment_history, dtype=float)
        if len(command_increments) > 0:
            actuator_velocity_cmds = command_increments / dt
            velocity_norms = np.linalg.norm(actuator_velocity_cmds, axis=1)
            control_effort = float(np.sum(velocity_norms) * dt)
        else:
            control_effort = 0.0

        trajectory_points = np.asarray(trajectory_points, dtype=float)
        if len(trajectory_points) >= 4:
            velocity = np.diff(trajectory_points, axis=0) / dt
            acceleration = np.diff(velocity, axis=0) / dt
            jerk = np.diff(acceleration, axis=0) / dt
            jerk_norms = np.linalg.norm(jerk, axis=1)
            trajectory_smoothness = float(np.sqrt(np.mean(jerk_norms ** 2)))
        else:
            trajectory_smoothness = 0.0

        goto_durations = np.asarray(
            [
                float(record['GotoDuration_s'])
                for record in control_event_records
                if np.isfinite(float(record.get('GotoDuration_s', np.nan)))
                and float(record['GotoDuration_s']) >= 0.0
            ],
            dtype=float,
        )
        return {
            'jerk_rms': trajectory_smoothness,
            'control_effort': control_effort,
            'smoothness': trajectory_smoothness,
            'effort': control_effort,
            'feedback_event_count': int(len(control_event_records)),
            'goto_duration_total_s': float(np.sum(goto_durations)),
            'goto_duration_mean_s': (
                float(np.mean(goto_durations)) if len(goto_durations) else 0.0
            ),
        }

    def record_control_result(
        self, mode, pos_err, ang_err, conv_time, metrics=None, context=None,
        completion_status='unknown',
    ):
        # Append schema v2; never alter or rename the legacy results table.
        self._ensure_experiment_data_dirs()
        context = dict(context or self._experiment_context())
        metrics = metrics if metrics is not None else self._compute_feedback_metrics()
        final = dict(getattr(self, '_final_measurement_metadata', {}))
        valid = bool(final.get('FinalMeasurementValid', False))
        finite = lambda value: value is not None and np.isfinite(float(value))
        pos = float(pos_err) if valid and finite(pos_err) else None
        angle = float(ang_err) if valid and finite(ang_err) else None
        within = bool(pos is not None and angle is not None and
                      pos <= self.control_tolerance_pos and angle <= self.control_tolerance_ang)
        row = {
            'schema_version': 2, 'Time': time.strftime('%Y-%m-%d %H:%M:%S'),
            'ExperimentSession': context['experiment_session'],
            'TrialIndex': context['trial_index'], 'RunId': context.get('run_id', ''),
            'HeadModel': context.get('head_model', 'Head'),
            'CalibrationVersion': context.get('calibration_version', ''),
            'GprModelVersion': context.get('gpr_model_version', ''),
            'Feedback_Type': mode.upper(), 'TRE_mm': pos,
            'Angular_Error_deg': angle,
            'SurfaceIntersectionErrorNDI_mm': pos, 'AxisAngleNDI_deg': angle,
            'IndependentPositionError_mm': None, 'IndependentAngleError_deg': None,
            'ReferenceSource': 'NDI_surface_intersection',
            'ReferenceIsIndependentTruth': 0,
            'FinalMeasurementValid': int(valid),
            'ValidFinalSamples': int(final.get('ValidFinalSamples', 0)),
            'FallbackError': final.get('FallbackError'),
            'FallbackAngle': final.get('FallbackAngle'),
            'FallbackReason': final.get('FallbackReason', ''),
            'Convergence_Time_s': float(conv_time),
            'Jerk_RMS': None,
            'LegacyNominalPeriodJerk': metrics.get('jerk_rms'),
            'JerkMeaning': 'legacy_nominal_period_display_curve_only',
            'Control_Effort': metrics.get('control_effort'),
            'FeedbackEventCount': metrics.get('feedback_event_count', 0),
            'GotoDurationTotal_s': metrics.get('goto_duration_total_s', 0),
            'GotoDurationMean_s': metrics.get('goto_duration_mean_s', 0),
            'CompletionStatus': str(completion_status),
            'FinalWithinTolerance': int(within),
            'StrictSuccess': int(within and valid and self._run_data_valid and
                                 completion_status in ('converged', 'braked')),
            'DataValidity': int(self._run_data_valid),
            'MotionSpeedSetting_mm_s': float(getattr(self, 'gpr_speed_setting', np.nan)),
            'MotionAccelerationSetting_mm_s2': float(getattr(self, 'gpr_acceleration_setting', np.nan)),
            'ConfigDigest': context.get('control_profile_digest', ''),
        }
        save_file = os.path.join(self.experiment_data_dir, 'control_feedback_results_v2.csv')
        try:
            exists = os.path.exists(save_file) and os.path.getsize(save_file) > 0
            if exists:
                with open(save_file, encoding='utf-8', newline='') as stream:
                    if next(csv.reader(stream), []) != list(row):
                        raise ValueError('Existing v2 summary schema differs; original file retained')
            with open(save_file, 'a', encoding='utf-8', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                if not exists:
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
            self._control_summary_written = True
            return save_file
        except Exception as exc:
            self._run_data_valid = False
            self._set_experiment_status('结果保存失败：' + str(exc))
            raise

    def _export_control_event_trace(self, mode, records, context=None):
        if not records:
            return None
        self._ensure_experiment_data_dirs()
        context = dict(context or self._experiment_context())
        filename = (
            f"control_events_{self._safe_file_token(mode)}_"
            f"{self._safe_file_token(context.get('run_id', context['experiment_session']))}.csv"
        )
        path = os.path.join(self.experiment_data_dir, filename)
        fieldnames = list(dict.fromkeys(key for record in records for key in record))
        with open(path, 'w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
        if hasattr(self.ui, 'logTextEdit'):
            self.ui.logTextEdit.append(f'Control event trace: {path}')
        return path

    def visualize_and_save_trajectory(self, mode, points, context=None):

        if not points or len(points) < 2: return

        # 1. 在 3D Slicer 中创建或更新曲线节点 (vtkMRMLMarkupsCurveNode)
        node_name = f"Trajectory_{mode.upper()}"
        curve_node = slicer.mrmlScene.GetFirstNodeByName(node_name)
        if not curve_node:
            curve_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsCurveNode", node_name)
            curve_node.CreateDefaultDisplayNodes()

            # 根据算法模式分配不同的颜色进行直观对比
            if mode == "dls":
                color = (1.0, 0.0, 0.0)  # 红色：无预测的基础雅可比，可能出现抖动
            elif mode == "ukf":
                color = (0.0, 1.0, 0.0)  # 绿色：UKFUKF滤波后，较平滑
            elif mode == "ukf_gpr":
                color = (0.0, 0.75, 0.35)
            elif mode == "lqr":
                color = (0.0, 0.5, 1.0)  # 蓝色：LQR最优控制，预期最平滑直达靶点
            elif mode == "lqr_gpr":
                color = (0.0, 0.85, 1.0)
            else:
                color = (1.0, 1.0, 0.0)

            curve_node.GetDisplayNode().SetSelectedColor(*color)
            curve_node.GetDisplayNode().SetPropertiesLabelVisibility(False)  # 隐藏点标签防止遮挡
            curve_node.GetDisplayNode().SetGlyphScale(0.5)  # 缩小控制点的球体
            curve_node.GetDisplayNode().SetLineThickness(2.0)  # 加粗轨迹线

        # 清空旧曲线并添加新路径点
        curve_node.RemoveAllControlPoints()
        for p in points:
            curve_node.AddControlPoint(p)

        # 2. 导出轨迹坐标点到 CSV，供论文绘制平滑度对比折线图 (如 MATLAB/Origin)
        self._ensure_experiment_data_dirs()
        context = dict(context or self._experiment_context())
        save_file = os.path.join(
            self.experiment_data_dir,
            f"trajectory_{mode.lower()}_"
            f"{self._safe_file_token(context.get('run_id', context['experiment_session']))}.csv",
        )

        try:
            with open(save_file, 'w', encoding='utf-8', newline='') as f:
                f.write(
                    "ExperimentSession,TrialIndex,RunId,Mode,Step,"
                    "X_RAS,Y_RAS,Z_RAS,HostMonoTime,NdiFrameId,DeviceTime,Valid,Coordinate,FilteredForDisplay\n"
                )
                for step, p in enumerate(points):
                    timing = self._trajectory_samples[step] if step < len(self._trajectory_samples) else {}
                    f.write(
                        f"{context['experiment_session']},"
                        f"{context['trial_index']},"
                        f"{context.get('run_id', '')},{mode.upper()},{step},"
                        f"{p[0]:.4f},{p[1]:.4f},{p[2]:.4f},"
                        f"{timing.get('HostMonoTime', '')},{timing.get('NdiFrameId', '')},"
                        f"{timing.get('DeviceTime', '')},{int(timing.get('Valid', False))},RAS,1\n"
                    )

            if hasattr(self.ui, 'logTextEdit'):
                self.ui.logTextEdit.append(
                    f"  [{mode.upper()} 轨迹已生成] 包含 {len(points)} 个控制点，数据已保存至 {os.path.basename(save_file)}")
        except Exception as e:
            print(f"保存轨迹数据失败: {e}")
            self._run_data_valid = False
            raise


    def _commit_calibration_candidate(self, X, Y, candidate_geometry, metadata, status):
        global geometry_config,dz
        reference = getattr(self, '_fixed_tool_reference', None)
        if reference:
            if (not np.array_equal(matrix_array(X), reference['X'])
                    or candidate_geometry.dz_mm != reference['geometry'].dz_mm):
                raise ValueError('固定工具模式禁止改变 X 或 dz。')
            metadata = dict(metadata, **reference['metadata'])
            status = 'operator_fixed_tool'
        metadata=dict(metadata,validation_status=str(status))
        with open(os.path.abspath(__file__),'rb') as stream:metadata['source_sha256']=hashlib.sha256(stream.read()).hexdigest()
        document=calibration_document(X,Y,candidate_geometry,metadata)
        # Validate and persist the whole candidate before touching any live parameter.
        atomic_save_calibration(os.path.join(self.calibration_save_dir,self.calibration_file_name),document)
        self.base_to_tip_calibration.DeepCopy(self._numpy_to_vtk_matrix(validate_rigid(X)))
        self.base_to_tip_actual.DeepCopy(self.base_to_tip_calibration)
        self.world_to_base_matrix=None if Y is None else self._numpy_to_vtk_matrix(validate_rigid(Y))
        geometry_config,dz=candidate_geometry,candidate_geometry.dz_mm
        self.calibration_metadata,self.calibration_validation_status=metadata,str(status)
        self.base_to_tip_is_calibrated=calibration_ready(status, metadata)
        self.is_calibrated=self.base_to_tip_is_calibrated and Y is not None
        self._calibration_geometry_changed()

    def _collect_pose_async(self,callback,samples=100,interval_ms=20):
        if getattr(self,'_pose_sampler_active',False):raise RuntimeError('A pose collector is already active')
        token=self.run_lifecycle.token
        start=time.monotonic();deadline=start+max(2.,int(samples)*interval_ms/1000.*2.5)
        matrices=[];frames=set();self._pose_sampler_active=True
        def tick():
            if not self._pose_sampler_active:return
            if token!=self.run_lifecycle.token:
                self._pose_sampler_active=False;return
            now=time.monotonic();frame=int(getattr(self,'latest_ndi_frame_id',-1))
            receive=float(getattr(self,'latest_ndi_receive_monotonic',np.nan))
            if self._latest_ndi_frame_is_fresh() and frame not in frames and receive>=start:
                value=self.calculate_latest_raw_world_to_tip_transform()
                if value is not None:
                    try:
                        a=validate_rigid(matrix_array(value),'fresh calibration pose')
                        matrices.append(a);frames.add(frame)
                    except ValueError:pass
            if len(matrices)<samples and now<deadline:
                qt.QTimer.singleShot(max(1,int(interval_ms)),tick);return
            self._pose_sampler_active=False
            result=None
            if len(matrices)>=max(1,int(math.ceil(.8*samples))):
                a=np.eye(4);a[:3,3]=np.mean([m[:3,3] for m in matrices],axis=0)
                a[:3,:3]=R.from_matrix(np.asarray([m[:3,:3] for m in matrices])).mean().as_matrix()
                result=self._numpy_to_vtk_matrix(a)
            callback(result)
        qt.QTimer.singleShot(0,tick)

    def _accept_calibration_pose_boundary(self,matrix):
        if matrix is None:return False
        controller=self.serial_controller
        token=getattr(self,'_settling_transaction',None)
        if token is None:return True
        epoch,identifier,cancel=token;txn=controller.transactions.get(identifier)
        if (txn is None or epoch!=controller.connection_epoch or cancel!=controller.cancellation_token
                or txn.state not in ('done','boundary_accepted')):return False
        receive=float(getattr(self,'latest_ndi_receive_monotonic',np.nan))
        if not np.isfinite(receive) or receive<float(txn.done_time)+float(self.gpr_event_settle_ms)/1000.:return False
        if txn.state=='done':controller.accept_boundary(identifier)
        self._reset_physical_memory('nontraining_calibration_boundary')
        self._settling_transaction=None
        return True

    def _finish_calibration_return_boundary(self):
        def finished(matrix):
            if not self.calibration_in_progress:return
            if not self._accept_calibration_pose_boundary(matrix):
                self.finish_calibration(False,'Return boundary unavailable');return
            self.after_return_home()
        self._collect_pose_async(finished,samples=1)

    def _persist_registration_candidate(self,node,result):
        import tempfile
        folder=self.calibration_save_dir
        os.makedirs(folder,exist_ok=True)
        stage=tempfile.mkdtemp(prefix='registration-',dir=folder)
        h5=os.path.join(folder,'ReferenceToRas.h5');audit=os.path.join(folder,'registration_result.json')
        staged_h5=os.path.join(stage,'ReferenceToRas.h5');staged_json=os.path.join(stage,'registration_result.json')
        backups={}
        try:
            if slicer.util.saveNode(node,staged_h5) is False:raise OSError('Registration transform save failed')
            atomic_json(staged_json,dict(result,schema_version=2,direction='Model_to_World'))
            for target in (h5,audit):
                if os.path.exists(target):
                    backup=target+'.backup-'+str(time.time_ns());shutil.copy2(target,backup);backups[target]=backup
                else:backups[target]=None
            published=[]
            try:
                for source,target in ((staged_h5,h5),(staged_json,audit)):
                    os.replace(source,target);published.append(target)
            except Exception:
                for target in published:
                    if backups[target]:shutil.copy2(backups[target],target)
                    else:os.unlink(target)
                raise
        finally:shutil.rmtree(stage,ignore_errors=True)

    def onApplyNominalGeometryButton(self):
        if getattr(self, '_fixed_tool_reference', None) and not self._guard_fixed_tool_replacement('重置名义几何'):
            return
        if not self._guard_runtime_mutation('设置名义几何'):return
        candidate=geometry_config.calibrated(float(self.ui.geometryDzSpin.value),'operator_nominal_unverified')
        metadata={'method':'operator_nominal_geometry_reset','prior_geometry_version':geometry_config.version,
                  'validation_status':'unverified','operator_supplied_nominal_dimension':True}
        try:
            self._commit_calibration_candidate(np.eye(4),None,candidate,metadata,'unverified')
            self.ukf.reset_state();self._reset_physical_memory('nominal_geometry_changed')
            self._analysis_status('名义层间距已保存；X / Y 标定已标记未就绪，请重新完成全位姿标定。')
        except Exception as exc:slicer.util.errorDisplay('名义几何未提交：'+str(exc))

    def _read_measurement_policy(self):
        index=int(self.ui.measurementPolicyCombo.currentIndex) if hasattr(getattr(self,'ui',None),'measurementPolicyCombo') else 0
        self.gpr_measurement_policy='raw_single_v1' if index==0 else 'legacy_mixed_v0'
        self.gpr_boundary_average_frames=1 if index==0 else 20






class module1Logic(ScriptedLoadableModuleLogic):
    def __init__(self):
        ScriptedLoadableModuleLogic.__init__(self)

class module1Test(ScriptedLoadableModuleTest):
    def setUp(self): slicer.mrmlScene.Clear()
    def runTest(self): self.setUp(); self.test_module1()
    def test_module1(self): pass
