"""Fit only eight bounded mean strengths on independent DEV labels.

The frozen GP, physical coefficients, scaler and uncertainty are untouched.
"""
import copy
import csv
import os
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

try:
    from .module1_learning import normalize_axis_component_strength, p2_ablate_features, p2_physical_mean
except ImportError:
    from module1_learning import normalize_axis_component_strength, p2_ablate_features, p2_physical_mean


AXES = ('X1', 'Y1', 'X2', 'Y2')


def _arrays(physical, gp, target, sessions):
    arrays = []
    for name, value in (('physical', physical), ('gp', gp), ('target', target)):
        try:
            array = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(name + ' requires a finite N x 4 numeric array') from error
        if array.ndim != 2 or array.shape[1] != 4 or len(array) == 0 or not np.isfinite(array).all():
            raise ValueError(name + ' requires a nonempty finite N x 4 array')
        arrays.append(array)
    if not (arrays[0].shape == arrays[1].shape == arrays[2].shape):
        raise ValueError('physical, gp and target must have the same N x 4 shape')
    labels = np.asarray(sessions, dtype=object)
    if labels.shape != (len(arrays[0]),):
        raise ValueError('sessions must contain one nonempty SessionId per event')
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError('sessions must contain nonempty string SessionIds')
    labels = np.asarray([label.strip() for label in labels])
    return arrays[0], arrays[1], arrays[2], labels


def _session_weights(sessions):
    unique, counts = np.unique(sessions, return_counts=True)
    weights = np.empty(len(sessions), dtype=float)
    for session, count in zip(unique, counts):
        weights[sessions == session] = 1. / (len(unique) * count)
    return weights


def _bounded_two_column(physical, gp, target, weights):
    """Exact convex box-LS via an interior minimizer and four closed edges.

    Rank-deficient ties choose the minimizer closest to (1, 1), then a stable
    lexicographic order. This retains unused component strengths at one.
    """
    scale = max(float(np.max(np.abs(physical))), float(np.max(np.abs(gp))),
                float(np.max(np.abs(target))))
    if scale == 0.:
        return np.ones(2), dict(rank=0, candidate_count=1, active_bounds=['physical=1', 'gp=1'],
            rank_deficient=True, singular_values=[0., 0.], condition_number=None)
    matrix = np.column_stack((physical / scale, gp / scale))
    response = target / scale
    weighted = matrix * np.sqrt(weights)[:, None]
    weighted_response = response * np.sqrt(weights)
    # Solving around the identity yields the nearest identity least-squares
    # minimizer even for a singular matrix, rather than the minimum-norm one.
    offset, unused, rank, singular = np.linalg.lstsq(
        weighted, weighted_response - weighted @ np.ones(2), rcond=None)
    candidates = []
    interior = np.ones(2) + offset
    if np.all(interior >= -1e-12) and np.all(interior <= 1. + 1e-12):
        candidates.append(np.clip(interior, 0., 1.))
    for fixed_axis in (0, 1):
        free_axis = 1 - fixed_axis
        column = weighted[:, free_axis]
        denominator = float(column @ column)
        for bound in (0., 1.):
            remaining = weighted_response - bound * weighted[:, fixed_axis]
            free = 1. if denominator == 0. else float(column @ remaining) / denominator
            point = np.empty(2)
            point[fixed_axis], point[free_axis] = bound, np.clip(free, 0., 1.)
            candidates.append(point)
    # Corners also make the candidate contract explicit for degenerate edges.
    candidates.extend(np.asarray([a, b]) for a in (0., 1.) for b in (0., 1.))
    objectives = np.asarray([np.sum((weighted @ point - weighted_response) ** 2)
                             for point in candidates])
    minimum = float(objectives.min())
    tolerance = 32 * np.finfo(float).eps * max(
        float(weighted_response @ weighted_response), float(np.sum(weighted ** 2)), 1e-300)
    tied = [i for i, objective in enumerate(objectives) if objective <= minimum + tolerance]
    winner = min(tied, key=lambda i: (float(np.sum((candidates[i] - 1.) ** 2)),
                                      float(candidates[i][0]), float(candidates[i][1])))
    result = candidates[winner]
    active = [('physical' if axis == 0 else 'gp') + ('=0' if value == 0. else '=1')
              for axis, value in enumerate(result) if value in (0., 1.)]
    return result, dict(rank=int(rank), candidate_count=len(candidates), active_bounds=active,
        rank_deficient=bool(rank < 2), singular_values=singular.tolist(),
        condition_number=float(singular[0] / singular[-1]) if rank == 2 else None)


def _fit_weights(physical, gp, target, sessions):
    weights = _session_weights(sessions)
    parameters, diagnostics = [], []
    for axis in range(4):
        result, diagnostic = _bounded_two_column(physical[:, axis], gp[:, axis],
                                                target[:, axis], weights)
        parameters.append(result)
        diagnostics.append(dict(axis=AXES[axis], **diagnostic))
    parameters = np.asarray(parameters)
    config = normalize_axis_component_strength(dict(normalize_axis_component_strength(),
        physical=parameters[:, 0].tolist(), gp=parameters[:, 1].tolist()))
    return config, diagnostics


def _mean(physical, gp, config):
    return physical * np.asarray(config['physical']) + gp * np.asarray(config['gp'])


def _metrics(target, prediction, sessions):
    error = prediction - target
    squared = error ** 2
    if not np.isfinite(squared).all():
        raise ValueError('Prediction errors overflow; input magnitudes are unsupported')
    weights = _session_weights(sessions)
    balanced_mse = np.sum(squared * weights[:, None], axis=0)
    return dict(sample_count=len(target), session_count=len(set(sessions)),
        pooled_rmse_all=float(np.sqrt(np.mean(squared))),
        pooled_rmse_axis=np.sqrt(np.mean(squared, axis=0)).tolist(),
        session_balanced_rmse_all=float(np.sqrt(np.mean(balanced_mse))),
        session_balanced_rmse_axis=np.sqrt(balanced_mse).tolist(),
        session_balanced_mse_axis=balanced_mse.tolist(),
        per_session=[dict(session_id=str(session), sample_count=int(np.sum(sessions == session)),
            rmse_all=float(np.sqrt(np.mean(squared[sessions == session]))),
            rmse_axis=np.sqrt(np.mean(squared[sessions == session], axis=0)).tolist())
            for session in sorted(set(sessions))])


def solve_axis_component_strength(physical, gp, target, sessions):
    """Return ``(normalized_config, report)`` for a global four-axis box LS.

    Each session contributes total weight 1/K; consecutive events are never
    split randomly. LOSO metrics are development diagnostics, not TEST results.
    """
    physical, gp, target, sessions = _arrays(physical, gp, target, sessions)
    config, diagnostics = _fit_weights(physical, gp, target, sessions)
    identity = normalize_axis_component_strength()
    report = dict(version='independent_DEV_axis_strength_v1', axis_order=list(AXES),
        objective='equal_session_mean_squared_error_per_axis',
        constraints='0 <= physical_alpha_j, gp_beta_j <= 1',
        tie_break='nearest_identity_then_lexicographic',
        coefficient_semantics='absolute_weights_of_original_frozen_components',
        no_intercept=True, GP_refit=False, physical_coeff_refit=False,
        selected_config=copy.deepcopy(config), solver_diagnostics=diagnostics,
        DEV_full_refit=dict(
            selected=_metrics(target, _mean(physical, gp, config), sessions),
            zero=_metrics(target, np.zeros_like(target), sessions),
            original_all_one=_metrics(target, _mean(physical, gp, identity), sessions)))
    unique = sorted(set(sessions))
    if len(unique) >= 2:
        out_of_fold, folds = np.empty_like(target), []
        for session in unique:
            held = sessions == session
            fold_config, fold_diagnostic = _fit_weights(physical[~held], gp[~held], target[~held], sessions[~held])
            out_of_fold[held] = _mean(physical[held], gp[held], fold_config)
            folds.append(dict(held_out_session=str(session), training_sessions=[str(s) for s in unique if s != session],
                selected_config=fold_config, solver_diagnostics=fold_diagnostic,
                held_out_metrics=_metrics(target[held], out_of_fold[held], sessions[held])))
        all_parameters = np.asarray([fold['selected_config']['physical'] + fold['selected_config']['gp']
                                     for fold in folds])
        report['DEV_LOSO'] = dict(status='available', description='entire_session_held_out_development_diagnostic',
            selected=_metrics(target, out_of_fold, sessions),
            zero=copy.deepcopy(report['DEV_full_refit']['zero']),
            original_all_one=copy.deepcopy(report['DEV_full_refit']['original_all_one']),
            folds=folds, coefficient_stability=dict(order=['alpha_' + axis for axis in AXES] + ['beta_' + axis for axis in AXES],
                minimum=all_parameters.min(axis=0).tolist(), maximum=all_parameters.max(axis=0).tolist(),
                mean=all_parameters.mean(axis=0).tolist(), std=all_parameters.std(axis=0).tolist()))
    else:
        report['DEV_LOSO'] = dict(status='not_available', reason='at_least_two_independent_DEV_sessions_required')
    return config, report


def _path_list(paths, label, allow_empty=False):
    if isinstance(paths, (str, bytes, os.PathLike)):
        raise ValueError(label + ' must be a collection of CSV paths')
    try:
        result = [str(Path(path).resolve()) for path in paths]
    except (TypeError, ValueError) as error:
        raise ValueError(label + ' must be a collection of CSV paths') from error
    if not result and not allow_empty:
        raise ValueError('Select at least one independent ' + label + ' CSV')
    if len(set(os.path.normcase(path) for path in result)) != len(result):
        raise ValueError('Duplicate ' + label + ' paths')
    return result


def _csv_identity(path, sha256_file, development=False):
    digest = sha256_file(path)
    with open(path, encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    sessions = {str(row.get('SessionId', '') or '').strip() for row in rows}
    if not rows or len(sessions) != 1 or '' in sessions:
        raise ValueError('Each CSV requires one nonempty SessionId: ' + path)
    if development and any(str(row.get('SchemaVersion', '')).strip() != '5' or
                           row.get('SampleMode') != 'command_event_done' for row in rows):
        raise ValueError('DEV requires original schema-v5 command-event CSV, not a clean event table: ' + path)
    if sha256_file(path) != digest:
        raise ValueError('CSV changed during identity validation: ' + path)
    return dict(path=path, sha256=digest, session_id=next(iter(sessions)))


def _lineage_identities(bundle):
    """Include cleared CAL and earlier DEV retained in nested audit history."""
    sessions, hashes, paths = set(), set(), set()
    def walk(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == 'session_id' and isinstance(item, str) and item.strip():
                    sessions.add(item.strip())
                if key.endswith('_sessions') and isinstance(item, (list, tuple, set)):
                    sessions.update(str(entry).strip() for entry in item if str(entry).strip())
                if (key == 'sha256' or key.endswith('_sha256')) and isinstance(item, str) and item:
                    hashes.add(item)
                if key == 'path' and isinstance(item, str) and item:
                    paths.add(os.path.normcase(str(Path(item).resolve())))
                if key in ('training_files', 'selection_files') and isinstance(item, (list, tuple)):
                    paths.update(os.path.normcase(str(Path(path).resolve())) for path in item if isinstance(path, str))
                if isinstance(item, (dict, list, tuple)):
                    walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, (dict, list, tuple)):
                    walk(item)
    # Do not traverse estimator objects, prediction arrays or arbitrary pickle state.
    walk({key: value for key, value in bundle.items() if key not in ('model', 'scaler', 'protocol_q_model')})
    return sessions, hashes, paths


def _frozen_components(bundle, features, api, batch_size=256):
    """Mean-only batched native extraction, including already weighted parents.

    GP sigma is not requested: computing it would allocate unnecessary large
    triangular solves for full 4,838-event exact-GP models.
    """
    model = bundle['model']
    x = p2_ablate_features(np.asarray(features, dtype=float), getattr(model, 'p2_ablation_', 'none'))
    physical = p2_physical_mean(x, model.physical_mean_coefficients_, model.play_radii_mm_,
                                model.relaxation_s_, getattr(model, 'p2_ablation_', 'none'))
    gp = np.empty((len(x), 4))
    axis_scalers = getattr(model, 'axis_scalers_', None)
    if axis_scalers is not None and len(axis_scalers) != 4:
        raise ValueError('Native per-axis scaler count differs from four GP estimators')
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        current = x[start:stop]
        scaled = None if axis_scalers is not None else api._transform_residual_model_features(bundle['scaler'], current)
        for axis, estimator in enumerate(model.estimators_):
            axis_features = scaled if axis_scalers is None else axis_scalers[axis].transform(current)
            gp[start:stop, axis] = np.asarray(estimator.predict(axis_features), dtype=float).reshape(-1)
    if physical.shape != gp.shape or not np.isfinite(physical).all() or not np.isfinite(gp).all():
        raise ValueError('Frozen model components must be finite N x 4 predictions')
    return physical, gp


def auto_axis_component_strength_bundle(source_path, development_paths, protected_test_paths=(), calibration_override=None,
                                       protected_test_sources=()):
    """Create an unsaved DEV-selected variant while preserving parent and TEST.

    Caller must supply every protected TEST CSV (normally from its role
    manifest). Exact paths, SHA256 bytes and SessionIds are all protected.
    """
    try:
        from . import module1_experiments as experiments
    except ImportError:
        import module1_experiments as experiments
    started = time.time()
    source_path = str(Path(source_path).resolve())
    parent_hash = experiments.sha256_file(source_path)
    source = experiments.attach_tool_calibration(experiments.joblib.load(source_path), source_path)
    old = experiments.validate_axis_component_strength_bundle(source)
    model = source.get('model')
    if (int(source.get('format_version', -1)) != 10 or source.get('model_family') not in ('physical_memory_gpr', 'memory_gpr')
            or len(getattr(model, 'estimators_', [])) != 4):
        raise ValueError('Automatic strengths require a complete four-axis format-v10 PMGP model')
    coefficients = np.asarray(getattr(model, 'physical_mean_coefficients_', []), dtype=float)
    if coefficients.shape != (4, 5) or not np.isfinite(coefficients).all():
        raise ValueError('Automatic strengths require finite frozen four-axis physical coefficients')
    dev_paths = _path_list(development_paths, 'DEV')
    test_paths = _path_list(protected_test_paths, 'protected TEST', allow_empty=True)
    dev = [_csv_identity(path, experiments.sha256_file, development=True) for path in dev_paths]
    protected = [_csv_identity(path, experiments.sha256_file) for path in test_paths]
    if isinstance(protected_test_sources, (str, bytes, dict)):
        raise ValueError('Protected TEST sources require a collection of identity records')
    for record in protected_test_sources:
        if not isinstance(record, dict):
            raise ValueError('Each protected TEST source requires path, sha256 and session_id')
        session = str(record.get('session_id', '') or '').strip()
        digest = str(record.get('sha256', '') or '').strip().lower()
        path = str(record.get('path', '') or '').strip()
        if not session or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError('Protected TEST source requires nonempty SessionId and valid SHA256')
        protected.append(dict(path=str(Path(path).resolve()) if path else '', sha256=digest,
                              session_id=session, identity_record_only=True))
    if not protected:
        raise ValueError('Automatic DEV fitting requires an explicit protected TEST identity list')
    forbidden_sessions, forbidden_hashes, forbidden_paths = _lineage_identities(source)
    for item in protected:
        forbidden_sessions.add(item['session_id'])
        forbidden_hashes.add(item['sha256'])
        if item['path']:
            forbidden_paths.add(os.path.normcase(item['path']))
    seen_sessions, seen_hashes = set(), set()
    for item in dev:
        if (item['session_id'] in forbidden_sessions or item['sha256'] in forbidden_hashes or
                os.path.normcase(item['path']) in forbidden_paths):
            raise ValueError('DEV overlaps parent FIT/SEL/CAL/previous selection or protected TEST: ' + item['path'])
        if item['session_id'] in seen_sessions or item['sha256'] in seen_hashes:
            raise ValueError('Duplicate DEV SessionId or SHA256, including renamed copies: ' + item['path'])
        seen_sessions.add(item['session_id'])
        seen_hashes.add(item['sha256'])
    api = experiments.learning_for_bundle(source)
    samples, metadata = experiments._replay_external_sessions(api, dev_paths, source, 'DEV', calibration_override=calibration_override)
    if not samples:
        raise ValueError('No valid independent DEV samples')
    sample_sessions = {str(sample['session_id']) for sample in samples}
    if sample_sessions != seen_sessions or set(map(str, metadata['session_ids'])) != seen_sessions:
        raise ValueError('Every DEV source must supply valid replayed events with the same SessionId')
    with threadpool_limits(limits=2):
        physical, gp = _frozen_components(source, [sample['features'] for sample in samples], api, batch_size=256)
    target = np.asarray([sample['target_delta_d'] for sample in samples], dtype=float)
    sessions = [str(sample['session_id']) for sample in samples]
    config, report = solve_axis_component_strength(physical, gp, target, sessions)
    report['DEV_full_refit']['current_parent'] = _metrics(target, _mean(physical, gp, old['config']), np.asarray(sessions))
    report['current_parent_config'] = copy.deepcopy(old['config'])
    report['data_role'] = 'DEV'
    report['TEST_used'] = False
    report['component_prediction'] = dict(batch_size=256, thread_limit=2,
                                           return_std=False, component_source='frozen_native_GP_and_physical_mean')
    result = experiments._axis_component_strength_variant(source, source_path, parent_hash,
                                                          config['physical'], config['gp'])
    # The helper only constructs the artifact. Its manual label must not imply
    # the eight supervised strengths were selected without development labels.
    construction = result.pop('axis_strength_manual_provenance')
    construction.update(source='automatic_DEV_internal_artifact_construction', DEV_used=True)
    history = list(result.get('axis_strength_artifact_construction_history', []))
    history.append(construction)
    result['axis_strength_artifact_construction_history'] = history
    result['axis_strength_selection_sessions'] = list(source.get('axis_strength_selection_sessions', [])) + sorted(seen_sessions)
    result['axis_strength_selection_sources'] = list(source.get('axis_strength_selection_sources', [])) + copy.deepcopy(dev)
    result['axis_strength_auto_report'] = report
    provenance = dict(parent_model_path=source_path, parent_model_sha256=parent_hash,
        previous_config=old['config'], new_config=config, DEV_used=True, TEST_used=False,
        axis_strength_fit_on_DEV=True, GP_refit=False, physical_coeff_refit=False, scaler_refit=False,
        training_changed=False, components_refitted=False, std_rescaled=False,
        source='independent_DEV_equal_session_box_LS', development_sources=copy.deepcopy(dev),
        protected_test_sources=copy.deepcopy(protected), calibration_override_audit=metadata.get('calibration_override_audit', []),
        sample_flow=metadata.get('sample_flow', []), created_wall_time=started, elapsed_seconds=time.time() - started)
    prior = list(result.get('axis_strength_auto_history', []))
    if source.get('axis_strength_auto_provenance'):
        prior.append(copy.deepcopy(source['axis_strength_auto_provenance']))
    result['axis_strength_auto_history'] = prior
    result['axis_strength_auto_provenance'] = provenance
    experiments.validate_axis_component_strength_bundle(result)
    if experiments.sha256_file(source_path) != parent_hash:
        raise ValueError('Parent model changed during independent DEV fitting')
    for item in dev + protected:
        if item.get('identity_record_only'):
            continue
        if experiments.sha256_file(item['path']) != item['sha256']:
            raise ValueError('A DEV or protected TEST source changed during fitting: ' + item['path'])
    return result
