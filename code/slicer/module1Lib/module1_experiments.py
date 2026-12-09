"""Shared experiment preparation, model calibration and read-only evaluation."""
import csv
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import joblib
from types import SimpleNamespace
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
try:
    from .module1_learning import EventLearning, P2_FEATURE_ORDER, P2_MEMORY_VERSION, normalize_axis_component_strength
    from .module1_runtime import json_value, recover_attempts
except ImportError:
    from module1_learning import EventLearning, P2_FEATURE_ORDER, P2_MEMORY_VERSION, normalize_axis_component_strength
    from module1_runtime import json_value, recover_attempts


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(json_value(value), ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def _replace_new_model_file(temporary, path):
    # Windows can briefly deny replacement of a just-created reservation while
    # another system process has it open. Keep the exclusive reservation and
    # retry only these sharing/access errors, with a bounded total wait.
    for attempt in range(8):
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            if getattr(error, 'winerror', None) not in (5, 32, 33) or attempt == 7:
                raise
            time.sleep(.05 * (attempt + 1))


def save_new_model(path, bundle):
    """Exclusive publish: calibrated/trained artifacts never replace a source model."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError('Choose a new model filename: ' + str(path))
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix='.tmp')
    os.close(fd)
    try:
        joblib.dump(bundle, temporary)
        # Windows _commit (used by fsync) requires a writable descriptor.
        with open(temporary, 'r+b') as stream: os.fsync(stream.fileno())
        # Reserve destination before replacement to avoid concurrent accidental overwrite.
        exclusive = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(exclusive)
        try: _replace_new_model_file(temporary, path)
        except Exception:
            path.unlink(missing_ok=True)
            raise
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
    return str(path)


def attach_tool_calibration(bundle, path):
    """Restore a legacy bundle's tool digest from ``<model>.tool_calibration.json``.

    A session's world placement may change whenever the rig is re-placed, so the
    model is bound to the base-to-tip tool digest only.  Bundles trained before
    that field existed can carry it in a sidecar file.
    """
    if not isinstance(bundle, dict):
        return bundle
    if str(bundle.get('tool_calibration_version', '') or '').strip():
        return bundle
    sidecar = Path(str(path) + '.tool_calibration.json')
    if not sidecar.is_file():
        return bundle
    try:
        data = json.loads(sidecar.read_text(encoding='utf-8'))
        digest = str(data.get('tool_calibration_version', '') or '').strip()
    except (OSError, ValueError):
        return bundle
    if not digest:
        return bundle
    bundle = dict(bundle)
    bundle['tool_calibration_version'] = digest
    bundle['tool_calibration_source'] = str(sidecar)
    return bundle


class SessionRegistry:
    # REF sessions are development data for the shared acquisition kernel.
    # They never enter FIT, CAL or TEST, and module1 only exposes them through
    # paths('REF'); no current action selects them implicitly.
    ROLES = ('REF', 'FIT', 'DEV', 'SEL', 'CAL', 'TEST')

    def __init__(self, entries):
        self.entries = list(entries)

    @classmethod
    def load(cls, path):
        path = Path(path).resolve()
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        if not rows or not {'role', 'path'}.issubset(rows[0]):
            raise ValueError('Session manifest requires role,path columns')
        entries, seen_id, seen_hash, seen_path = [], {}, {}, set()
        for row in rows:
            role = str(row['role']).strip().upper()
            if role not in cls.ROLES:
                raise ValueError('Unknown role: ' + role)
            source = (path.parent / row['path']).resolve()
            if source in seen_path:
                raise ValueError('A session file appears more than once')
            with source.open(encoding='utf-8-sig', newline='') as stream:
                sessions = {str(r.get('SessionId', '')).strip() for r in csv.DictReader(stream)}
            if len(sessions) != 1 or '' in sessions:
                raise ValueError('Each source CSV must have one nonempty SessionId')
            session = next(iter(sessions)); fingerprint = sha256_file(source)
            if session in seen_id or fingerprint in seen_hash:
                raise ValueError('Duplicate session identity or bytes, including renamed copies: ' + session)
            if row.get('session_id', '').strip() not in ('', session):
                raise ValueError('Manifest SessionId does not match CSV')
            seen_id[session], seen_hash[fingerprint] = role, role
            seen_path.add(source)
            entries.append(dict(role=role, path=str(source), session_id=session, sha256=fingerprint))
        return cls(entries)

    def paths(self, role):
        return [r['path'] for r in self.entries if r['role'] == role]

    def verify_unchanged(self):
        for row in self.entries:
            if sha256_file(row['path']) != row['sha256']:
                raise ValueError('Session changed after manifest validation: ' + row['path'])


def axis_component_strength_digest(config):
    normalized = normalize_axis_component_strength(config)
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def validate_axis_component_strength_bundle(bundle):
    """Check the artifact's redundant prediction interfaces before any use.

    Legacy artifacts without these fields retain identity mean strengths.  A
    changed mean may reuse the parent GP's sigma as a reference, but cannot
    silently inherit independent CAL fitted to another point predictor.
    """
    if not isinstance(bundle, dict):
        raise ValueError('Axis component strength validation requires a model bundle')
    model, protocol = bundle.get('model'), bundle.get('protocol_q_model')
    present = [('bundle', 'axis_component_strength' in bundle,
                bundle.get('axis_component_strength')),
               ('native model', hasattr(model, 'axis_component_strength_'),
                getattr(model, 'axis_component_strength_', None))]
    if protocol is not None:
        present.append(('Protocol-Q model', hasattr(protocol, 'axis_component_strength_'),
                        getattr(protocol, 'axis_component_strength_', None)))
    normalized = [(name, exists, normalize_axis_component_strength(value))
                  for name, exists, value in present]
    config = normalized[0][2]
    if any(value != config for name, exists, value in normalized):
        raise ValueError('Axis component strength differs between bundle, native model and Protocol-Q model')
    is_default = config == normalize_axis_component_strength()
    configured = any(exists for name, exists, value in normalized)
    if not is_default and not all(exists for name, exists, value in normalized):
        raise ValueError('Nondefault axis component strength must be stored in every prediction interface')
    if not is_default and (int(bundle.get('format_version', -1)) != 10
            or bundle.get('model_family') not in ('physical_memory_gpr', 'memory_gpr')
            or not hasattr(model, 'physical_mean_coefficients_')):
        raise ValueError('Axis component strength requires a physical-memory residual model')
    explicit_needs = bundle.get('axis_strength_requires_calibration', False)
    if not isinstance(explicit_needs, bool):
        raise ValueError('Axis strength calibration requirement must be boolean')
    digest = axis_component_strength_digest(config)
    sessions = bundle.get('std_calibration_sessions', [])
    stored_digest = bundle.get('std_calibration_axis_component_strength_digest')
    if sessions and stored_digest is not None and stored_digest != digest:
        raise ValueError('Stored CAL belongs to different axis component strengths')
    if sessions and not is_default and stored_digest != digest:
        raise ValueError('Nondefault axis component strength cannot inherit parent CAL')
    needs = explicit_needs or (not is_default and not sessions)
    if needs and (sessions or not np.array_equal(
            np.asarray(bundle.get('std_calibration_scale', [1.] * 4), dtype=float), np.ones(4))):
        raise ValueError('Changed axis component strength must clear stale CAL before use')
    return dict(config=config, configured=configured, is_default=is_default,
                requires_calibration=bool(needs), strength_digest=digest)


def manual_axis_component_strength_bundle(source_path, physical, gp):
    """Return a new mean-only variant; do not fit, select data, or write files."""
    source_path = str(source_path)
    parent_hash = sha256_file(source_path)
    source = attach_tool_calibration(joblib.load(source_path), source_path)
    return _axis_component_strength_variant(source, source_path, parent_hash, physical, gp)


def _axis_component_strength_variant(source, source_path, parent_hash, physical, gp):
    """Copy a validated loaded parent without rereading its large GP arrays."""
    old = validate_axis_component_strength_bundle(source)
    model = source.get('model')
    if (int(source.get('format_version', -1)) != 10
            or source.get('model_family') not in ('physical_memory_gpr', 'memory_gpr')
            or len(getattr(model, 'estimators_', [])) != 4):
        raise ValueError('Manual component strengths require a complete four-axis format-v10 PMGP model')
    coefficients = np.asarray(getattr(model, 'physical_mean_coefficients_', []), dtype=float)
    if coefficients.shape != (4, 5) or not np.isfinite(coefficients).all():
        raise ValueError('Manual component strengths require finite four-axis physical mean coefficients')
    config = normalize_axis_component_strength(dict(old['config'], physical=physical, gp=gp))
    changed = config != old['config']
    result = dict(source)
    result['model'] = copy.copy(model)
    result['model'].axis_component_strength_ = copy.deepcopy(config)
    protocol = source.get('protocol_q_model')
    if protocol is not None:
        if len(getattr(protocol, 'estimators', [])) != 4:
            raise ValueError('Protocol-Q model lacks four fitted GP estimators')
        result['protocol_q_model'] = copy.copy(protocol)
        result['protocol_q_model'].axis_component_strength_ = copy.deepcopy(config)
    result['axis_component_strength'] = copy.deepcopy(config)
    result['axis_strength_selection_sessions'] = list(source.get('axis_strength_selection_sessions', []))
    result['axis_strength_manual_provenance'] = dict(
        parent_model_path=str(Path(source_path).resolve()), parent_model_sha256=parent_hash,
        previous_config=old['config'], new_config=config, changed=changed,
        source='manual_no_data_selection', DEV_used=False, TEST_used=False,
        training_changed=False, components_refitted=False, std_rescaled=False,
        created_wall_time=time.time())
    if changed:
        stale = {key: copy.deepcopy(value) for key, value in result.items()
                 if key.startswith('std_calibration_')}
        history = list(result.get('axis_strength_calibration_invalidation_history', []))
        history.append(dict(parent_model_sha256=parent_hash,
                            previous_config=old['config'], new_config=config,
                            invalidated_fields=stale, reason='point_predictor_changed',
                            invalidated_wall_time=time.time()))
        result['axis_strength_calibration_invalidation_history'] = history
        for key in stale:
            result.pop(key)
        result['std_calibration_scale'] = [1.] * 4
        result['std_calibration_sessions'] = []
        result['axis_strength_requires_calibration'] = True
        result['uncertainty_status'] = 'parent_gp_reference_needs_independent_CAL_TEST'
        if protocol is not None:
            result['protocol_q_model'].calibration_scale = np.ones(4)
    else:
        result['axis_strength_requires_calibration'] = old['requires_calibration']
    if protocol is not None:
        # Older native CAL artifacts did not update their optional batch
        # adapter.  A newly published manual variant keeps both interfaces in
        # agreement even when the eight point-prediction values are unchanged.
        result['protocol_q_model'].calibration_scale = np.asarray(
            result.get('std_calibration_scale', [1.] * 4), dtype=float).copy()
    validate_axis_component_strength_bundle(result)
    if sha256_file(source_path) != parent_hash:
        raise ValueError('Source model changed while creating manual component-strength variant')
    return result


def learning_for_bundle(bundle):
    strength = validate_axis_component_strength_bundle(bundle)
    api = EventLearning(int(bundle['format_version']))
    api.gpr_model_family = str(bundle.get('model_family', 'gpr'))
    api.gpr_ndi_edge_guard_boundaries=int(bundle.get('ndi_edge_guard',2))
    api.gpr_ndi_max_boundary_jump_mm=float(bundle.get('motion_mismatch_limit_mm',.4))
    api.gpr_training_max_increment=float(bundle.get('training_increment_limit_mm',.5))
    physical = bundle.get('physical_memory') or {}
    api.p2_play_radii_mm = physical.get('play_radii_mm', api.p2_play_radii_mm)
    api.p2_relaxation_s = float(physical.get('relaxation_s', 1.))
    api.p2_ablation = str(physical.get('ablation', 'none'))
    if int(bundle['format_version']) == 10:
        if physical.get('version') != P2_MEMORY_VERSION or getattr(bundle['model'],'memory_version_',None) != P2_MEMORY_VERSION:
            raise ValueError('P2 memory semantics changed; rebuild this model from raw CSV')
        if getattr(bundle['model'],'p2_ablation_','none') != api.p2_ablation:
            raise ValueError('Physical-memory mechanism mask differs from model metadata')
    api.gpr_std_calibration_scale = np.asarray(bundle.get('std_calibration_scale', np.ones(4)), float)
    api.gpr_axis_component_strength = strength['config']
    api.gpr_axis_strength_requires_calibration = strength['requires_calibration']
    if (api.gpr_std_calibration_scale.shape != (4,) or not np.isfinite(api.gpr_std_calibration_scale).all()
            or np.any(api.gpr_std_calibration_scale < 1)):
        raise ValueError('Invalid stored uncertainty scale')
    return api


def _fixed_tool_override(calibration_override, role, data_tool):
    """Validate an explicit operator exception; neither models nor CSVs enable it."""
    if calibration_override is None:
        return None
    if not isinstance(calibration_override, dict):
        raise ValueError('Calibration override must be an explicit configuration dictionary')
    if calibration_override.get('enabled') is False:
        return None
    if calibration_override.get('enabled') is not True:
        raise ValueError('Calibration override requires enabled=True')
    if role not in ('CAL', 'TEST', 'DEV'):
        raise ValueError('Fixed-tool calibration override is restricted to CAL and TEST, or explicit DEV')
    if calibration_override.get('mode') != 'operator_fixed_tool':
        raise ValueError('Unknown calibration override mode')
    required = ('tool_calibration_version', 'reference_sha256', 'reason')
    normalized = {key: str(calibration_override.get(key, '') or '').strip() for key in required}
    if not all(normalized.values()):
        raise ValueError('Fixed-tool override requires actual tool digest, reference SHA256 and reason')
    if not data_tool or data_tool != normalized['tool_calibration_version']:
        raise ValueError('Data tool calibration digest does not match the fixed-tool override reference')
    return dict(normalized, enabled=True, mode='operator_fixed_tool',
                status='operator_override_not_compatibility_validation',
                scope=('DEV_model_to_data_calibration_digests_only' if role == 'DEV'
                       else 'CAL_TEST_model_to_data_calibration_digests_only'),
                physical_validation_performed=False)


def validate_metadata(bundle, metadata, role, calibration_override=None):
    """Validate a held-out role, optionally auditing an explicit CAL/TEST exception.

    The exception only permits use of a frozen historical model with data whose
    actual tool digest matches the operator's fixed reference.  It does not
    establish physical compatibility and does not relabel either model or data.
    """
    forbidden = set(map(str, bundle.get('source_sessions', [])))
    forbidden.update(map(str,bundle.get('selection_sessions',[])))
    forbidden.update(map(str,bundle.get('axis_strength_selection_sessions',[])))
    if role in ('DEV','SEL','TEST'): forbidden.update(map(str, bundle.get('std_calibration_sessions', [])))
    overlap = forbidden.intersection(metadata['session_ids'])
    if overlap: raise ValueError(role + ' reuses a training/calibration SessionId: ' + ','.join(sorted(overlap)))
    source_fields = ['training_sources', 'selection_sources', 'axis_strength_selection_sources']
    if role in ('DEV', 'SEL', 'TEST'):
        source_fields.append('std_calibration_sources')
    source_hash = metadata.get('source_sha256')
    if source_hash and any(str(item.get('sha256', '')) == str(source_hash)
                           for field in source_fields for item in bundle.get(field, [])):
        raise ValueError(role + ' reuses training/calibration/selection source bytes')
    bundle_tool = str(bundle.get('tool_calibration_version', '') or '').strip()
    data_tool = str(metadata.get('tool_calibration_version', '') or '').strip()
    override = _fixed_tool_override(calibration_override, role, data_tool)
    if bundle_tool and data_tool:
        # Only the base-to-tip tool transform binds the model; the world placement
        # (world-to-base) may be re-calibrated whenever the rig is moved.
        digest_differs = bundle_tool != data_tool
        if digest_differs and override is None:
            raise ValueError('Tool calibration digest differs between model and ' + role)
    else:
        digest_differs = str(bundle.get('calibration_version', '')) != str(metadata['calibration_version'])
        if digest_differs and override is None:
            raise ValueError('Calibration digest differs between model and ' + role)
    if condition_key(bundle.get('condition_signature', ())) != condition_key(metadata['condition_signature']):
        raise ValueError('Speed, acceleration or load differ between model and ' + role)
    if str(bundle.get('measurement_policy','legacy_mixed_v0')) != str(metadata.get('measurement_policy','legacy_mixed_v0')):
        raise ValueError('Measurement policy differs between model and '+role)
    if override is not None:
        return dict(override, role=role, digest_check_bypassed=bool(digest_differs),
            model=dict(calibration_version=str(bundle.get('calibration_version', '') or ''),
                       tool_calibration_version=bundle_tool),
            data=dict(calibration_version=str(metadata['calibration_version']),
                      tool_calibration_version=data_tool,
                      session_ids=list(map(str, metadata['session_ids']))))
    return None


def condition_key(values):
    if len(values)!=3:raise ValueError('Condition signature requires speed, acceleration and load')
    speed,acceleration=float(values[0]),float(values[1])
    if not np.isfinite([speed,acceleration]).all() or min(speed,acceleration)<=0:
        raise ValueError('Condition speed and acceleration must be finite positive numbers')
    return (f'{speed:.9g}',f'{acceleration:.9g}',str(values[2]).strip().lower())


def predict_samples(bundle, samples, calibrated=True):
    api = learning_for_bundle(bundle)
    truth = np.asarray([s['target_delta_d'] for s in samples], float)
    means, deviations = [], []
    for sample in samples:
        mean, var = api._predict_multioutput_gp(bundle['model'], bundle['scaler'], sample['features'],
                                               apply_calibration=calibrated)
        if not np.isfinite(mean).all() or not np.isfinite(var).all() or np.any(var < 0):
            raise ValueError('Nonfinite or negative model statistics')
        means.append(mean); deviations.append(np.sqrt(var))
    return truth, np.asarray(means), np.asarray(deviations)


def export_histogram_regressor(estimator):
    """Version-checked numeric export; reject unsupported categorical/internal layouts."""
    required={'value','feature_idx','num_threshold','missing_go_to_left','left','right','is_leaf'}
    nodes,offsets=[],[];offset=0
    predictors=getattr(estimator,'_predictors',None)
    baseline=getattr(estimator,'_baseline_prediction',None)
    if predictors is None or baseline is None:
        raise ValueError('Installed histogram regressor has no supported fitted tree export')
    for stage in predictors:
        if len(stage)!=1:raise ValueError('Only single-output regression trees are supported')
        tree=stage[0].nodes.copy()
        if not required.issubset(set(tree.dtype.names or ())):raise ValueError('Histogram tree field layout changed')
        if 'is_categorical' in tree.dtype.names and np.any(tree['is_categorical']):
            raise ValueError('Categorical histogram tree export is unsupported')
        tree['feature_idx'][tree['is_leaf'].astype(bool)]=0
        nodes.append(tree);offsets.append(offset);offset+=len(tree)
    if not nodes:raise ValueError('No fitted histogram trees')
    return SimpleNamespace(portable_kind_='hist_gradient_boosting_numpy_v1',
        nodes_=np.concatenate(nodes),tree_offsets_=np.asarray(offsets,dtype=np.int64),
        baseline_=float(np.asarray(baseline).reshape(-1)[0]))


def fit_axiswise_hybrid(features,targets,session_ids):
    """Ridge X1 and histogram Y1/X2/Y2; uncertainty from entire-session blocked CV."""
    x,y=np.asarray(features,float),np.asarray(targets,float)
    sessions=np.asarray(session_ids);unique=sorted(set(map(str,sessions)))
    if len(unique)<2:raise ValueError('Hybrid fitting requires at least two independent FIT sessions for blocked CV')
    def estimator(axis):
        return Ridge(alpha=1.) if axis==0 else HistGradientBoostingRegressor(
            max_iter=80,max_leaf_nodes=15,learning_rate=.1,l2_regularization=1.,
            early_stopping=False,random_state=0)
    folds=min(5,len(unique));cv=np.zeros_like(y)
    for fold in range(folds):
        held={session for index,session in enumerate(unique) if index%folds==fold}
        mask=np.asarray([str(s) in held for s in sessions]);train=~mask
        scaler=StandardScaler().fit(x[train]);xt=scaler.transform(x[train]);xv=scaler.transform(x[mask])
        for axis in range(4):
            model=estimator(axis).fit(xt,y[train,axis]);cv[mask,axis]=model.predict(xv)
    native_scaler=StandardScaler().fit(x);scaled=native_scaler.transform(x);exported=[]
    for axis in range(4):
        model=estimator(axis).fit(scaled,y[:,axis])
        if axis==0:
            portable=SimpleNamespace(portable_kind_='ridge_numpy_v1',coef_=model.coef_.copy(),intercept_=float(model.intercept_))
        else:portable=export_histogram_regressor(model)
        # Test the installed-version export against its fitted native predictor before publishing.
        actual=EventLearning._predict_portable_residual_estimator(portable,scaled)
        if not np.allclose(actual,model.predict(scaled),rtol=1e-10,atol=1e-10):
            raise ValueError('Portable estimator export does not match the native predictor')
        exported.append(portable)
    scaler=SimpleNamespace(portable_kind_='standard_scaler_numpy_v1',mean_=native_scaler.mean_.copy(),
                           scale_=native_scaler.scale_.copy(),n_features_in_=x.shape[1])
    model=SimpleNamespace(estimators_=exported,model_family_='axiswise_hybrid_v1',
        predictive_std_=np.maximum(np.sqrt(np.mean((cv-y)**2,axis=0)),1e-6),zero_command_taper_mm_=0.,
        cv_method_='whole_session_blocked',cv_fold_count_=folds)
    return model,scaler


def fit_bundle(paths, family='gpr', max_samples=500, optimize=True, n_restarts=0, options=None):
    fit_started=time.monotonic()
    if family not in ('gpr', 'physical_memory_gpr', 'memory_gpr','axiswise_hybrid_v1'):
        raise ValueError('Unsupported trainable model family')
    version = 9 if family in ('gpr','axiswise_hybrid_v1') else 10
    fingerprints = {str(p): sha256_file(p) for p in paths}
    api = EventLearning(version, gpr_training_family=family, gpr_training_optimize=bool(optimize),
                        gpr_training_n_restarts=int(n_restarts), **(options or {}))
    samples, meta = api._build_gpr_samples_from_csvs(paths)
    if len(samples) < 5: raise ValueError('Not enough valid event samples')
    if int(max_samples) < 5: raise ValueError('Fit budget must be at least five')
    groups = {}
    for sample in samples: groups.setdefault(sample['session_id'], []).append(sample)
    if int(max_samples) < len(groups): raise ValueError('Fit budget is smaller than the number of FIT sessions')
    # Round-robin allocation is exactly bounded and balanced, independent of filesystem order.
    allocations = {k: 0 for k in sorted(groups)}
    budget = min(int(max_samples), len(samples))
    while sum(allocations.values()) < budget:
        for key in allocations:
            if sum(allocations.values()) == budget: break
            if allocations[key] < len(groups[key]): allocations[key] += 1
    fit = []
    for key, count in allocations.items():
        fit.extend(groups[key][int(j)] for j in np.linspace(0, len(groups[key])-1, count, dtype=int))
    features, targets = np.asarray([s['features'] for s in fit]), np.asarray([s['target_delta_d'] for s in fit])
    reversal = np.sum(features[:, 28:32] > .5, axis=0).astype(int)
    if np.any(reversal < 5):
        raise ValueError('FIT subset needs at least five reversals per axis; collect more or raise fit budget')
    if family=='axiswise_hybrid_v1':
        model,scaler=fit_axiswise_hybrid(features,targets,[s['session_id'] for s in fit])
    else:model, scaler = api._fit_multioutput_gpr(features, targets)
    for path, fingerprint in fingerprints.items():
        if sha256_file(path) != fingerprint:
            raise ValueError('FIT source changed while training: ' + path)
    files = [dict(path=str(Path(p).resolve()), sha256=fingerprints[str(p)]) for p in paths]
    return dict(format_version=version, target='direct_command_event_residual', sample_mode='command_event_done',
        data_schema_version=5, feature_order=P2_FEATURE_ORDER if version == 10 else [
            'q_m_i','q_m_im1','q_m_im2','candidate_u_i','u_im1','u_im2','tracking_error_i','reversal_i'],
        model=model, scaler=scaler, model_family=family,
        predictive_std_source='whole_session_blocked_CV_RMSE_constant_per_axis' if family=='axiswise_hybrid_v1' else 'native_gpr_conditional_on_fitted_mean',
        zero_command_taper_mm=0., reversal_sample_counts=reversal.tolist(), min_reversal_samples_per_axis=5,
        training_sample_count_raw=len(samples), training_sample_count_fit=len(fit),
        training_selection='session_balanced_round_robin_v2', training_files=[f['path'] for f in files],
        source_sessions=meta['session_ids'], training_sources=files, condition_signature=list(meta['condition_signature']),
        calibration_version=meta['calibration_version'],
        tool_calibration_version=meta.get('tool_calibration_version', ''),measurement_policy=meta['measurement_policy'],
        std_calibration_scale=[1.,1.,1.,1.], std_calibration_sessions=[],
        physical_memory=None if version == 9 else dict(version=P2_MEMORY_VERSION,
            play_radii_mm=api.p2_play_radii_mm, relaxation_s=api.p2_relaxation_s,
            ablation=api.p2_ablation,
            mean_uncertainty='point_estimate_not_marginalized', initialization='zero_play_gap_per_continuity_segment'),
        training_increment_limit_mm=api.gpr_training_max_increment,
        ndi_edge_guard=api.gpr_ndi_edge_guard_boundaries, motion_mismatch_limit_mm=api.gpr_ndi_max_boundary_jump_mm,
        training_sample_flow=meta['sample_flow'],
        training_environment=dict(numpy=np.__version__, created_wall_time=time.time(), optimizer_enabled=bool(optimize),
                                  optimizer_restarts=int(n_restarts), random_seed=int(api.gpr_training_seed),
                                  fit_wall_seconds=time.monotonic()-fit_started))


def calibrated_bundle(source_path, calibration_paths, calibration_override=None):
    source_hash = sha256_file(source_path)
    calibration_hashes={str(p):sha256_file(p) for p in calibration_paths}
    bundle = attach_tool_calibration(joblib.load(source_path), source_path)
    api = learning_for_bundle(bundle)
    samples, meta = _replay_external_sessions(api,calibration_paths,bundle,'CAL',
                                             calibration_override=calibration_override)
    if not samples: raise ValueError('No valid independent CAL samples')
    truth, mean, std = predict_samples(bundle, samples, calibrated=False)
    scale = np.maximum(np.sqrt(np.mean(((truth-mean)/np.maximum(std,1e-9))**2, axis=0)), 1.)
    result = dict(bundle, std_calibration_scale=scale.tolist(),
        std_calibration_sessions=list(meta['session_ids']),
        std_calibration_sample_flow=meta['sample_flow'], std_calibration_domain='all_valid_completed_finite_windows',
        std_calibration_sources=[dict(path=str(Path(p).resolve()),sha256=calibration_hashes[str(p)]) for p in calibration_paths],
        std_calibration_time=time.strftime('%Y-%m-%d %H:%M:%S'), parent_model_sha256=source_hash,
        std_calibration_override_audit=meta.get('calibration_override_audit', []))
    strength = validate_axis_component_strength_bundle(bundle)
    if strength['configured']:
        result['std_calibration_axis_component_strength_digest'] = strength['strength_digest']
        result['std_calibration_axis_component_strength'] = copy.deepcopy(strength['config'])
        result['axis_strength_requires_calibration'] = False
        result['uncertainty_status'] = 'independent_CAL_frozen_scale_for_current_axis_strengths'
    if bundle.get('protocol_q_model') is not None:
        result['protocol_q_model'] = copy.copy(bundle['protocol_q_model'])
        result['protocol_q_model'].calibration_scale = scale.copy()
    validate_axis_component_strength_bundle(result)
    if sha256_file(source_path) != source_hash: raise ValueError('Source model changed during calibration')
    if any(sha256_file(p)!=digest for p,digest in calibration_hashes.items()):
        raise ValueError('A CAL source changed during uncertainty calibration')
    return result


def prediction_metrics(truth, mean, std):
    error = np.asarray(mean) - np.asarray(truth)
    safe = np.maximum(np.asarray(std), 1e-9)
    nll = .5*((error/safe)**2 + 2*np.log(safe) + np.log(2*np.pi))
    return dict(sample_count=len(error), rmse_all=float(np.sqrt(np.mean(error**2))),
        mae_all=float(np.mean(np.abs(error))), rmse_axis=np.sqrt(np.mean(error**2,axis=0)).tolist(),
        mae_axis=np.mean(np.abs(error),axis=0).tolist(), abs_error_p95_axis=np.quantile(np.abs(error),.95,axis=0).tolist(),
        coverage_1sigma_axis=np.mean(np.abs(error)<=safe,axis=0).tolist(),
        coverage_2sigma_axis=np.mean(np.abs(error)<=2*safe,axis=0).tolist(),
        coverage_196sigma_axis=np.mean(np.abs(error)<=1.96*safe,axis=0).tolist(),
        mean_interval_width_95_axis=np.mean(3.92*safe,axis=0).tolist(), nll_axis=np.mean(nll,axis=0).tolist())


def selected_bundle(model_paths,selection_paths):
    """Select by common independent SEL RMSE, then freeze a new source artifact."""
    candidates=[]
    for path in model_paths:
        bundle=attach_tool_calibration(joblib.load(path),path);api=learning_for_bundle(bundle)
        samples,meta=api._build_gpr_samples_from_csvs(selection_paths,purpose='evaluation')
        validate_metadata(bundle,meta,'SEL')
        candidates.append((str(path),bundle,{(s['session_id'],s['sample_k']):s for s in samples},meta,sha256_file(path)))
    if not candidates:raise ValueError('No model candidates for SEL')
    common=set.intersection(*(set(c[2]) for c in candidates))
    if not common:raise ValueError('No common SEL events')
    metrics=[]
    for path,bundle,samples,meta,digest in candidates:
        truth,mean,std=predict_samples(bundle,[samples[k] for k in sorted(common)],calibrated=False)
        metric=prediction_metrics(truth,mean,std);metric.update(model_path=path,sha256=digest)
        metrics.append(metric)
        if sha256_file(path)!=digest:raise ValueError('Model changed during SEL')
    winner=min(range(len(metrics)),key=lambda i:metrics[i]['rmse_all'])
    source,bundle,_,meta,digest=candidates[winner]
    return dict(bundle,selection_sessions=list(meta['session_ids']),selection_metric='common_SEL_RMSE',
                selection_parent_sha256=digest,selection_candidates=metrics,
                selection_sources=[dict(path=str(Path(p).resolve()),sha256=sha256_file(p)) for p in selection_paths])


def _replay_external_sessions(api, paths, bundle, role, calibration_override=None):
    """Keep placement calibrations separate while validating a frozen tool model."""
    samples, metadata, session_ids, hashes, overrides = [], [], set(), set(), []
    for path in paths:
        digest = sha256_file(path)
        current, meta = api._build_gpr_samples_from_csvs([path], purpose='evaluation')
        meta = dict(meta, source_path=str(Path(path).resolve()), source_sha256=digest)
        audit = validate_metadata(bundle, meta, role, calibration_override=calibration_override)
        if audit is not None:
            overrides.append(dict(audit, source_path=meta['source_path']))
        if session_ids.intersection(meta['session_ids']) or digest in hashes:
            raise ValueError('Duplicate external session identity or bytes in ' + role)
        session_ids.update(meta['session_ids']); hashes.add(digest)
        samples.extend(current); metadata.append(meta)
    if not metadata:
        raise ValueError('Select at least one external session for ' + role)
    merged = dict(metadata[0], session_ids=sorted(session_ids),
                  sample_flow=[flow for m in metadata for flow in m['sample_flow']],
                  per_session_metadata=metadata, calibration_override_audit=overrides)
    return samples, merged


def evaluate_models(model_paths, test_paths, output_directory, calibration_paths=None,
                    bootstrap_replicates=20000, block_lengths=(5, 10, 20),
                    calibration_override=None):
    """Frozen E5 TEST: common events, per-session metrics, clusters and time blocks.

    World-to-base calibration may change across placements, but each source
    must independently match the frozen tool calibration and condition.
    An explicit fixed-tool operator exception can skip only model/data digest
    compatibility, with provenance retained in the report.  No fitting,
    selection, scale calibration or model writes occur here.
    """
    if not model_paths: raise ValueError('Select at least one model')
    if int(bootstrap_replicates)<1 or any(int(b)<1 for b in block_lengths):
        raise ValueError('Invalid frozen TEST bootstrap settings')
    try:
        from .module1_paper_experiments import (session_statistics,
            paired_moving_block_bootstrap, _paired_session_difference)
    except ImportError:
        from module1_paper_experiments import (session_statistics,
            paired_moving_block_bootstrap, _paired_session_difference)
    hashes = {str(p): sha256_file(p) for p in model_paths}
    source_hashes = {str(p): sha256_file(p) for p in test_paths}
    if calibration_paths:
        source_hashes.update({str(p):sha256_file(p) for p in calibration_paths})
    for path in model_paths:
        sidecar=Path(str(path)+'.tool_calibration.json')
        if sidecar.is_file(): source_hashes[str(sidecar)]=sha256_file(sidecar)
    datasets = []
    for path in model_paths:
        bundle = attach_tool_calibration(joblib.load(path), path); api = learning_for_bundle(bundle)
        samples, meta = _replay_external_sessions(api, test_paths, bundle, 'TEST',
                                                 calibration_override=calibration_override)
        key = lambda s: (s['session_id'], s['sample_k'])
        datasets.append((str(path), bundle, {key(s): s for s in samples}, meta))
    common = set.intersection(*(set(d[2]) for d in datasets))
    if not common: raise ValueError('Models have no common valid TEST events')
    keys = sorted(common); base = [datasets[0][2][k] for k in keys]
    truth = np.asarray([s['target_delta_d'] for s in base])
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    report = dict(schema_version=3, common_sample_count=len(keys), models=[],
        analysis='frozen_model_external_session_validation_no_refit',
        bootstrap_replicates=int(bootstrap_replicates), block_lengths=list(block_lengths),
        evaluation_domain='all_valid_completed_finite_windows_no_label_truncation',
        sample_flow=[dict(model_path=p,flow=m['sample_flow']) for p,b,d,m in datasets],
        test_files=[dict(path=str(Path(p).resolve()),sha256=sha256_file(p)) for p in test_paths],
        zero_residual=dict(rmse_axis=np.sqrt(np.mean(truth**2,axis=0)).tolist(),
                           rmse_all=float(np.sqrt(np.mean(truth**2)))),
        uncertainty_note='Observed-label predictive uncertainty; not independent latent-state uncertainty')
    report['calibration_override_audit'] = [dict(audit, model_path=p)
        for p,b,d,m in datasets for audit in m.get('calibration_override_audit', [])]
    # A zero-mean baseline gets a scale from CAL only, never from TEST labels.
    if calibration_paths is None:
        sources=[tuple(r['path'] for r in b.get('std_calibration_sources',[])) for p,b,d,m in datasets]
        calibration_paths=list(sources[0]) if sources and sources[0] and all(s==sources[0] for s in sources) else []
    if calibration_paths:
        source_hashes.update({str(p):sha256_file(p) for p in calibration_paths
                              if str(p) not in source_hashes})
        zapi=learning_for_bundle(datasets[0][1])
        zs,zm=_replay_external_sessions(zapi,calibration_paths,datasets[0][1],'CAL',
                                      calibration_override=calibration_override)
        for p,b,d,m in datasets:
            for meta in zm['per_session_metadata']:
                audit=validate_metadata(b,meta,'CAL',calibration_override=calibration_override)
                if audit is not None:
                    report['calibration_override_audit'].append(dict(audit,
                        model_path=p, source_path=meta['source_path'], use='zero_residual_CAL_scale'))
        if set(zm['session_ids']).intersection(datasets[0][3]['session_ids']):
            raise ValueError('Zero-baseline CAL and TEST overlap')
        if not zs: raise ValueError('No valid zero-baseline CAL events')
        zstd=np.maximum(np.sqrt(np.mean(np.asarray([s['target_delta_d'] for s in zs])**2,axis=0)),1e-9)
        report['zero_residual']=prediction_metrics(truth,np.zeros_like(truth),np.broadcast_to(zstd,truth.shape))
        report['zero_residual'].update(std_source='independent_CAL_zero_mean_RMS',std_axis=zstd.tolist(),calibration_sessions=zm['session_ids'])
    else:
        zstd=None
        report['zero_residual']['uncertainty_unavailable_reason']='No common independent CAL sources supplied'
    report['zero_residual']['session_statistics']=session_statistics(-truth,base,int(bootstrap_replicates))
    prediction_errors=[]
    for number, (path, bundle, dataset, meta) in enumerate(datasets):
        samples = [dataset[k] for k in keys]
        y, mean, std = predict_samples(bundle, samples)
        if not np.allclose(y, truth, atol=1e-12, rtol=0): raise ValueError('Models disagree on common TEST labels')
        metric = prediction_metrics(y, mean, std)
        reversal = np.asarray([np.any(np.asarray(s['features'])[28:32]>.5) if len(s['features'])>=32 else
            np.any(np.asarray(s['du_k'])*np.asarray(s['du_prev'])<0) for s in samples])
        metric['reversal_event_count'] = int(reversal.sum())
        if np.any(reversal): metric['reversal_rmse_axis'] = np.sqrt(np.mean((mean[reversal]-y[reversal])**2,axis=0)).tolist()
        domain=np.asarray([bool(s['fit_domain']) for s in samples])
        dwell=np.asarray([s['planned_settle_s'] for s in samples])
        label_domain=np.asarray([bool(s['current_label_in_domain']) for s in samples])
        command_domain=np.asarray([bool(s['current_command_in_domain']) for s in samples])
        metric['subgroups']={}
        for label,mask in dict(fit_domain=domain,out_of_fit_domain=~domain,reversal=reversal,
                               non_reversal=~reversal,label_magnitude_in_domain=label_domain,
                               label_magnitude_outside_domain=~label_domain,command_in_domain=command_domain,
                               command_outside_domain=~command_domain,
                               dwell_le_1s=dwell<=1.,dwell_gt_1s=dwell>1.).items():
            metric['subgroups'][label]=prediction_metrics(y[mask],mean[mask],std[mask]) if np.any(mask) else {'sample_count':0}
        metric.update(model_path=path,model_sha256=hashes[path], family=bundle.get('model_family','gpr'),
                      feature_version=int(bundle['format_version']),test_session_ids=meta['session_ids'])
        scale=learning_for_bundle(bundle).gpr_std_calibration_scale
        metric['raw_metrics']=prediction_metrics(y,mean,std/scale)
        metric['uncertainty_calibration']=dict(scale_axis=scale.tolist(),
            independent_cal_sessions=bundle.get('std_calibration_sessions',[]),
            independent_cal_sources=bundle.get('std_calibration_sources',[]),
            calibration_override_audit=bundle.get('std_calibration_override_audit', []),
            status='independent_CAL_frozen_scale' if bundle.get('std_calibration_sessions') else
                   'uncalibrated_predictive_intervals_descriptive_only')
        strength = validate_axis_component_strength_bundle(bundle)
        metric['axis_component_strength'] = strength['config']
        metric['axis_strength_requires_calibration'] = strength['requires_calibration']
        if strength['requires_calibration']:
            metric['uncertainty_calibration'].update(
                status='parent_gp_reference_only_needs_independent_CAL',
                std_policy='parent_gp_reference_unscaled',
                interpretation='Coverage and NLL are descriptive parent-GP-reference statistics, not calibrated predictive claims')
            metric['uncertainty_statistics_status'] = 'descriptive_parent_gp_reference_only'
        metric['calibration_override_audit']=meta.get('calibration_override_audit', [])
        metric['per_session']={session:prediction_metrics(y[mask],mean[mask],std[mask])
            for session in sorted({s['session_id'] for s in samples})
            for mask in [np.asarray([s['session_id']==session for s in samples])]}
        metric['session_statistics']=session_statistics(mean-y,samples,int(bootstrap_replicates))
        metric['zero_comparison']=dict(positive_favors='frozen_model',
            session_differences=_paired_session_difference(-y,mean-y,samples,int(bootstrap_replicates)),
            conditional_blocks=[paired_moving_block_bootstrap(-y,mean-y,samples,int(length),
                int(bootstrap_replicates),20261108+int(length)) for length in block_lengths])
        prediction_errors.append(mean-y)
        report['models'].append(metric)
        with (output/f'predictions_{number+1}.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['SourceSession','SampleIndex']+[f'{field}_{a+1}' for field in ('TrueResidual','PredResidual','RawPredStd','PredStd') for a in range(4)]+['FitDomain','FitGuard','CurrentCommandInDomain','CurrentLabelInDomain','PlannedSettle_s','Reversal'])
            raw_std=std/learning_for_bundle(bundle).gpr_std_calibration_scale
            for j,(k,a,b,c,d) in enumerate(zip(keys,y,mean,raw_std,std)):
                s=samples[j]
                writer.writerow([*k,*a,*b,*c,*d,s['fit_domain'],s['fit_guard'],s['current_command_in_domain'],s['current_label_in_domain'],s['planned_settle_s'],int(reversal[j])])
    if zstd is not None:
        with (output/'predictions_zero.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.writer(stream)
            writer.writerow(['SourceSession','SampleIndex']+[f'{field}_{a+1}' for field in ('TrueResidual','PredResidual','RawPredStd','PredStd') for a in range(4)])
            for k,y in zip(keys,truth):writer.writerow([*k,*y,*np.zeros(4),*zstd,*zstd])
    report['paired_model_comparisons']=[]
    for a in range(len(datasets)):
        for b in range(a+1,len(datasets)):
            report['paired_model_comparisons'].append(dict(model_a=datasets[a][0],model_b=datasets[b][0],
                positive_favors='model_b',
                session_differences=_paired_session_difference(prediction_errors[a],prediction_errors[b],base,int(bootstrap_replicates)),
                conditional_blocks=[paired_moving_block_bootstrap(prediction_errors[a],prediction_errors[b],base,
                    int(length),int(bootstrap_replicates),20261108+int(length)) for length in block_lengths]))
    for path, digest in source_hashes.items():
        if sha256_file(path)!=digest: raise ValueError('A TEST, CAL or calibration sidecar source changed during read-only TEST')
    for path, digest in hashes.items():
        if sha256_file(path) != digest: raise ValueError('A source model changed during read-only TEST')
    atomic_json(output/'summary.json',report)
    return report


class ExternalAxisReference:
    """Bounded nearest-time matching, with explicit clock and run identity."""
    def __init__(self, rows, tolerance_s=.02):
        self.tolerance_s=float(tolerance_s)
        if not 0 < self.tolerance_s <= 1: raise ValueError('Invalid synchronization tolerance')
        self.rows=sorted(rows,key=lambda r:float(r['HostMonoTime']))
        self.used=set()
        for row in self.rows:
            values=[float(row[k]) for k in ('HostMonoTime','X1','Y1','X2','Y2')]
            if not np.isfinite(values).all() or not row.get('RunId'):
                raise ValueError('External reference requires finite values and RunId')
            if str(row.get('ClockDomain',''))!='host_monotonic':
                raise ValueError('Reference clock must be mapped to this host monotonic domain')
            if str(row.get('IndependentReference','')) != '1' or str(row.get('ClockSyncValid','')) != '1':
                raise ValueError('Reference rows must explicitly declare independent measurement and valid clock synchronization')

    @classmethod
    def load(cls,path,tolerance_s=.02):
        with open(path,encoding='utf-8-sig',newline='') as stream:
            reader=csv.DictReader(stream)
            required={'RunId','HostMonoTime','X1','Y1','X2','Y2','ClockDomain','IndependentReference','ClockSyncValid'}
            if not required.issubset(set(reader.fieldnames or [])):
                raise ValueError('External-reference CSV is missing required fields')
            return cls(list(reader),tolerance_s)

    def match(self,run_id,host_time):
        if not np.isfinite(host_time): return None
        options=[(abs(float(r['HostMonoTime'])-host_time),(str(r['RunId']),float(r['HostMonoTime'])),r) for r in self.rows
                 if (str(r['RunId']),float(r['HostMonoTime'])) not in self.used and str(r['RunId'])==str(run_id)]
        if not options:return None
        delta,index,row=min(options,key=lambda t:t[0])
        if delta>self.tolerance_s:return None
        self.used.add(index)
        return dict(value=np.asarray([row[k] for k in ('X1','Y1','X2','Y2')],float),
                    time_error_s=delta,reference_time=float(row['HostMonoTime']))


def package_preflight(directory):
    directory=Path(directory)
    required=['module1.py'] + ['module1Lib/'+name for name in (
              'module1_control.py','module1_runtime.py','module1_calibration.py',
              'module1_transactions.py','module1_learning.py','module1_experiments.py',
              'module1_experiment_ui.py','module1_study.py','module1_paper_runtime.py',
              'module1_paper_experiments.py','module1_metrology.py')]
    required += ['Resources/UI/module1.ui','Resources/UI/RegistrationDialog.ui']
    result={'missing_files':[p for p in required if not (directory/p).is_file()],
            'source_hashes':{p:sha256_file(directory/p) for p in required if (directory/p).is_file()},
            'hardware_tested':False,'protocol':'legacy_single_inflight_no_firmware_id'}
    journal=directory/'experiment_data/attempt_events_v2.jsonl'
    result['attempt_recovery']=recover_attempts(journal)
    result['ready_offline']=not result['missing_files']
    return result


def export_attempt_ledger(journal_path,output_path,kind=None):
    """Every persisted start contributes one attempted row, even without an end/result."""
    starts,ends={},{}
    with open(journal_path,encoding='utf-8') as stream:
        for number,line in enumerate(stream,1):
            try:row=json.loads(line)
            except ValueError:continue  # retained and reported by recover_attempts
            run=str(row.get('RunId',''))
            if row.get('Event')=='attempt_start':
                if run in starts:raise ValueError('Duplicate attempt_start for '+run)
                starts[run]=row
            elif row.get('Event')=='attempt_end':ends[run]=row
    fields=['RunId','Group','Attempted','AttemptKind','ExperimentSession','TrialIndex',
            'CalibrationVersion','GprModelVersion','ConfigDigest','TargetId','Repeat',
            'CompletionStatus','DataValidity','FailureReason','IndependentPositionError_mm','IndependentAngleError_deg',
            'StudyVariant','PlannedMethod']
    rows=[]
    for run,start in starts.items():
        attempt_kind=start.get('AttemptKind','feedback');context=start.get('Context') or {};end=ends.get(run,{})
        if kind and attempt_kind!=kind:continue
        rows.append(dict(RunId=run,Group=start.get('Group',attempt_kind),Attempted=1,AttemptKind=attempt_kind,
            ExperimentSession=context.get('experiment_session',''),TrialIndex=context.get('trial_index',''),
            CalibrationVersion=context.get('calibration_version',''),GprModelVersion=context.get('gpr_model_version',''),
            ConfigDigest=start.get('ConfigDigest',context.get('control_profile_digest','')),
            TargetId=context.get('target_id','manual'),Repeat=context.get('trial_index',''),
            CompletionStatus=end.get('CompletionStatus','missing_end'),DataValidity=int(bool(end.get('DataValidity',False))),
            FailureReason=end.get('FailureReason','no durable end record' if not end else ''),
            IndependentPositionError_mm='',IndependentAngleError_deg='',
            StudyVariant=context.get('study_variant',''),PlannedMethod=context.get('planned_method','')))
    output=Path(output_path);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    return dict(attempts=len(rows),ledger_path=str(output),recovery=recover_attempts(journal_path),kind=kind or 'all')


# ---------------------------------------------------------------------------
# Tool-reuse decision and hysteresis report (thesis innovations 2 and 3)
# ---------------------------------------------------------------------------

TOOL_REUSE_THRESHOLDS = {"adopt": 0.01, "adapt": 0.05}


def _tool_digest(elements16, dz_mm):
    """Same digest as module1._gpr_tool_signature (16 X elements + dz, <f8, 16 hex)."""
    import hashlib
    import numpy as np
    import struct
    blob = np.asarray(elements16, dtype="<f8").reshape(16).tobytes()
    blob += struct.pack("<f8", float(dz_mm))
    return hashlib.sha256(blob).hexdigest()[:16]


def _transform_diff(a, b):
    """Translation (mm) and rotation (deg) between two 4x4 matrices."""
    import numpy as np
    a = np.asarray(a, dtype=float).reshape(4, 4)
    b = np.asarray(b, dtype=float).reshape(4, 4)
    trans = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    rot = np.linalg.inv(a[:3, :3]) @ b[:3, :3]
    cosang = float(np.clip((np.trace(rot) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.degrees(np.arccos(cosang)))
    return trans, angle


def check_tool_reuse(current_base_to_tip, sidecar_path, dz_mm=32.0):
    """Three-tier reuse decision for the current tool calibration.

    current_base_to_tip: 4x4 array or path to base_to_tip.json.
    sidecar_path: '<model>.tool_calibration.json' written by
    attach_tool_calibration; may contain the numeric training-time transform.
    """
    import json
    import numpy as np

    if hasattr(current_base_to_tip, 'GetElement'):
        current = np.asarray(
            [[current_base_to_tip.GetElement(r, c) for c in range(4)] for r in range(4)], dtype=float)
    elif not isinstance(current_base_to_tip, np.ndarray):
        with open(str(current_base_to_tip), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("X"), dict) and "matrix" in data["X"]:
            current = np.asarray(data["X"]["matrix"], dtype=float).reshape(4, 4)
        else:
            current = np.asarray(data["matrix"], dtype=float).reshape(4, 4)
    else:
        current = np.asarray(current_base_to_tip, dtype=float).reshape(4, 4)

    sidecar_path = Path(sidecar_path)
    if not sidecar_path.is_file():
        return {"decision": "no_sidecar", "summary": "无旁挂：无法判定，按需重训处理"}
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))

    current_digest = _tool_digest(current.reshape(-1).tolist(), dz_mm)
    stored_digest = sidecar.get("tool_calibration_version")
    result = {"current_digest": current_digest, "stored_digest": stored_digest}

    snapshot = sidecar.get("tool_transform")
    if stored_digest == current_digest:
        result["decision"] = "adopt"
        result["summary"] = "可用：工具变换与训练时一致（摘要一致）"
        return result

    if snapshot is None:
        result["decision"] = "unknown"
        result["summary"] = "摘要不一致且无数值快照：需适配或重训（以适配实验为准）"
        return result

    trans, angle = _transform_diff(np.asarray(snapshot, dtype=float), current)
    result["translation_mm"] = trans
    result["rotation_deg"] = angle
    if trans <= TOOL_REUSE_THRESHOLDS["adopt"] and angle <= TOOL_REUSE_THRESHOLDS["adopt"]:
        result["decision"] = "adapt"
        result["summary"] = f"需适配：差异 {trans:.4f} mm / {angle:.4f}°，偏置适配即可"
    elif trans <= TOOL_REUSE_THRESHOLDS["adapt"] and angle <= TOOL_REUSE_THRESHOLDS["adapt"]:
        result["decision"] = "adapt"
        result["summary"] = f"需适配：差异 {trans:.4f} mm / {angle:.4f}°"
    else:
        result["decision"] = "retrain"
        result["summary"] = f"需重训：差异 {trans:.4f} mm / {angle:.4f}° 超过 0.05 mm 容差"
    return result


def hysteresis_report(csv_path, output_path=None):
    """Estimate per-axis play gaps from reversal events of a session CSV.

    Expected columns: X1, Y1, X2, Y2 (measured) and the commanded increments
    must be derivable from consecutive commanded positions if a commanded
    column family is present; otherwise commanded is taken from measured
    with the boundary flags of the file. Reversals are boundaries where the
    signed commanded increment flips per axis.
    """
    import csv
    import json
    import numpy as np

    csv_path = Path(csv_path)
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    if not rows:
        raise ValueError("CSV 为空")

    axes = ["X1", "Y1", "X2", "Y2"]
    missing = [a for a in axes if a not in rows[0]]
    if missing:
        raise ValueError("缺少列: " + ", ".join(missing))
    qm = np.asarray([[float(r[a]) for a in axes] for r in rows], dtype=float)
    dq = np.diff(qm, axis=0)

    # commanded increment: prefer Cmd* columns, otherwise assume command==realized+residual unknown
    cmd_cols = [c for c in rows[0] if c.lower().startswith("cmd") and any(a in c for a in axes)]
    if cmd_cols and len(cmd_cols) == 4:
        u = np.diff(np.asarray([[float(r[c]) for c in cmd_cols] for r in rows], dtype=float), axis=0)
    else:
        u = dq.copy()
        cmd_cols = None

    report = {"axes": {}, "reversal_counts": {}, "source": str(csv_path)}
    rng = np.random.default_rng(0)
    for j, ax in enumerate(axes):
        uj = u[:, j]
        sign = np.sign(uj)
        reversal = np.abs(np.diff(sign)) > 1e-9
        indices = np.where(reversal)[0] + 1
        if len(indices) == 0:
            report["axes"][ax] = {"play_mm": None, "ci_low": None, "ci_high": None, "n": 0}
            report["reversal_counts"][ax] = 0
            continue
        # play shortfall at the reversal event: |u| - |dq|, clipped at 0
        shortfall = np.clip(np.abs(uj[indices]) - np.abs(dq[indices, j]), 0.0, None)
        mean = float(np.mean(shortfall))
        boot = []
        for _ in range(2000):
            sample = rng.choice(shortfall, size=len(shortfall), replace=True)
            boot.append(float(np.mean(sample)))
        boot = np.sort(boot)
        report["axes"][ax] = {"play_mm": mean, "ci_low": float(boot[50]), "ci_high": float(boot[1949]), "n": len(indices)}
        report["reversal_counts"][ax] = len(indices)
    report["used_command_columns"] = cmd_cols
    if output_path is not None:
        Path(output_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
