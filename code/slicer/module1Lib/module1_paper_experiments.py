"""Portable, read-only E2/E3/E5/E6 analysis for schema-v5 event CSVs.

The paper profile refits every GP from a fixed kernel initial value (no warm
starts/restarts), fitting its scaler and physical mean on that subset only.
CAL only scales GP standard deviations; TEST never selects parameters.  The
fast profile is a software smoke check and must not be cited as paper results.
No Slicer, serial port, tracking hardware, or pre-existing pickle is opened.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import uuid
import joblib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

try:
    from .module1_learning import EventLearning, p2_fit_physical_mean, p2_physical_mean, normalize_axis_component_strength
    from .module1_gp_exact import LowMemoryGaussianProcessRegressor
except ImportError:
    from module1_learning import EventLearning, p2_fit_physical_mean, p2_physical_mean, normalize_axis_component_strength
    from module1_gp_exact import LowMemoryGaussianProcessRegressor


INPUT_BLOCKS = {
    'no_direction': tuple(range(32, 36)), 'no_travel': tuple(range(36, 40)),
    'no_rate': tuple(range(48, 52)), 'no_idle': tuple(range(52, 56)),
    'no_maturity': (56,), 'no_settle': (57,), 'no_move': (58,), 'no_age': (59,),
    'full_no_stop': tuple(range(40, 48)),
    'full_no_dwell': tuple(range(52, 56)) + (57, 59),
}
VARIANTS = ('complete', 'no_physical_mean', 'mean_no_stop', 'mean_no_dwell') + tuple(INPUT_BLOCKS)
GP_LOW_MEMORY_THRESHOLD = 1000


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _json(path, value):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(type(obj).__name__)
    target = Path(path)
    temporary = target.with_suffix(target.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert,
                                    allow_nan=False), encoding='utf-8')
    temporary.replace(target)


def _csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _new_run(output_dir, prefix='paper_suite'):
    parent = Path(output_dir).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    directory = parent / (prefix + '_' + stamp + '_' + uuid.uuid4().hex[:8])
    directory.mkdir(exist_ok=False)
    return directory


def _environment():
    return dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                scikit_learn=sklearn.__version__, suite_source_sha256=_sha256(__file__),
                gp_exact_source_sha256=_sha256(Path(__file__).with_name('module1_gp_exact.py')),
                learning_source_sha256=_sha256(Path(__file__).with_name('module1_learning.py')))


def read_manifest(manifest_path):
    """Preserve optional E2 block/cost metadata and enforce disjoint identities."""
    manifest = Path(manifest_path).resolve()
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'role', 'path'}.issubset(reader.fieldnames or ()):
            raise ValueError('Manifest requires role,path columns')
        rows = list(reader)
    seen_paths, seen_sessions, seen_hashes, entries = set(), set(), set(), []
    for row in rows:
        role = str(row['role']).strip().upper()
        if role not in ('REF', 'FIT', 'SEL', 'CAL', 'TEST'):
            raise ValueError('Unknown session role: ' + role)
        source = (manifest.parent / row['path']).resolve()
        with source.open(encoding='utf-8-sig', newline='') as stream:
            sessions = {r.get('SessionId', '').strip() for r in csv.DictReader(stream)}
        if len(sessions) != 1 or '' in sessions:
            raise ValueError('Each CSV must contain one nonempty SessionId')
        session = next(iter(sessions))
        fingerprint = _sha256(source)
        if source in seen_paths or session in seen_sessions or fingerprint in seen_hashes:
            raise ValueError('Duplicate session/path/bytes across manifest roles: ' + session)
        if row.get('session_id', '').strip() not in ('', session):
            raise ValueError('Manifest session_id differs from CSV')
        seen_paths.add(source)
        seen_sessions.add(session)
        seen_hashes.add(fingerprint)
        entries.append(dict(row, role=role, path=str(source), session_id=session, sha256=fingerprint))
    if not entries:
        raise ValueError('Manifest is empty')
    return entries


@dataclass(frozen=True)
class ModelSpec:
    family: str = 'gp'
    feature_width: int = 60
    variant: str = 'complete'
    radii: tuple = (0.025, 0.1)
    tau_s: float = 1.0
    seed: int = 0

    def validate(self):
        if self.family not in ('gp', 'physical_only', 'zero', 'ridge', 'rf', 'histgbr', 'mlp'):
            raise ValueError('Unknown model family')
        if self.feature_width not in (32, 60) or self.variant not in VARIANTS:
            raise ValueError('Unknown feature width or ablation')
        radii = np.asarray(self.radii, float)
        if radii.shape != (2,) or not np.isfinite(radii).all() or not 0 < radii[0] <= radii[1]:
            raise ValueError('Radii must be positive ordered values')
        if not np.isfinite(self.tau_s) or self.tau_s <= 0:
            raise ValueError('Relaxation scale must be finite and positive')
        if self.feature_width == 32 and self.variant != 'complete':
            raise ValueError('Physical-memory controls require 60 features')


def project_features(features, variant='complete', feature_width=60):
    """Mean-only removals retain all GP inputs; full removals mask both paths."""
    if variant not in VARIANTS:
        raise ValueError('Unknown ablation: ' + variant)
    x = np.asarray(features, float)
    if x.ndim != 2 or x.shape[1] != 60 or not np.isfinite(x).all():
        raise ValueError('Expected finite N x 60 causal features')
    x = x.copy()
    if variant in INPUT_BLOCKS:
        x[:, INPUT_BLOCKS[variant]] = 0.
    if feature_width not in (32, 60):
        raise ValueError('Expected feature width 32 or 60')
    return x[:, :feature_width]


def _mean_ablation(variant):
    if variant in ('mean_no_stop', 'full_no_stop'):
        return 'no_stop'
    if variant in ('mean_no_dwell', 'full_no_dwell'):
        return 'no_dwell'
    return 'none'


def build_dataset(entries, role, radii=(0.025, 0.1), tau_s=1.):
    """Replay each session independently, allowing different external placements.

    FIT compatibility is checked later; TEST/CAL groups retain their condition
    metadata and never get silently combined with an incompatible model.
    Segment IDs are read explicitly because old sample dictionaries omit them.
    """
    samples, metadata = [], []
    for entry in entries:
        if entry['role'] != role:
            continue
        learner = EventLearning(10, p2_play_radii_mm=list(radii), p2_relaxation_s=float(tau_s))
        current, meta = learner._build_gpr_samples_from_csvs(
            [entry['path']], purpose='fit' if role == 'FIT' else 'evaluation')
        with Path(entry['path']).open(encoding='utf-8-sig', newline='') as stream:
            boundaries = {int(r['BoundaryIndex']): r for r in csv.DictReader(stream)}
        for sample in current:
            row = boundaries[sample['sample_k']]
            sample = dict(sample, segment_id=str(row.get('SegmentId', '0') or '0'))
            samples.append(sample)
        metadata.append(meta)
    # Stable manifest order followed by chronological boundary order is deliberate.
    return dict(samples=samples, features=np.asarray([s['features'] for s in samples], float).reshape(-1, 60),
                targets=np.asarray([s['target_delta_d'] for s in samples], float).reshape(-1, 4),
                metadata=metadata, radii=list(radii), tau_s=float(tau_s))


def _signature(meta):
    return (tuple(meta['condition_signature']), meta['measurement_policy'],
            meta.get('tool_calibration_version') or meta['calibration_version'])


def _check_compatible(fit, other):
    signatures = {_signature(m) for m in fit['metadata']}
    if len(signatures) != 1:
        raise ValueError('FIT sessions have incompatible conditions or calibration')
    if any(_signature(m) not in signatures for m in other['metadata']):
        raise ValueError('CAL/TEST condition, measurement policy or calibration differs from FIT')


def budget_indices(n_total, budget):
    budget = int(budget)
    if budget < 1 or n_total < 1:
        raise ValueError('Budget and sample count must be positive')
    return np.linspace(0, n_total - 1, min(n_total, budget), dtype=int)


def continuous_runs(samples):
    """Runs end at session/segment changes and every missing boundary key."""
    if not samples:
        return []
    starts = [0]
    for i in range(1, len(samples)):
        previous, current = samples[i - 1], samples[i]
        if (current['session_id'] != previous['session_id'] or
                current.get('segment_id', '0') != previous.get('segment_id', '0') or
                int(current['sample_k']) != int(previous['sample_k']) + 1):
            starts.append(i)
    starts.append(len(samples))
    return [np.arange(a, b, dtype=int) for a, b in zip(starts[:-1], starts[1:])]


def misalign_within_runs(features, samples):
    x = np.asarray(features, float)
    if len(x) != len(samples):
        raise ValueError('Features and event keys differ in length')
    shifted = x.copy()
    for run in continuous_runs(samples):
        shifted[run[1:]] = x[run[:-1]]
    return shifted


class _BudgetReached(Exception):
    pass


def capped_optimizer(maxfun, records):
    """Enforce a true objective-call cap (SciPy maxfun alone can overshoot)."""
    limit = int(maxfun)
    if limit < 1:
        raise ValueError('maxfun must be positive')

    def optimize(objective, initial_theta, bounds):
        state = dict(evaluations=0, best_theta=np.asarray(initial_theta).copy(), best_value=float('inf'))

        def evaluate(theta):
            if state['evaluations'] >= limit:
                raise _BudgetReached()
            value, gradient = objective(theta)
            state['evaluations'] += 1
            if np.isfinite(value) and value < state['best_value']:
                state['best_value'], state['best_theta'] = float(value), np.asarray(theta).copy()
            return value, gradient
        try:
            result = minimize(evaluate, initial_theta, bounds=bounds, method='L-BFGS-B', jac=True,
                              options={'maxfun': limit, 'maxiter': limit, 'ftol': 1e-9})
            status = str(result.message)
        except _BudgetReached:
            status = 'strict_function_evaluation_cap'
        if not np.isfinite(state['best_value']):
            raise ValueError('GP optimizer did not find a finite objective')
        records.append(dict(evaluations=state['evaluations'], status=status,
                            negative_log_marginal_likelihood=state['best_value']))
        return state['best_theta'], state['best_value']
    return optimize


class ProtocolQModel:
    """A newly fitted in-memory model. No files are deserialized by this module."""

    def __init__(self, spec, maxfun=60, profile='paper'):
        spec.validate()
        self.spec, self.maxfun, self.profile = spec, int(maxfun), profile
        self.coefficients, self.scaler, self.estimators = None, None, []
        self.optimizer_records = []
        self.calibration_scale = np.ones(4)
        self.axis_component_strength_ = normalize_axis_component_strength()
        self.gp_backend = None

    def _mean(self, x):
        if self.coefficients is None:
            return np.zeros((len(x), 4))
        return p2_physical_mean(x, self.coefficients, radii=self.spec.radii,
                                relaxation_s=self.spec.tau_s, ablation=_mean_ablation(self.spec.variant))

    def fit(self, features, targets):
        self.coefficients, self.scaler, self.estimators = None, None, []
        self.optimizer_records = []
        self.calibration_scale = np.ones(4)
        self.axis_component_strength_ = normalize_axis_component_strength()
        self.gp_backend = None
        x = project_features(features, self.spec.variant, self.spec.feature_width)
        y = np.asarray(targets, float)
        if y.shape != (len(x), 4) or len(x) < 5 or not np.isfinite(y).all():
            raise ValueError('Training requires at least 5 finite four-axis targets')
        family = self.spec.family
        use_mean = (self.spec.feature_width == 60 and family in ('gp', 'physical_only') and
                    self.spec.variant != 'no_physical_mean')
        if use_mean:
            self.coefficients = p2_fit_physical_mean(x, y, radii=self.spec.radii,
                relaxation_s=self.spec.tau_s, ablation=_mean_ablation(self.spec.variant))
        residual = y - self._mean(x)
        if family in ('physical_only', 'zero'):
            return self
        self.scaler = StandardScaler().fit(x)
        scaled = self.scaler.transform(x)
        for axis in range(4):
            if family == 'gp':
                kernel = (ConstantKernel(1., (1e-3, 1e3)) *
                          Matern(np.ones(x.shape[1]), (1e-2, 1e2), nu=1.5) +
                          WhiteKernel(1e-3, (1e-10, 10.)))
                low_memory = len(scaled) > GP_LOW_MEMORY_THRESHOLD
                estimator_type = LowMemoryGaussianProcessRegressor if low_memory else GaussianProcessRegressor
                self.gp_backend = 'exact_low_memory_gradient' if low_memory else 'sklearn_dense_gradient'
                estimator = estimator_type(kernel=kernel, normalize_y=True,
                    random_state=self.spec.seed, n_restarts_optimizer=0,
                    optimizer=capped_optimizer(self.maxfun, self.optimizer_records))
            elif family == 'ridge':
                estimator = Ridge(alpha=10.)
            elif family == 'rf':
                estimator = RandomForestRegressor(n_estimators=12 if self.profile == 'fast' else 300,
                    min_samples_leaf=2, max_features=.5, random_state=self.spec.seed, n_jobs=1)
            elif family == 'histgbr':
                estimator = HistGradientBoostingRegressor(max_iter=12 if self.profile == 'fast' else 300,
                    learning_rate=.06, max_leaf_nodes=31, min_samples_leaf=20,
                    l2_regularization=1., early_stopping=False, random_state=self.spec.seed)
            else:
                # No random holdout of adjacent events: every allocated FIT event is used.
                estimator = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3,
                    max_iter=20 if self.profile == 'fast' else 800,
                    early_stopping=False, random_state=self.spec.seed)
            estimator.fit(scaled, residual[:, axis])
            if family=='gp':
                # The local capped fitting callback is not needed for prediction
                # and cannot be pickled. Retain its exact records separately.
                estimator.optimizer=None
            self.estimators.append(estimator)
        return self

    def predict(self, features, calibrated=True):
        x = project_features(features, self.spec.variant, self.spec.feature_width)
        strength = normalize_axis_component_strength(getattr(self, 'axis_component_strength_', None))
        if strength != normalize_axis_component_strength() and (self.spec.feature_width != 60 or self.coefficients is None):
            raise ValueError('Axis component strength requires a physical-memory residual model')
        mean = self._mean(x) * np.asarray(strength['physical'])
        if not self.estimators:
            return mean, None
        scaled = self.scaler.transform(x)
        std = np.empty_like(mean) if self.spec.family == 'gp' else None
        for axis, estimator in enumerate(self.estimators):
            if std is None:
                mean[:, axis] += strength['gp'][axis] * estimator.predict(scaled)
            else:
                mu, sigma = estimator.predict(scaled, return_std=True)
                mean[:, axis] += strength['gp'][axis] * mu
                std[:, axis] = sigma
        if std is not None and calibrated:
            std *= self.calibration_scale
        return mean, std

    def calibrate(self, features, targets):
        mean, std = self.predict(features, calibrated=False)
        if std is None:
            return
        y = np.asarray(targets, float)
        if len(y) == 0:
            raise ValueError('CAL partition has no valid events')
        self.calibration_scale = np.maximum(1., np.sqrt(np.mean(
            ((y - mean) / np.maximum(std, 1e-9)) ** 2, axis=0)))


def error_metrics(truth, mean, std=None):
    error = np.asarray(mean, float) - np.asarray(truth, float)
    if error.ndim != 2 or error.shape[1] != 4 or not len(error) or not np.isfinite(error).all():
        raise ValueError('Metrics require finite nonempty four-axis errors')
    result = dict(events=len(error), axis_components=error.size,
        mae=float(np.mean(np.abs(error))), rmse=float(np.sqrt(np.mean(error ** 2))),
        p95=float(np.percentile(np.abs(error), 95)),
        rmse_axis=np.sqrt(np.mean(error ** 2, axis=0)).tolist())
    if std is not None:
        sigma = np.maximum(np.asarray(std, float), 1e-9)
        result['uncertainty'] = dict(coverage95=float(np.mean(np.abs(error) <= 1.96 * sigma)),
            coverage95_axis=np.mean(np.abs(error) <= 1.96 * sigma, axis=0).tolist(),
            mean_width95=float(np.mean(3.92 * sigma)),
            nll=float(np.mean(.5 * ((error / sigma) ** 2 + 2 * np.log(sigma) + np.log(2 * np.pi)))))
    return result


def _subgroups(dataset, mean, std):
    samples, x, y = dataset['samples'], dataset['features'], dataset['targets']
    groups = dict(fit_domain=np.asarray([bool(s.get('fit_domain', 0)) for s in samples]),
        reversal=np.any(x[:, 28:32] > .5, axis=1),
        short_dwell=np.asarray([s.get('planned_settle_s', 0.) <= 1. for s in samples]),
        long_dwell=np.asarray([s.get('planned_settle_s', 0.) > 1. for s in samples]))
    groups['outside_fit_domain'] = ~groups['fit_domain']
    groups['non_reversal'] = ~groups['reversal']
    output = {}
    for name, mask in groups.items():
        output[name] = (error_metrics(y[mask], mean[mask], None if std is None else std[mask])
                        if np.any(mask) else dict(events=0, status='no_observed_events'))
    return output


def targeted_memory_strata(dataset, mean, std=None, amplitude_edges=(0., .05, .1, .2, .5, 1e30)):
    """E6 observed dwell/reversal results within fixed command-amplitude strata.

    Matching by these predeclared bins is descriptive; it cannot replace
    experimentally randomised dwell/reversal sequences or dropout records.
    All dwell values are reported so constant-duration data stays visible.
    """
    x, y, samples = dataset['features'], dataset['targets'], dataset['samples']
    edges = np.asarray(amplitude_edges, float)
    if len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError('Amplitude edges must be finite and strictly increasing')
    amplitude = np.max(np.abs(x[:, 12:16]), axis=1)
    reversal = np.any(x[:, 28:32] > .5, axis=1)
    dwell = np.asarray([float(s['planned_settle_s']) for s in samples])
    records = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        for reversing in (False, True):
            for duration in sorted(set(dwell.tolist())):
                mask = ((amplitude >= lower) & (amplitude < upper) &
                        (reversal == reversing) & (dwell == duration))
                if not np.any(mask):
                    continue
                records.append(dict(amplitude_lower_mm=float(lower), amplitude_upper_mm=float(upper),
                    reversal=reversing, planned_settle_s=duration,
                    metrics=error_metrics(y[mask], mean[mask], None if std is None else std[mask])))
    return dict(amplitude_definition='max_absolute_candidate_command_axis',
        amplitude_edges_mm=edges.tolist(), observed_planned_settle_s=sorted(set(dwell.tolist())),
        strata=records, inference='descriptive_observed_completed_windows_only')


def moving_block_indices(samples, block_length, rng):
    """Resample each observed run at its original size, retaining all four axes."""
    length = int(block_length)
    if length < 1:
        raise ValueError('Block length must be positive')
    pieces = []
    for run in continuous_runs(samples):
        block = min(length, len(run))
        starts = rng.integers(0, len(run) - block + 1, size=int(math.ceil(len(run) / block)))
        pieces.append(np.concatenate([run[start:start + block] for start in starts])[:len(run)])
    if not pieces:
        raise ValueError('No retained events')
    return np.concatenate(pieces)


def paired_moving_block_bootstrap(error_a, error_b, samples, block_length=10,
                                  replicates=20000, seed=20261118):
    a, b = np.asarray(error_a, float), np.asarray(error_b, float)
    if a.shape != b.shape or a.shape != (len(samples), 4) or not np.isfinite([a, b]).all():
        raise ValueError('Paired errors must match finite N x 4 keyed events')
    if int(replicates) < 1:
        raise ValueError('Replicate count must be positive')
    rng = np.random.default_rng(seed)
    differences = np.empty(int(replicates))
    for i in range(len(differences)):
        idx = moving_block_indices(samples, block_length, rng)
        differences[i] = np.sqrt(np.mean(a[idx] ** 2)) - np.sqrt(np.mean(b[idx] ** 2))
    return dict(observed=float(np.sqrt(np.mean(a ** 2)) - np.sqrt(np.mean(b ** 2))),
        ci95=np.percentile(differences, [2.5, 97.5]).tolist(),
        positive_fraction=float(np.mean(differences > 0)), replicates=int(replicates),
        block_length=int(block_length), seed=int(seed),
        run_lengths=[len(run) for run in continuous_runs(samples)],
        interpretation='conditional_on_observed_runs_not_between_session_inference')


def session_statistics(errors, samples, replicates=20000, seed=20261108):
    error = np.asarray(errors, float)
    sessions = sorted({s['session_id'] for s in samples})
    values = []
    for session in sessions:
        mask = np.asarray([s['session_id'] == session for s in samples])
        values.append(dict(session_id=session, events=int(mask.sum()),
                           rmse=float(np.sqrt(np.mean(error[mask] ** 2)))))
    result = dict(sessions=values, independent_session_count=len(values),
        estimand='equally_weighted_session_RMSE', mean_rmse=float(np.mean([v['rmse'] for v in values])),
        std_rmse=float(np.std([v['rmse'] for v in values], ddof=1)) if len(values) > 1 else None,
        ci95=None, status='single_session_no_between_session_interval')
    if len(values) > 1:
        rng = np.random.default_rng(seed)
        rmse = np.asarray([v['rmse'] for v in values])
        draws = np.mean(rmse[rng.integers(0, len(rmse), size=(int(replicates), len(rmse)))], axis=1)
        result.update(ci95=np.percentile(draws, [2.5, 97.5]).tolist(), status='session_cluster_bootstrap',
                      seed=int(seed), replicates=int(replicates))
    return result


def _write_predictions(path, dataset, mean, std):
    rows = []
    for i, sample in enumerate(dataset['samples']):
        row = dict(SessionId=sample['session_id'], SegmentId=sample.get('segment_id', '0'),
                   BoundaryIndex=sample['sample_k'])
        for axis in range(4):
            row['Truth' + str(axis + 1)] = float(dataset['targets'][i, axis])
            row['Mean' + str(axis + 1)] = float(mean[i, axis])
            row['Std' + str(axis + 1)] = '' if std is None else float(std[i, axis])
        rows.append(row)
    _csv(path, rows)


def _resume_normalize(value):
    """Use JSON types for stable cross-process comparison of frozen settings."""
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _resume_array_sha256(value):
    array = np.ascontiguousarray(value, dtype='<f8')
    digest = hashlib.sha256(str(array.shape).encode('ascii'))
    digest.update(array.tobytes())
    return digest.hexdigest()


def paper_suite_resume_options(report_or_path):
    """Return the original frozen arguments; never infer a modified protocol.

    Legacy reports predate the argument snapshot. Only the identified original
    default paper implementation can be resumed through that compatibility path.
    The runner additionally verifies the environment, sources, replay and items.
    """
    if isinstance(report_or_path, dict):
        previous = report_or_path
    else:
        path = Path(report_or_path)
        if path.is_dir():
            path = path / 'report.json'
        previous = json.loads(path.read_text(encoding='utf-8'))
    if 'resume_context' in previous:
        context = previous['resume_context']
        if context.get('schema_version') != 1 or not isinstance(context.get('arguments'), dict):
            raise ValueError('Unsupported resume_context schema')
        return dict(context['arguments'])
    known_legacy_source = '0f6f915fa13db572b59dc34d30c08d9da1a8056ebd42be71040874da2aee92e4'
    if (previous.get('profile') != 'paper' or
            previous.get('environment', {}).get('suite_source_sha256') != known_legacy_source or
            previous.get('protocol', {}).get('maxfun') != 60):
        raise ValueError('Legacy resume requires the identified default paper protocol')
    return dict(budgets=[240, 500, 1000], maxfun=60, profile='paper', seeds=[0, 1, 2],
                bootstrap_replicates=20000, block_lengths=[5, 10, 20], sensitivity=None,
                include_baselines=True, include_ablations=True)


def _suite_backend_identity():
    estimator = globals().get('LowMemoryGaussianProcessRegressor', GaussianProcessRegressor)
    return dict(large_gp_class=estimator.__module__ + '.' + estimator.__name__,
                small_gp_class=GaussianProcessRegressor.__module__ + '.' + GaussianProcessRegressor.__name__,
                gp_exact_source_sha256=_sha256(Path(__file__).with_name('module1_gp_exact.py')),
                low_memory_above_fit_events=1000,
                exact_gp=True, policy='exact_low_memory_above_1000_else_original_sklearn',
                optimization='strict_objective_cap_no_restarts')


def _resume_equal(actual, expected, label):
    if _resume_normalize(actual) != _resume_normalize(expected):
        raise ValueError('Resume mismatch: ' + label)


def _resume_metrics_equal(actual, expected, label):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise ValueError('Resume prediction metrics mismatch: ' + label)
        for key in expected:
            _resume_metrics_equal(actual[key], expected[key], label + '.' + key)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError('Resume prediction metrics mismatch: ' + label)
        for i, value in enumerate(expected):
            _resume_metrics_equal(actual[i], value, label + '[' + str(i) + ']')
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            valid = np.isfinite(float(actual)) and np.isclose(float(actual), expected, rtol=1e-10, atol=1e-12)
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError('Resume prediction metrics mismatch: ' + label)
    elif actual != expected:
        raise ValueError('Resume prediction metrics mismatch: ' + label)


def _resume_predictions(source_directory, item, dataset, spec):
    filename = item.get('prediction_csv')
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise ValueError('Resume prediction CSV must be a local filename')
    path = source_directory / filename
    if not path.is_file() or path.is_symlink():
        raise ValueError('Resume prediction CSV missing or linked: ' + str(path))
    fingerprint = _sha256(path)
    if item.get('prediction_sha256') and item['prediction_sha256'] != fingerprint:
        raise ValueError('Resume prediction CSV SHA256 mismatch: ' + filename)
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        required = {'SessionId', 'SegmentId', 'BoundaryIndex'} | {
            prefix + str(axis) for prefix in ('Truth', 'Mean', 'Std') for axis in range(1, 5)}
        if set(reader.fieldnames or ()) != required:
            raise ValueError('Resume prediction CSV columns mismatch: ' + filename)
        rows = list(reader)
    if len(rows) != len(dataset['samples']):
        raise ValueError('Resume prediction CSV row count mismatch: ' + filename)
    mean = np.empty_like(dataset['targets'])
    std = np.empty_like(mean) if spec.family == 'gp' else None
    for i, (row, sample) in enumerate(zip(rows, dataset['samples'])):
        expected_key = (str(sample['session_id']), str(sample.get('segment_id', '0')), str(sample['sample_k']))
        if (row['SessionId'], row['SegmentId'], row['BoundaryIndex']) != expected_key:
            raise ValueError('Resume prediction CSV event identity/order mismatch: ' + filename)
        truth = np.asarray([float(row['Truth' + str(a)]) for a in range(1, 5)])
        if not np.array_equal(truth, dataset['targets'][i]):
            raise ValueError('Resume prediction CSV truth mismatch: ' + filename)
        mean[i] = [float(row['Mean' + str(a)]) for a in range(1, 5)]
        if std is None:
            if any(row['Std' + str(a)] != '' for a in range(1, 5)):
                raise ValueError('Resume non-GP prediction CSV unexpectedly has standard deviations')
        else:
            std[i] = [float(row['Std' + str(a)]) for a in range(1, 5)]
    if not np.isfinite(mean).all() or (std is not None and (not np.isfinite(std).all() or np.any(std < 0))):
        raise ValueError('Resume prediction CSV contains invalid predictions')
    scale = np.asarray(item.get('calibration_scale'), float)
    if scale.shape != (4,) or not np.isfinite(scale).all() or np.any(scale < 1):
        raise ValueError('Resume calibration scale is invalid')
    _resume_metrics_equal(item.get('metrics'), error_metrics(dataset['targets'], mean, std), filename)
    _resume_metrics_equal(item.get('raw_metrics'), error_metrics(dataset['targets'], mean,
        None if std is None else std / scale), filename + '.raw')
    _resume_metrics_equal(item.get('subgroups'), _subgroups(dataset, mean, std), filename + '.subgroups')
    return path, fingerprint, mean, std


def run_paper_suite(manifest_path, output_dir, budgets=(240, 500, 1000), maxfun=60,
                    profile='paper', seeds=(0, 1, 2), bootstrap_replicates=20000,
                    block_lengths=(5, 10, 20), sensitivity=None, include_baselines=True,
                    include_ablations=True, progress=None, resume_from=None):
    """Fit matched budget curves, controls, baselines, CAL and external TEST reports.

    ``sensitivity`` is a frozen iterable of ``(radius_small, radius_large, tau)``;
    defaults cover half/double radii and half/double tau. Every radius variant
    rebuilds features from original event CSVs and refits mean, scaler and GP.
    Different seeds of a fixed no-restart solve are labelled deterministic
    repeats, and are never treated as independent physical sessions.
    """
    if profile not in ('paper', 'fast'):
        raise ValueError('profile must be paper or fast')
    budgets = tuple(sorted(set(int(v) for v in budgets)))
    seeds = tuple(int(v) for v in seeds)
    block_lengths = tuple(int(v) for v in block_lengths)
    sensitivity = (None if sensitivity is None else tuple(tuple(float(v) for v in values) for values in sensitivity))
    arguments = dict(budgets=list(budgets), maxfun=int(maxfun), profile=profile, seeds=list(seeds),
        bootstrap_replicates=int(bootstrap_replicates), block_lengths=list(block_lengths),
        sensitivity=sensitivity, include_baselines=bool(include_baselines), include_ablations=bool(include_ablations))
    if not budgets or min(budgets) < 5 or not seeds or int(maxfun) < 1:
        raise ValueError('Need budgets >=5, at least one seed, and maxfun >=1')
    if int(bootstrap_replicates) < 1 or any(int(v) < 1 for v in block_lengths):
        raise ValueError('Invalid bootstrap settings')
    entries = read_manifest(manifest_path)
    if not any(e['role'] == 'FIT' for e in entries) or not any(e['role'] == 'TEST' for e in entries):
        raise ValueError('Suite requires disjoint FIT and TEST sessions')
    run = _new_run(output_dir)
    report = dict(schema_version=1, run_directory=str(run), manifest_sha256=_sha256(manifest_path),
        sources=entries, environment=_environment(), profile=profile, status='running', protocol=dict(name='Q_strict_cap_v1',
        maxfun=int(maxfun), restarts=0, ftol=1e-9, fitting_selection='evenly_spaced_over_manifest_ordered_FIT',
        scaler='fit_subset_only', physical_mean='five_Huber_rounds_bounded_SLSQP',
        seed_repeats='deterministic_optimizer_checks_not_independent_sessions',
        cal_role='independent_standard_deviation_scale_only', test_role='evaluation_only',
        kernel='Constant(1,[1e-3,1e3])*ARD_Matern(nu=1.5,length=1,[1e-2,1e2])+White(1e-3,[1e-10,10])'),
        smoke_check_only=profile == 'fast', results=[], unavailable=[], comparisons=[],
        backend=_suite_backend_identity(), phase='replaying', current_job=None,
        total_jobs=0, completed_jobs=0, failures=[])
    _json(run / 'report.json', report)
    cache = {}

    def datasets(radii, tau):
        key = (tuple(radii), float(tau))
        if key not in cache:
            values = {role: build_dataset(entries, role, radii, tau) for role in ('FIT', 'CAL', 'TEST')}
            _check_compatible(values['FIT'], values['FIT'])
            _check_compatible(values['FIT'], values['TEST'])
            if values['CAL']['samples']:
                _check_compatible(values['FIT'], values['CAL'])
            if not len(values['TEST']['samples']):
                raise ValueError('TEST has no retained evaluation windows')
            if cache:
                reference = next(iter(cache.values()))
                for role in values:
                    old, new = reference[role], values[role]
                    old_keys = [(s['session_id'], s['segment_id'], s['sample_k']) for s in old['samples']]
                    new_keys = [(s['session_id'], s['segment_id'], s['sample_k']) for s in new['samples']]
                    if old_keys != new_keys or not np.array_equal(old['targets'], new['targets']):
                        raise ValueError('Sensitivity replay changed event keys or labels in ' + role)
            cache[key] = values
        return cache[key]

    base = datasets((.025, .1), 1.)
    report['sample_flow'] = {role: data['metadata'] for role, data in base.items()}
    # The feature replay audit is reproducible but potentially huge; keep flow only here.
    report['sample_flow'] = {role: [{k: v for k, v in meta.items() if k != 'memory_replay'}
                                   for meta in metas] for role, metas in report['sample_flow'].items()}
    max_budget = len(base['FIT']['samples'])
    if profile == 'paper':
        budgets=tuple(sorted(set(budgets)|{max_budget}))
    report['fit_budgets']=list(budgets)
    mechanism_budget = 500 if 500 in budgets else budgets[-1]
    jobs = []
    for budget in budgets:
        for width in (32, 60):
            jobs.append(('gp' + str(width) + '_b' + str(budget), ModelSpec(feature_width=width), budget, False))
    if include_ablations:
        for variant in VARIANTS[1:]:
            jobs.append((variant, ModelSpec(variant=variant), mechanism_budget, False))
        jobs.append(('misaligned', ModelSpec(), mechanism_budget, True))
    for budget in sorted({mechanism_budget, max_budget}):
        jobs.append(('physical_only_b' + str(budget), ModelSpec(family='physical_only'), budget, False))
    jobs.append(('zero', ModelSpec(family='zero'), min(max_budget, budgets[0]), False))
    for seed in seeds:
        if seed != 0:
            jobs.append(('deterministic_seed' + str(seed), ModelSpec(seed=seed), mechanism_budget, False))
    if sensitivity is None:
        sensitivity = ((.0125, .05, 1.), (.05, .2, 1.), (.025, .1, .5), (.025, .1, 2.)) if profile == 'paper' else ()
    for number, values in enumerate(sensitivity):
        small, large, tau = map(float, values)
        jobs.append(('sensitivity_' + str(number), ModelSpec(radii=(small, large), tau_s=tau), mechanism_budget, False))
    if include_baselines:
        baseline_budget = min(max_budget, max(budgets)) if profile == 'fast' else max_budget
        for family, width in (('ridge', 32), ('ridge', 60), ('rf', 60), ('histgbr', 60), ('mlp', 60)):
            jobs.append((family + str(width), ModelSpec(family=family, feature_width=width), baseline_budget, False))
    # Freeze all selection inputs, including replayed features, not just budgets.
    context_jobs = []
    for name, spec, budget, shifted in jobs:
        data = datasets(spec.radii, spec.tau_s)
        features = (misalign_within_runs(data['FIT']['features'], data['FIT']['samples'])
                    if shifted else data['FIT']['features'])
        idx = budget_indices(len(features), budget)
        context_jobs.append(dict(name=name, spec=asdict(spec), requested_fit_budget=budget,
            shifted=bool(shifted), available=budget <= max_budget,
            fit_keys=[[data['FIT']['samples'][i]['session_id'],
                       str(data['FIT']['samples'][i].get('segment_id', '0')),
                       data['FIT']['samples'][i]['sample_k']] for i in idx],
            fit_features_sha256=_resume_array_sha256(features[idx]),
            fit_targets_sha256=_resume_array_sha256(data['FIT']['targets'][idx]),
            test_features_sha256=_resume_array_sha256(data['TEST']['features']),
            test_targets_sha256=_resume_array_sha256(data['TEST']['targets'])))
    report['resume_context'] = _resume_normalize(dict(schema_version=1, arguments=arguments,
        protocol=report['protocol'], manifest_sha256=report['manifest_sha256'], sources=entries,
        suite_source_sha256=report['environment']['suite_source_sha256'],
        backend=report['backend'],
        fit_budgets=list(budgets), sample_flow=report['sample_flow'], jobs=context_jobs,
        screening='EventLearning(10); FIT purpose=fit; CAL/TEST purpose=evaluation; source SHA pinned'))
    report['total_jobs'] = len(jobs)
    report['phase'] = 'validating_resume' if resume_from else 'fitting'
    _json(run / 'report.json', report)
    predictions = {}
    try:
        reused = {}
        if resume_from:
            source_report = Path(resume_from).resolve()
            if source_report.is_dir():
                source_report = source_report / 'report.json'
            source_report_sha = _sha256(source_report)
            previous = json.loads(source_report.read_text(encoding='utf-8'))
            if previous.get('status') not in ('failed', 'complete'):
                raise ValueError('Resume source must be a stopped failed/complete report, not a running process')
            _resume_equal(paper_suite_resume_options(previous), arguments, 'frozen arguments')
            for key in ('manifest_sha256', 'sources', 'profile', 'protocol', 'fit_budgets', 'sample_flow'):
                _resume_equal(previous.get(key), report[key], key)
            for key in ('python', 'numpy', 'scipy', 'scikit_learn', 'learning_source_sha256'):
                _resume_equal(previous.get('environment', {}).get(key), report['environment'][key], 'environment.' + key)
            if 'resume_context' in previous:
                _resume_equal(previous.get('environment', {}).get('suite_source_sha256'),
                    report['environment']['suite_source_sha256'], 'environment.suite_source_sha256')
                _resume_equal(previous.get('environment', {}).get('gp_exact_source_sha256'),
                    report['environment']['gp_exact_source_sha256'], 'environment.gp_exact_source_sha256')
                _resume_equal(previous['resume_context'], report['resume_context'], 'replay and training context')
            report['resume_source'] = dict(report_path=str(source_report), report_sha256=source_report_sha,
                original_status=previous['status'], original_error=previous.get('error'),
                source_environment=previous['environment'], new_environment=report['environment'],
                suite_source_changed=previous['environment']['suite_source_sha256'] != report['environment']['suite_source_sha256'],
                legacy_default_protocol='resume_context' not in previous,
                source_backend=previous.get('backend', dict(gp_class='sklearn.gaussian_process.GaussianProcessRegressor', exact_gp=True)),
                new_backend=report['backend'], reused_jobs=[])
            report['failures'] = list(previous.get('failures', []))
            if previous.get('status') == 'failed':
                report['failures'].append(dict(report_path=str(source_report), report_sha256=source_report_sha,
                    current_job=previous.get('current_job'), error=previous.get('error'), inherited=True))
            job_map = {name: (spec, budget, shifted) for name, spec, budget, shifted in jobs}
            validated = []
            for original_item in previous.get('results', []):
                name = original_item.get('name')
                if name not in job_map or name in reused:
                    raise ValueError('Resume unknown or duplicate completed job: ' + str(name))
                spec, budget, shifted = job_map[name]
                if ('resume_context' not in previous and spec.family == 'gp' and
                        (budget > 1000 or original_item.get('gp_backend', 'sklearn_dense_gradient') != 'sklearn_dense_gradient')):
                    raise ValueError('Legacy resume only reuses original sklearn GP jobs with at most 1000 FIT events')
                data = datasets(spec.radii, spec.tau_s)
                idx = budget_indices(len(data['FIT']['samples']), budget)
                if budget > max_budget:
                    raise ValueError('Resume completed job exceeds available FIT data')
                _resume_equal(original_item.get('spec'), asdict(spec), name + '.spec')
                _resume_equal(original_item.get('requested_fit_budget'), budget, name + '.budget')
                _resume_equal(original_item.get('fit_events'), len(idx), name + '.fit_events')
                _resume_equal(original_item.get('fit_keys'), [[data['FIT']['samples'][i]['session_id'],
                    data['FIT']['samples'][i]['sample_k']] for i in idx], name + '.fit_keys')
                _resume_equal(original_item.get('calibrated'), bool(len(data['CAL']['samples']) and spec.family == 'gp'), name + '.CAL')
                optimizer = original_item.get('optimizer', [])
                if spec.family == 'gp' and (len(optimizer) != 4 or any(
                        not 1 <= int(record.get('evaluations', 0)) <= int(maxfun) for record in optimizer)):
                    raise ValueError('Resume optimizer records violate strict four-axis evaluation budget: ' + name)
                path, fingerprint, mean, std = _resume_predictions(source_report.parent, original_item, data['TEST'], spec)
                errors = mean - data['TEST']['targets']
                item = _resume_normalize(original_item)
                item.update(prediction_sha256=fingerprint, reused=True,
                    reused_from_report_sha256=source_report_sha,
                    fitted_backend=original_item.get('fitted_backend', report['resume_source']['source_backend']),
                    gp_backend=original_item.get('gp_backend', 'sklearn_dense_gradient' if spec.family == 'gp' else None),
                    targeted_memory_strata=targeted_memory_strata(data['TEST'], mean, std),
                    session_statistics=session_statistics(errors, data['TEST']['samples'], bootstrap_replicates),
                    statistics_recomputed=True)
                validated.append((name, path, fingerprint, errors, item))
                reused[name] = True
            # Validate every completed artifact before copying any or starting a fit.
            for name, path, fingerprint, errors, item in validated:
                target = run / item['prediction_csv']
                target.write_bytes(path.read_bytes())
                if _sha256(path) != fingerprint or _sha256(target) != fingerprint:
                    raise ValueError('Resume prediction changed while copying: ' + name)
                predictions[name] = errors
                reused[name] = item
                report['resume_source']['reused_jobs'].append(dict(name=name,
                    source_prediction_path=str(path), prediction_sha256=fingerprint,
                    source_backend=item['fitted_backend']))
            if _sha256(source_report) != source_report_sha:
                raise ValueError('Resume source report changed during validation')
            _json(run / 'report.json', report)
        for name, spec, budget, shifted in jobs:
            report.update(current_job=name, phase='fitting', job_started_utc=datetime.now(timezone.utc).isoformat())
            _json(run / 'report.json', report)
            if name in reused:
                report['results'].append(reused[name])
                report['completed_jobs'] += 1
                _json(run / 'report.json', report)
                continue
            if budget > max_budget:
                report['unavailable'].append(dict(name=name, requested_budget=budget,
                    available_fit_events=max_budget, reason='insufficient_FIT_events_no_silent_budget_clamping'))
                _json(run / 'report.json', report)
                continue
            if progress:
                progress(name)
            started = time.monotonic()
            data = datasets(spec.radii, spec.tau_s)
            # Negative control shifts the complete trajectory before selecting B events.
            features = {role: (misalign_within_runs(d['features'], d['samples']) if shifted else d['features'])
                        for role, d in data.items()}
            idx = budget_indices(len(features['FIT']), budget)
            model = ProtocolQModel(spec, maxfun, profile).fit(features['FIT'][idx], data['FIT']['targets'][idx])
            if len(features['CAL']) and spec.family == 'gp':
                model.calibrate(features['CAL'], data['CAL']['targets'])
            mean, std = model.predict(features['TEST'])
            raw_mean, raw_std = model.predict(features['TEST'], calibrated=False)
            item = dict(name=name, spec=asdict(spec), requested_fit_budget=budget, fit_events=len(idx),
                fit_keys=[[data['FIT']['samples'][i]['session_id'], data['FIT']['samples'][i]['sample_k']] for i in idx],
                optimizer=model.optimizer_records, calibration_scale=model.calibration_scale.tolist(),
                calibrated=bool(len(features['CAL']) and spec.family == 'gp'),
                metrics=error_metrics(data['TEST']['targets'], mean, std),
                raw_metrics=error_metrics(data['TEST']['targets'], raw_mean, raw_std),
                subgroups=_subgroups(data['TEST'], mean, std),
                targeted_memory_strata=targeted_memory_strata(data['TEST'], mean, std),
                session_statistics=session_statistics(mean - data['TEST']['targets'], data['TEST']['samples'],
                                                     bootstrap_replicates),
                seconds=time.monotonic() - started, prediction_csv=name + '_predictions.csv',
                reused=False, fitted_backend=report['backend'], gp_backend=getattr(model, 'gp_backend',
                    'exact_low_memory_gradient' if spec.family == 'gp' and len(idx) > 1000 else
                    'sklearn_dense_gradient' if spec.family == 'gp' else None))
            _write_predictions(run / item['prediction_csv'], data['TEST'], mean, std)
            item['prediction_sha256'] = _sha256(run / item['prediction_csv'])
            predictions[name] = mean - data['TEST']['targets']
            report['results'].append(item)
            report['completed_jobs'] += 1
            _json(run / 'report.json', report)
        report.update(phase='comparisons', current_job=None)
        _json(run / 'report.json', report)
        # Matched comparisons never mix a frozen artifact with a Protocol Q refit.
        for budget in budgets:
            a, b = 'gp32_b' + str(budget), 'gp60_b' + str(budget)
            if a not in predictions or b not in predictions:
                continue
            comparison = dict(model_a=a, model_b=b, positive_favors=b, conditional_blocks=[])
            for length in block_lengths:
                comparison['conditional_blocks'].append(paired_moving_block_bootstrap(
                    predictions[a], predictions[b], base['TEST']['samples'], int(length),
                    int(bootstrap_replicates), 20261108 + int(length)))
            comparison['session_differences'] = _paired_session_difference(
                predictions[a], predictions[b], base['TEST']['samples'], bootstrap_replicates)
            report['comparisons'].append(comparison)
        for entry in entries:
            if _sha256(entry['path']) != entry['sha256']:
                raise ValueError('Source CSV changed during analysis: ' + entry['session_id'])
        if _sha256(manifest_path) != report['manifest_sha256']:
            raise ValueError('Manifest changed during analysis')
        report.update(status='complete', phase='complete', current_job=None)
    except Exception as exc:
        report['failures'].append(dict(current_job=report.get('current_job'), phase=report.get('phase'),
                                       error=str(exc), inherited=False))
        report.update(status='failed', phase='failed', error=str(exc))
        _json(run / 'report.json', report)
        raise
    report['report_path'] = str(run / 'report.json')
    _json(run / 'report.json', report)
    return report


def _paired_session_difference(error_a, error_b, samples, replicates=20000, seed=20261108):
    sessions = sorted({s['session_id'] for s in samples})
    values = []
    for session in sessions:
        mask = np.asarray([s['session_id'] == session for s in samples])
        values.append(dict(session_id=session, events=int(mask.sum()),
            rmse_difference=float(np.sqrt(np.mean(error_a[mask] ** 2)) - np.sqrt(np.mean(error_b[mask] ** 2)))))
    differences = np.asarray([v['rmse_difference'] for v in values])
    result = dict(sessions=values, independent_session_count=len(values),
        estimand='equal_session_mean_of_paired_RMSE_differences', observed=float(differences.mean()),
        ci95=None, status='single_session_no_between_session_interval')
    if len(values) > 1:
        rng = np.random.default_rng(seed)
        means = differences[rng.integers(0, len(values), size=(int(replicates), len(values)))].mean(axis=1)
        result.update(ci95=np.percentile(means, [2.5, 97.5]).tolist(),
                      status='paired_session_cluster_bootstrap', seed=seed, replicates=int(replicates))
    return result


def acquisition_cluster_summary(records, wall_budgets, replicates=20000, seed=20261108, metric='rmse'):
    """Bootstrap acquisition sessions, carrying every nested prefix together.

    This describes downstream prediction on one fixed independent TEST pool.
    TEST sessions and acquisition sessions are different replication axes.
    No available prefix is promoted to an independent acquisition replicate.
    """
    budgets = tuple(float(b) for b in wall_budgets)
    grouped = {}
    for record in records:
        grouped.setdefault(record['policy'], {}).setdefault(record['session_id'], {})[
            float(record['assigned_wall_budget_s'])] = record
    rng, result, draws = np.random.default_rng(seed), {}, {}
    for policy, sessions in sorted(grouped.items()):
        curves, kept, excluded = [], [], []
        for session, prefixes in sorted(sessions.items()):
            if all(b in prefixes and prefixes[b]['status'] == 'complete' for b in budgets):
                curves.append([prefixes[b]['metrics'][metric] for b in budgets])
                kept.append(session)
            else:
                excluded.append(session)
        item = dict(independent_sessions=len(kept), included_sessions=kept,
            excluded_incomplete_curve_sessions=excluded, wall_budgets_s=list(budgets),
            mean_rmse=None, ci95=None, status='no_complete_curves')
        if curves:
            matrix = np.asarray(curves)
            item.update(mean_rmse=matrix.mean(axis=0).tolist(),
                        status='single_session_no_between_session_interval')
            if len(curves) > 1:
                # One draw chooses whole sessions, hence the entire budget vector.
                indices = rng.integers(0, len(curves), size=(int(replicates), len(curves)))
                draws[policy] = matrix[indices].mean(axis=1)
                item.update(ci95=np.percentile(draws[policy], [2.5, 97.5], axis=0).tolist(),
                            status='session_cluster_bootstrap')
        result[policy] = item
    differences = []
    if 'random' in draws:
        for policy in sorted(draws):
            if policy == 'random':
                continue
            difference = draws['random'] - draws[policy]
            observed = (np.asarray(result['random']['mean_rmse']) -
                        np.asarray(result[policy]['mean_rmse']))
            differences.append(dict(policy=policy, positive_favors=policy,
                observed_random_minus_policy=observed.tolist(),
                ci95=np.percentile(difference, [2.5, 97.5], axis=0).tolist()))
    if metric!='rmse':
        for item in result.values():
            item['mean_metric']=item.pop('mean_rmse')
    return dict(by_policy=result, comparisons_to_random=differences, seed=int(seed),metric=metric,
        replicates=int(replicates), estimand='equal_acquisition_session_mean_'+metric,
        nested_prefixes_resampled_together=True,
        inference='pointwise_budget_intervals_no_multiplicity_adjustment_unpaired_acquisition_sessions',
        test_pool='fixed_independent_evaluation_sessions_not_resampled_as_acquisition_sessions')


def load_entry_geometry(paths, test, entries):
    """One frozen surface-entry Jacobian for each fixed TEST event."""
    sources={e['session_id']:e['sha256'] for e in entries if e['role']=='TEST'}
    records={};evidence=[];all_bound_sources={}
    for path in paths or ():
        with open(path,encoding='utf-8-sig') as stream:doc=json.load(stream)
        if (doc.get('schema_version')!=1 or doc.get('quantity')!='surface_entry_jacobian_mm_per_mm'
                or doc.get('linearization')!='nominal_next_axes'):
            raise ValueError('E2 requires actual surface-entry Jacobians, not the P1 tool-tip proxy')
        bound_sources={item['session_id']:item['sha256'] for item in doc.get('test_sources',[])}
        if not bound_sources or any(sources.get(session)!=digest for session,digest in bound_sources.items()):
            raise ValueError('Surface-entry geometry does not bind the same independent TEST sources')
        all_bound_sources.update(bound_sources)
        for item in doc['records']:
            key=(item['session_id'],int(item['sample_k']))
            matrix=np.asarray(item['J_entry'],float)
            if key in records or matrix.shape!=(3,4) or not np.isfinite(matrix).all() or key[0] not in bound_sources:
                raise ValueError('Invalid or duplicate TEST event surface-entry Jacobian')
            records[key]=matrix
        evidence.append(dict(path=str(Path(path).resolve()),sha256=_sha256(path)))
    keys=[(s['session_id'],int(s['sample_k'])) for s in test['samples']]
    if all_bound_sources!=sources or set(records)!=set(keys):
        raise ValueError('Surface-entry geometry must cover every fixed TEST event exactly once')
    return np.asarray([records[k] for k in keys]),evidence


def validate_acquisition_reference(frozen, entry, entries, manifest_path):
    """Bind E2 metadata to retained REF bytes without deserializing a pickle."""
    model_value=entry.get('reference_model_path') or frozen.get('model_path')
    if not model_value:
        raise ValueError('E2 paper requires the actual frozen REF model_path or reference_model_path')
    model=Path(model_value)
    if not model.is_absolute():model=Path(manifest_path).resolve().parent/model
    model=model.resolve();sidecar=Path(str(model)+'.reference.json')
    model_hash=_sha256(model)
    with sidecar.open(encoding='utf-8-sig') as stream:document=json.load(stream)
    if (document.get('schema_version')!=1 or document.get('reference_role')!='REF' or
            document.get('model_sha256')!=model_hash or frozen.get('sha256')!=model_hash):
        raise ValueError('Actual frozen REF model bytes, provenance document and acquisition identity differ')
    refs={e['session_id']:e for e in entries if e['role']=='REF'}
    expected={(s,e['sha256']) for s,e in refs.items()}
    actual={(str(s.get('session_id','')),str(s.get('sha256',''))) for s in document.get('reference_sources',[])}
    if not expected or actual!=expected or set(map(str,frozen.get('reference_sessions',[])))!=set(refs):
        raise ValueError('Frozen acquisition reference sources must exactly match the disjoint manifest REF sessions')
    if frozen.get('reference_sources') is not None:
        logged={(str(s.get('session_id','')),str(s.get('sha256',''))) for s in frozen['reference_sources']}
        if logged!=expected:raise ValueError('Logged REF sources differ from retained model provenance')
    evidence=document.get('reference_collection_cost_evidence',[])
    if len(evidence)!=len(refs) or {e.get('sha256') for e in evidence}!={e['sha256'] for e in refs.values()}:
        raise ValueError('REF collection costs need actual evidence for each independent REF source')
    collection=0.
    for source in refs.values():
        with open(source['path'],encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        stamps=np.asarray([r['BoundaryRecordMonoTime'] for r in rows],float)
        item=next(e for e in evidence if e['sha256']==source['sha256'])
        if not len(stamps) or not np.isfinite(stamps).all() or np.any(np.diff(stamps)<=0):
            raise ValueError('REF cost timestamps must be finite and strictly increasing')
        recorded=np.asarray([item.get('first_boundary_mono'),item.get('last_boundary_mono'),
                             item.get('observed_collection_wall_s')],float)
        expected_cost=np.asarray([stamps[0],stamps[-1],stamps[-1]-stamps[0]])
        if not np.isfinite(recorded).all() or not np.allclose(recorded,expected_cost,rtol=0,atol=1e-6):
            raise ValueError('REF collection cost evidence differs from actual source boundary timestamps')
        collection+=float(stamps[-1]-stamps[0])
    costs=np.asarray([document.get('reference_collection_boundary_span_s'),document.get('reference_fit_wall_s'),
                      document.get('reference_shared_observed_cost_s')],float)
    if (not np.isfinite(costs).all() or np.any(costs<0) or abs(costs[0]-collection)>1e-6 or
            abs(costs[0]+costs[1]-costs[2])>1e-6 or
            abs(float(frozen['reference_shared_observed_cost_s'])-costs[2])>1e-6):
        raise ValueError('REF collection and fitting costs disagree with retained independent sources')
    return [dict(path=str(model),sha256=model_hash),dict(path=str(sidecar.resolve()),sha256=_sha256(sidecar))]


def run_acquisition_comparison(manifest_path, output_dir, wall_budgets=(300., 600., 1200.),
                               maxfun=60, profile='paper', bootstrap_replicates=20000,
                               downstream_max_samples=None, progress=None,entry_geometry_paths=None):
    """E2: refit a new matched predictor at each *actual* wall-time prefix.

    Every FIT manifest row must declare ``acquisition_policy`` (task_active,
    variance, random), ``date_block``, ``placement_id``, measured
    ``reference_cost_s`` and ``planning_cost_s``. Zero overhead is an explicit
    declaration, not an implicit default. All recorded requests, including an
    unfinished request at cutoff, are charged; only boundaries recorded by the
    cutoff can supply training labels. REF sessions are never FIT data.

    This evaluates acquisition data collected by the physical protocol. It
    does not fabricate a policy comparison from one recorded trajectory.
    """
    budgets = tuple(sorted(set(float(b) for b in wall_budgets)))
    if not budgets or not np.isfinite(budgets).all() or min(budgets) <= 0:
        raise ValueError('Wall budgets must be positive finite values')
    if profile not in ('paper', 'fast') or int(maxfun) < 1 or int(bootstrap_replicates) < 1:
        raise ValueError('Invalid profile, optimizer or bootstrap settings')
    if downstream_max_samples is not None and int(downstream_max_samples) < 5:
        raise ValueError('Downstream sample cap must be at least five')
    entries = read_manifest(manifest_path)
    fit_entries = [e for e in entries if e['role'] == 'FIT']
    policies = set()
    raw = {};reference_hashes=set();design_sources=[]
    for entry in fit_entries:
        required = ('acquisition_policy', 'date_block', 'placement_id', 'reference_cost_s', 'planning_cost_s')
        if any(str(entry.get(key, '')).strip() == '' for key in required):
            raise ValueError('E2 FIT manifest requires ' + ','.join(required))
        policy = entry['acquisition_policy'].strip()
        if policy not in ('task_active', 'variance', 'random'):
            raise ValueError('Unknown E2 acquisition policy: ' + policy)
        policies.add(policy)
        overhead = np.asarray([float(entry['reference_cost_s']), float(entry['planning_cost_s'])])
        if not np.isfinite(overhead).all() or np.any(overhead < 0):
            raise ValueError('E2 overheads must be measured nonnegative finite seconds')
        design_path=Path(entry.get('acquisition_design_path') or str(Path(entry['path']).with_name(Path(entry['path']).stem+'_sweep_design.json')))
        if not design_path.is_absolute():design_path=Path(manifest_path).resolve().parent/design_path
        if design_path.is_file():
            with design_path.open(encoding='utf-8-sig') as stream:design=json.load(stream)
            frozen=design.get('frozen_reference') or {}
            if frozen.get('reference_role')!='REF' or not frozen.get('sha256'):
                raise ValueError('Acquisition sidecar does not retain its frozen REF identity')
            if overhead[0]+1e-6<float(frozen['reference_shared_observed_cost_s']):
                raise ValueError('Reference collection/fitting cost is undercharged')
            if profile=='paper':
                design_sources.extend(validate_acquisition_reference(frozen,entry,entries,manifest_path))
            reference_hashes.add(frozen['sha256'])
            entry['reference_sha256']=frozen['sha256']
            design_sources.append(dict(path=str(design_path.resolve()),sha256=_sha256(design_path)))
        elif profile=='paper':
            raise ValueError('E2 paper analysis requires each actual acquisition design sidecar')
        with Path(entry['path']).open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            rows, fields = list(reader), reader.fieldnames
        logged = {r.get('AcquisitionStrategy', '').strip() for r in rows}
        logged.discard('')
        if logged and logged != {policy}:
            raise ValueError('Manifest policy differs from recorded AcquisitionStrategy')
        # Validate the entire source before exporting any prefixes.
        EventLearning(10)._build_gpr_samples_from_csvs([entry['path']])
        raw[entry['session_id']] = (rows, fields, float(overhead.sum()))
    if policies != {'task_active', 'variance', 'random'}:
        raise ValueError('E2 requires actual independent sessions for all three policies')
    cal, test = build_dataset(entries, 'CAL'), build_dataset(entries, 'TEST')
    if not test['samples']:
        raise ValueError('E2 requires a fixed independent TEST pool')
    if profile=='paper' and not cal['samples']:
        raise ValueError('E2 paper uncertainty analysis requires an independent nonempty CAL pool')
    if len(reference_hashes)>1:
        raise ValueError('All acquisition policies must use the same frozen REF model')
    if entry_geometry_paths:
        entry_jacobians,geometry_sources=load_entry_geometry(entry_geometry_paths,test,entries)
    elif profile=='paper':
        raise ValueError('E2 paper analysis requires fixed TEST surface-entry Jacobians for the primary uncertainty endpoint')
    else:
        entry_jacobians=None;geometry_sources=[]
    run = _new_run(output_dir, 'acquisition_comparison')
    report = dict(schema_version=1, status='running', run_directory=str(run),
        manifest_sha256=_sha256(manifest_path), sources=entries, environment=_environment(), profile=profile,
        smoke_check_only=profile == 'fast', wall_budgets_s=list(budgets), records=[],
        cost_definition='measured_reference_plus_planning_plus_recorded_trajectory_elapsed',
        command_cost='all_recorded_requests_sent_by_cutoff_including_unfinished_requests',
        downstream=dict(family='physical_memory_gp', maxfun=int(maxfun),
            selection='evenly_spaced_eligible_events_within_each_actual_prefix',
            sample_cap=downstream_max_samples, CAL='independent_scale_only', TEST='fixed_evaluation_only'))
    report.update(acquisition_design_sources=design_sources,surface_entry_geometry_sources=geometry_sources,
        primary_metric='surface_entry_variance_mm2' if entry_jacobians is not None else None,
        uncertainty_semantics='trace(J_entry diag(axis_predictive_variances) J_entry.T); independent-axis GP model assumption')
    _json(run / 'report.json', report)
    try:
        for number, entry in enumerate(fit_entries):
            rows, fields, overhead = raw[entry['session_id']]
            start = float(rows[0]['BoundaryRecordMonoTime'])
            last = float(rows[-1]['BoundaryRecordMonoTime'])
            for budget_index, budget in enumerate(budgets):
                if progress:
                    progress(entry['session_id'] + ' wall=' + str(budget))
                cutoff = start + max(budget - overhead, 0.)
                retained = [r for r in rows if float(r['BoundaryRecordMonoTime']) <= cutoff]
                requests = sum(float(r['CommandSendMonoTime']) <= cutoff for r in rows[1:]) if budget >= overhead else 0
                completed=sum(np.isfinite(float(r['CommandDoneMonoTime'])) and float(r['CommandDoneMonoTime'])<=cutoff
                              and float(r['CommandSendMonoTime'])<=cutoff for r in rows[1:])
                item = dict(policy=entry['acquisition_policy'], session_id=entry['session_id'],
                    date_block=entry['date_block'], placement_id=entry['placement_id'],
                    assigned_wall_budget_s=budget, charged_overhead_s=overhead,
                    recorded_requests_charged=requests, completed_boundaries_by_cutoff=len(retained),
                    unfinished_requests_at_cutoff=max(0, requests-completed),
                    invalid_boundary_count=sum(int(r.get('MeasurementValid',0))!=1 for r in retained),
                    covered_assigned_budget=bool(last >= cutoff and budget >= overhead),
                    status='unavailable')
                if budget < overhead:
                    item['reason'] = 'budget_exhausted_by_reference_and_planning'
                elif last < cutoff:
                    item['reason'] = 'trajectory_does_not_cover_assigned_wall_budget'
                elif len(retained) < 4:
                    item['reason'] = 'fewer_than_four_completed_boundaries'
                else:
                    prefix = run / ('session_' + str(number) + '_budget_' + str(budget_index) + '.csv')
                    with prefix.open('w', encoding='utf-8-sig', newline='') as stream:
                        writer = csv.DictWriter(stream, fields)
                        writer.writeheader()
                        writer.writerows(retained)
                    prefix_entry = dict(entry, path=str(prefix))
                    fit = build_dataset([prefix_entry], 'FIT')
                    item['eligible_fit_events'] = len(fit['samples'])
                    if len(fit['samples']) < 5:
                        item['reason'] = 'insufficient_eligible_FIT_events'
                    else:
                        _check_compatible(fit, test)
                        if cal['samples']:
                            _check_compatible(fit, cal)
                        amount = len(fit['samples']) if downstream_max_samples is None else int(downstream_max_samples)
                        idx = budget_indices(len(fit['samples']), amount)
                        model = ProtocolQModel(ModelSpec(), maxfun, profile).fit(fit['features'][idx], fit['targets'][idx])
                        if cal['samples']:
                            model.calibrate(cal['features'], cal['targets'])
                        mean, std = model.predict(test['features'])
                        if entry_jacobians is not None:
                            weights=np.sum(entry_jacobians**2,axis=1)
                            metrics=error_metrics(test['targets'],mean,std)
                            metrics['surface_entry_variance_mm2']=float(np.mean(np.sum(weights*std**2,axis=1)))
                            projected=np.einsum('nij,nj->ni',entry_jacobians,mean-test['targets'])
                            metrics['linearized_entry_rmse_mm']=float(np.sqrt(np.mean(np.sum(projected**2,axis=1))))
                        else:
                            metrics=error_metrics(test['targets'],mean,std)
                        model_path=prefix.with_name(prefix.stem+'_model.pkl')
                        joblib.dump(model,str(model_path))
                        item.update(status='complete', fit_events=len(idx), prefix_path=str(prefix),
                            prefix_sha256=_sha256(prefix), metrics=metrics,
                            downstream_model_path=str(model_path),downstream_model_sha256=_sha256(model_path),
                            calibration_scale=model.calibration_scale.tolist(), optimizer=model.optimizer_records,
                            evaluation_sessions=session_statistics(mean - test['targets'], test['samples'], bootstrap_replicates))
                        _write_predictions(prefix.with_name(prefix.stem + '_predictions.csv'), test, mean, std)
                report['records'].append(item)
                _json(run / 'report.json', report)
        report['acquisition_session_statistics'] = acquisition_cluster_summary(
            report['records'], budgets, bootstrap_replicates)
        if entry_jacobians is not None:
            report['primary_acquisition_session_statistics']=acquisition_cluster_summary(
                report['records'],budgets,bootstrap_replicates,metric='surface_entry_variance_mm2')
        if reference_hashes:
            try:
                from .module1_metrology import document_digest
            except ImportError:
                from module1_metrology import document_digest
            test_hashes=[e['sha256'] for e in entries if e['role']=='TEST']
            test_hash=test_hashes[0] if len(test_hashes)==1 else document_digest(test_hashes)
            long_rows=[]
            for record in report['records']:
                source=next(e for e in fit_entries if e['session_id']==record['session_id'])
                rows=raw[source['session_id']][0]
                first=rows[0]
                condition=json.dumps([float(first['SpeedSetting']),float(first['AccelerationSetting']),first['LoadCondition']],separators=(',',':'))
                cost=(record['assigned_wall_budget_s'] if record['covered_assigned_budget'] else
                      record['charged_overhead_s']+float(rows[-1]['BoundaryRecordMonoTime'])-float(rows[0]['BoundaryRecordMonoTime']))
                for metric in ('surface_entry_variance_mm2','linearized_entry_rmse_mm','rmse'):
                    if metric!='rmse' and entry_jacobians is None:continue
                    long_rows.append(dict(SessionId=record['session_id'],Policy=record['policy'],BudgetKind='wall_s',
                        BudgetValue=record['assigned_wall_budget_s'],ReferenceSha256=source['reference_sha256'],
                        ConditionSignature=condition,FitSourceSha256=source['sha256'],TestSourceSha256=test_hash,
                        DownstreamModelSha256=record.get('downstream_model_sha256',''),
                        EligibleFitEvents=record.get('eligible_fit_events',0),RecordedCommandRequests=record['recorded_requests_charged'],
                        InvalidBoundaryCount=record['invalid_boundary_count'],UnfinishedCommands=record['unfinished_requests_at_cutoff'],
                        ChargedWallS=cost,Metric=metric,Value=record.get('metrics',{}).get(metric,'')))
                    long_rows[-1].update(OutcomeStatus=record['status'],Reason=record.get('reason',''))
            _csv(run/'e2_session_results.csv',long_rows)
            report['session_results_csv']=str(run/'e2_session_results.csv')
        for evidence in design_sources+geometry_sources:
            if _sha256(evidence['path'])!=evidence['sha256']:
                raise ValueError('Acquisition design or surface-entry geometry changed during analysis')
        for entry in entries:
            if _sha256(entry['path']) != entry['sha256']:
                raise ValueError('Source CSV changed during acquisition comparison')
        if _sha256(manifest_path) != report['manifest_sha256']:
            raise ValueError('Manifest changed during acquisition comparison')
        report['status'] = 'complete'
    except Exception as exc:
        report.update(status='failed', error=str(exc))
        _json(run / 'report.json', report)
        raise
    report['report_path'] = str(run / 'report.json')
    _json(run / 'report.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', help='CSV manifest with role,path,session_id; paths relative to manifest')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--budgets', type=int, nargs='+', default=[240, 500, 1000])
    parser.add_argument('--maxfun', type=int, default=60)
    parser.add_argument('--profile', choices=['paper', 'fast'], default='paper')
    parser.add_argument('--bootstrap-replicates', type=int, default=20000)
    parser.add_argument('--no-baselines', action='store_true')
    parser.add_argument('--no-ablations', action='store_true')
    parser.add_argument('--resume-from', help='Read-only prior E3 report.json; validated results are copied to a new run')
    parser.add_argument('--acquisition-wall-budgets', type=float, nargs='+',
                        help='Run E2 actual wall-prefix comparison using FIT policy/cost manifest columns')
    parser.add_argument('--entry-geometry',nargs='+',help='Frozen surface_entry_geometry.json files for E2 primary uncertainty')
    args = parser.parse_args(argv)
    if args.acquisition_wall_budgets:
        if args.resume_from:
            parser.error('--resume-from applies only to the E3 paper suite')
        result = run_acquisition_comparison(args.manifest, args.output_dir,
            wall_budgets=args.acquisition_wall_budgets, maxfun=args.maxfun,
            profile=args.profile, bootstrap_replicates=args.bootstrap_replicates,
            entry_geometry_paths=args.entry_geometry,
            progress=lambda name: print('Fitting ' + name, flush=True))
    else:
        options = (paper_suite_resume_options(args.resume_from) if args.resume_from else dict(
            budgets=args.budgets, maxfun=args.maxfun, profile=args.profile,
            bootstrap_replicates=args.bootstrap_replicates, include_baselines=not args.no_baselines,
            include_ablations=not args.no_ablations))
        result = run_paper_suite(args.manifest, args.output_dir, **options,
            resume_from=args.resume_from, progress=lambda name: print('Fitting ' + name, flush=True))
    print(result['report_path'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
