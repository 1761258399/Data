"""Geometry and calibration for A_i = Y B(q_i) X, in millimetres.

X = T_Platform_Tip maps Tip coordinates to Platform coordinates.
Y maps Base coordinates to World; A maps Tip coordinates to World.
Base origin is on the upper plane; lower plane is z=-dz.
"""
from dataclasses import dataclass, asdict, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class GeometryConfig:
    # Preserve the last self-contained source's nominal 32 mm. This is not a measurement.
    dz_mm: float = 32.
    dz_bounds_mm: tuple = (5., 100.)
    version: str = 'nominal_legacy32_unverified'

    def __post_init__(self):
        lo, hi = self.dz_bounds_mm
        if not (0 < lo < hi and np.isfinite([lo, hi, self.dz_mm]).all() and lo <= self.dz_mm <= hi):
            raise ValueError('Invalid inter-plane spacing or bounds (mm)')

    def calibrated(self, value, method):
        return replace(self, dz_mm=float(value), version=str(method) + ':' + format(float(value), '.9g'))


def matrix_array(value):
    if hasattr(value, 'GetElement'):
        return np.array([[value.GetElement(r, c) for c in range(4)] for r in range(4)], float)
    return np.asarray(value, float).copy()


def validate_rigid(value, label='transform', tolerance=1e-5):
    a = matrix_array(value)
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise ValueError(label + ': expected a finite 4x4 matrix')
    if not np.allclose(a[3], [0, 0, 0, 1], atol=tolerance, rtol=0):
        raise ValueError(label + ': invalid homogeneous last row')
    r = a[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=tolerance, rtol=0) or abs(np.linalg.det(r) - 1) > tolerance:
        raise ValueError(label + ': rotation must be proper orthonormal (det=+1)')
    return a


def platform_pose(state, geometry=None):
    geometry = geometry or GeometryConfig()
    q = np.asarray(state, float).reshape(4)
    if not np.isfinite(q).all():
        raise ValueError('Nonfinite axis state')
    # Shortest rotation takes +z to the direction from the lower sleeve to the upper.
    z = np.array([q[2] - q[0], q[3] - q[1], geometry.dz_mm])
    z /= np.linalg.norm(z)
    v = np.cross([0., 0., 1.], z)
    k = np.array([[0., -v[2], v[1]], [v[2], 0., -v[0]], [-v[1], v[0], 0.]])
    t = np.eye(4)
    t[:3, :3] = np.eye(3) + k + k @ k / (1. + z[2])
    t[:3, 3] = [q[2], q[3], 0.]
    return t


def base_frame_from_pose(A, X, B):
    return validate_rigid(validate_rigid(A, 'A') @ np.linalg.inv(validate_rigid(X, 'X'))
                          @ np.linalg.inv(validate_rigid(B, 'B')), 'Y')


def numerical_jacobian(function, point, bounds=None, step=1e-5):
    x = np.asarray(point, float).reshape(-1)
    lo, hi = (np.full_like(x, -np.inf), np.full_like(x, np.inf)) if bounds is None else bounds
    lo, hi = np.broadcast_to(lo, x.shape), np.broadcast_to(hi, x.shape)
    out = []
    for i, value in enumerate(x):
        h = step * max(1., abs(value))
        a, b = x.copy(), x.copy()
        a[i], b[i] = max(lo[i], value - h), min(hi[i], value + h)
        if b[i] <= a[i]:
            raise ValueError('No finite-difference interval')
        out.append((np.asarray(function(b)).reshape(-1) - np.asarray(function(a)).reshape(-1)) / (b[i] - a[i]))
    return np.column_stack(out)


def jacobian_diagnostics(jacobian, rtol=1e-7):
    j = np.asarray(jacobian, float)
    if j.ndim != 2 or not np.isfinite(j).all() or j.shape[1] == 0:
        raise ValueError('Invalid calibration Jacobian')
    scale = np.linalg.norm(j, axis=0)
    normalized = j / np.maximum(scale, 1e-15)
    s = np.linalg.svd(normalized, compute_uv=False)
    rank = int(np.sum(s > max(float(s[0]) * rtol, 1e-12))) if len(s) else 0
    full = rank == j.shape[1] and np.all(scale > 1e-10)
    return {'rank': rank, 'parameter_count': int(j.shape[1]), 'identifiable': bool(full),
            'singular_values_normalized': s.tolist(), 'column_norms': scale.tolist(),
            'condition_normalized': float(s[0] / s[-1]) if full else None,
            'relative_rank_tolerance': float(rtol)}


def _pose(parameters):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_rotvec(parameters[:3]).as_matrix()
    t[:3, 3] = parameters[3:6]
    return t


def _parameters(matrix):
    return np.r_[Rotation.from_matrix(matrix[:3, :3]).as_rotvec(), matrix[:3, 3]]


def closure_metrics(A, B, X, Y):
    if len(A) != len(B) or not len(A):
        raise ValueError('Closure requires paired nonempty poses')
    X, Y = validate_rigid(X), validate_rigid(Y)
    trans, angles = [], []
    for a, b in zip(A, B):
        a, b = validate_rigid(a), validate_rigid(b)
        predicted = Y @ b @ X
        trans.append(float(np.linalg.norm(a[:3, 3] - predicted[:3, 3])))
        angles.append(float(np.degrees(Rotation.from_matrix(predicted[:3, :3].T @ a[:3, :3]).magnitude())))
    return {'count': len(trans), 'translation_rmse_mm': float(np.sqrt(np.mean(np.square(trans)))),
            'translation_max_mm': max(trans), 'rotation_rmse_deg': float(np.sqrt(np.mean(np.square(angles)))),
            'rotation_max_deg': max(angles)}


def solve_calibration(A, B, heldout_A=None, heldout_B=None):
    A, B = [validate_rigid(x, 'A') for x in A], [validate_rigid(x, 'B') for x in B]
    if len(A) != len(B) or len(A) < 5:
        raise ValueError('Full-pose calibration requires at least five paired poses')
    # C X = X D. Align relative-rotation vectors to initialize R_X.
    va, vb = [], []
    for i in range(len(A)):
        for j in range(i):
            c, d = np.linalg.inv(B[j]) @ B[i], np.linalg.inv(A[j]) @ A[i]
            vb.append(Rotation.from_matrix(c[:3, :3]).as_rotvec())
            va.append(Rotation.from_matrix(d[:3, :3]).as_rotvec())
    va, vb = np.asarray(va), np.asarray(vb)
    if np.linalg.matrix_rank(va, tol=1e-5) < 2 or np.linalg.matrix_rank(vb, tol=1e-5) < 2:
        raise ValueError('Insufficient independent rotation axes; translation-only data are not identifiable')
    u, _, vt = np.linalg.svd(vb.T @ va)
    rx = u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt
    ry = Rotation.from_matrix(np.asarray([a[:3, :3] @ rx.T @ b[:3, :3].T for a, b in zip(A, B)])).mean().as_matrix()
    lhs = np.vstack([np.column_stack([ry @ b[:3, :3], np.eye(3)]) for b in B])
    rhs = np.concatenate([a[:3, 3] - ry @ b[:3, 3] for a, b in zip(A, B)])
    if np.linalg.matrix_rank(lhs) < 6:
        raise ValueError('Unobservable tool/base translation')
    tx, ty = np.split(np.linalg.lstsq(lhs, rhs, rcond=None)[0], 2)
    initial = np.r_[Rotation.from_matrix(rx).as_rotvec(), tx, Rotation.from_matrix(ry).as_rotvec(), ty]

    def residual(p):
        x, y = _pose(p[:6]), _pose(p[6:])
        rows = []
        for a, b in zip(A, B):
            predicted = y @ b @ x
            rows.extend(a[:3, 3] - predicted[:3, 3])
            rows.extend(30. * Rotation.from_matrix(predicted[:3, :3].T @ a[:3, :3]).as_rotvec())
        return np.asarray(rows)

    fit = least_squares(residual, initial, x_scale='jac', max_nfev=2000,
                        ftol=1e-11, xtol=1e-11, gtol=1e-11)
    diagnostic = jacobian_diagnostics(numerical_jacobian(residual, fit.x))
    if not fit.success or not diagnostic['identifiable']:
        raise ValueError('Full-pose calibration failed or is rank deficient')
    X, Y = validate_rigid(_pose(fit.x[:6]), 'X'), validate_rigid(_pose(fit.x[6:]), 'Y')
    if bool(heldout_A) != bool(heldout_B):
        raise ValueError('Both heldout pose lists are required')
    return {'X': X, 'Y': Y, 'method': 'relative_rotation_initialization_scipy_se3_refinement_v1',
            'diagnostics': diagnostic, 'validation_status': 'numeric_validated',
            'training': closure_metrics(A, B, X, Y),
            'heldout': closure_metrics(heldout_A, heldout_B, X, Y) if heldout_A else None}


def refine_position_calibration(states, positions, geometry, X, Y):
    X, Y = validate_rigid(X, 'X'), validate_rigid(Y, 'Y')
    states, positions = np.asarray(states, float).reshape(-1, 4), np.asarray(positions, float).reshape(-1, 3)
    if len(states) != len(positions) or len(states) < 5 or not np.isfinite(positions).all():
        raise ValueError('Invalid position-refinement data')
    initial = np.r_[geometry.dz_mm, X[:3, 3], Rotation.from_matrix(Y[:3, :3]).as_rotvec(), Y[:3, 3]]
    lower, upper = np.full(10, -np.inf), np.full(10, np.inf)
    lower[0], upper[0] = geometry.dz_bounds_mm

    def unpack(p):
        x = X.copy(); x[:3, 3] = p[1:4]
        y = _pose(np.r_[p[4:7], p[7:10]])
        return geometry.calibrated(p[0], 'position_refinement_fixed_tool_rotation'), x, y

    def residual(p):
        g, x, y = unpack(p)
        return np.concatenate([(y @ platform_pose(q, g) @ x)[:3, 3] - a for q, a in zip(states, positions)])

    fit = least_squares(residual, initial, bounds=(lower, upper), x_scale='jac', max_nfev=2000)
    diagnostic = jacobian_diagnostics(numerical_jacobian(residual, fit.x, bounds=(lower, upper)))
    if not fit.success or not diagnostic['identifiable']:
        raise ValueError('Position-only refinement has insufficient excitation for its ten parameters')
    g, x, y = unpack(fit.x)
    return {'geometry': g, 'X': x, 'Y': y, 'diagnostics': diagnostic,
            'position_rmse_mm': float(np.sqrt(np.mean(np.sum(residual(fit.x).reshape(-1, 3) ** 2, axis=1)))),
            'fixed_tool_rotation': True, 'sample_count': len(states)}


def register_points(model, target, check_model=None, check_target=None):
    a, b = np.asarray(model, float), np.asarray(target, float)
    if a.ndim != 2 or a.shape[1:] != (3,) or a.shape != b.shape or len(a) < 3 or not np.isfinite([a, b]).all():
        raise ValueError('Registration needs at least three finite paired 3D points')
    ac, bc = a - a.mean(0), b - b.mean(0)
    if np.linalg.matrix_rank(ac, tol=1e-6) < 2 or np.linalg.matrix_rank(bc, tol=1e-6) < 2:
        raise ValueError('Registration points are coincident or collinear')
    u, _, vt = np.linalg.svd(ac.T @ bc)
    rotation = vt.T @ np.diag([1., 1., np.linalg.det(vt.T @ u.T)]) @ u.T
    matrix = np.eye(4); matrix[:3, :3] = rotation; matrix[:3, 3] = b.mean(0) - rotation @ a.mean(0)
    errors = np.linalg.norm(a @ rotation.T + matrix[:3, 3] - b, axis=1)
    independent = None
    if check_model is not None or check_target is not None:
        c, d = np.asarray(check_model, float), np.asarray(check_target, float)
        if c.ndim != 2 or c.shape[1:] != (3,) or c.shape != d.shape or not len(c) or not np.isfinite([c, d]).all():
            raise ValueError('Independent check points must be finite paired 3D points')
        for point in c:
            if np.any(np.linalg.norm(a - point, axis=1) < 1e-6):
                raise ValueError('Independent check point reuses a fitted model point')
        e = np.linalg.norm(c @ rotation.T + matrix[:3, 3] - d, axis=1)
        independent = {'count': len(c), 'check_point_rmse_mm': float(np.sqrt(np.mean(e**2))),
                       'check_point_max_mm': float(e.max())}
    return {'matrix': validate_rigid(matrix), 'FRE_mm': float(np.sqrt(np.mean(errors**2))),
            'point_count': len(a), 'fit_errors_mm': errors.tolist(), 'independent_check': independent}


def calibration_document(X, Y, geometry, metadata):
    return {'schema_version': 2, 'convention': 'A=Y@B(q)@X', 'units': 'mm',
            'X': {'direction': 'Tip_to_Platform', 'pose_notation':'T_Platform_Tip', 'matrix': validate_rigid(X, 'X').tolist()},
            'Y': None if Y is None else {'direction': 'Base_to_World', 'matrix': validate_rigid(Y, 'Y').tolist()},
            'geometry': asdict(geometry), 'metadata': dict(metadata)}


def calibration_ready(status, metadata=None):
    """Return readiness without treating an operator override as measured accuracy.

    The existing numeric/physical statuses retain their meaning.  A fixed-tool
    reference has a separate status and requires two explicit provenance flags.
    This check does not certify physical calibration accuracy.
    """
    if status in ('numeric_validated', 'physical_validated'):
        return True
    metadata = metadata or {}
    return bool(status == 'operator_fixed_tool'
                and metadata.get('tool_validation_bypassed') is True
                and metadata.get('tool_reference_mode') == 'operator_fixed_tool')


def fixed_tool_reference_hash(X, geometry):
    """Hash X and dz identically to the runtime tool-calibration signature."""
    x = validate_rigid(X, 'fixed tool X')
    dz_mm = geometry.dz_mm if isinstance(geometry, GeometryConfig) else float(geometry)
    if not np.isfinite(dz_mm) or dz_mm <= 0:
        raise ValueError('Fixed tool spacing must be finite and positive (mm)')
    payload = np.asarray(np.r_[x.reshape(16), dz_mm], dtype='<f8').tobytes()
    return hashlib.sha256(payload).hexdigest()[:16]


def parse_fixed_tool_reference(data):
    """Read an explicit operator-supplied X without a physical-accuracy test.

    This only validates document structure, finite rigid-transform arithmetic,
    and the positive inter-plane spacing.  It does not infer or supply Y.
    ``enabled: false`` disables the override and returns ``None``.
    """
    if not isinstance(data, dict):
        raise ValueError('Fixed tool reference must be a JSON object')
    if data.get('enabled') is False:
        return None
    if data.get('enabled') is not True:
        raise ValueError('Fixed tool reference requires enabled=true or false')
    if data.get('mode') != 'operator_fixed_tool':
        raise ValueError('Fixed tool reference mode must be operator_fixed_tool')
    if data.get('units', 'mm') != 'mm':
        raise ValueError('Fixed tool reference units must be mm')
    x_document = data.get('X')
    if not isinstance(x_document, dict) or x_document.get('direction') != 'Tip_to_Platform':
        raise ValueError('Fixed tool X direction must be Tip_to_Platform')
    # matrix is the schema-2 spelling; matrix4x4 is accepted for standalone
    # operator reference documents. Both must be explicit 4x4 arrays.
    x_value = x_document.get('matrix', x_document.get('matrix4x4'))
    if x_value is None:
        raise ValueError('Fixed tool X requires a 4x4 matrix')
    x = validate_rigid(x_value, 'fixed tool X')
    if not isinstance(data.get('geometry'), dict) or 'dz_mm' not in data['geometry']:
        raise ValueError('Fixed tool reference requires explicit geometry.dz_mm')
    try:
        geometry = GeometryConfig(**data['geometry'])
    except (TypeError, ValueError) as error:
        raise ValueError('Invalid fixed tool reference geometry: ' + str(error)) from error
    if not isinstance(data.get('metadata'), dict):
        raise ValueError('Fixed tool reference requires explicit override metadata')
    metadata = dict(data['metadata'])
    if metadata.get('tool_validation_bypassed') is not True:
        raise ValueError('Fixed tool reference requires tool_validation_bypassed=true')
    if metadata.get('tool_reference_mode', 'operator_fixed_tool') != 'operator_fixed_tool':
        raise ValueError('Conflicting fixed tool reference metadata mode')
    # Always preserve the distinction from an experimentally validated X.
    metadata.update(tool_reference_mode='operator_fixed_tool',
                    validation_status='operator_fixed_tool',
                    acceptance='operator_supplied_no_physical_validation')
    return dict(X=x, geometry=geometry, metadata=metadata,
                tool_reference_hash=fixed_tool_reference_hash(x, geometry))


def parse_calibration_document(data, geometry=None):
    geometry = geometry or GeometryConfig()
    legacy = data.get('schema_version') != 2
    if not legacy:
        if data.get('convention') != 'A=Y@B(q)@X' or data.get('units') != 'mm':
            raise ValueError('Calibration convention or units do not match')
        if data['X'].get('direction') != 'Tip_to_Platform':
            raise ValueError('Incorrect X direction')
        if data.get('Y') is not None and data['Y'].get('direction') != 'Base_to_World':
            raise ValueError('Incorrect Y direction')
        x = validate_rigid(data['X']['matrix'], 'X')
        y = None if data.get('Y') is None else validate_rigid(data['Y']['matrix'], 'Y')
        g = GeometryConfig(**data['geometry'])
        meta = dict(data.get('metadata', {})); status = str(meta.get('validation_status', 'unverified'))
        ready = calibration_ready(status, meta)
    else:
        value = data.get('matrix', data.get('base_to_tip', data.get('base_to_tip_matrix')))
        if value is None:
            raise ValueError('Legacy calibration has no explicit matrix; no direction guess is made')
        # Older files store the 4x4 matrix as sixteen row-major entries.
        # Decode only that documented layout, then apply the same rigid checks.
        value = matrix_array(value)
        if value.shape == (16,):
            value = value.reshape(4, 4)
        x, y, g = validate_rigid(value, 'legacy X'), None, geometry
        if 'dz' in data:
            g = geometry.calibrated(float(data['dz']), 'legacy_import_unverified')
        meta, status, ready = dict(data), 'legacy_unverified', False
    return dict(X=x, Y=y, geometry=g, metadata=meta, validation_status=status, ready=ready, legacy=legacy,
                tool_validation_bypassed=meta.get('tool_validation_bypassed') is True,
                tool_reference_mode=str(meta.get('tool_reference_mode', '')))


def atomic_save_calibration(path, document):
    # Validate before replacing anything; a failed serialization leaves the original intact.
    parse_calibration_document(document)
    raw = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    backup = None
    try:
        with os.fdopen(handle, 'wb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        if path.exists():
            backup = str(path) + '.backup-' + str(time.time_ns())
            shutil.copy2(path, backup)
        os.replace(temporary, path)
        return backup
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
