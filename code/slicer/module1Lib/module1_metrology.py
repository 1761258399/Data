"""Independent metrology and predeclared study analysis; no Slicer/device access.

Coordinates are mm in World, angles are degrees, and host times are monotonic
seconds. An independent instrument still has to supply real measurements.
Clock documents retain their measurement evidence and are re-fitted on load.
Output directories and every published artifact are exclusively created.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np


def _json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def document_digest(value):
    """Canonical SHA256, also suitable for freezing a statistics plan in a journal."""
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_new(path, value):
    """Publish a complete JSON by an exclusive hard-link; never replace a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _json_bytes(value) + b'\n'
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=str(path.parent))
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return str(path)


def _read_csv(path, required=(), allow_empty=False):
    with open(path, encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if len(reader.fieldnames or []) != len(set(reader.fieldnames or [])):
            raise ValueError('CSV has duplicate column names: ' + str(path))
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError('CSV missing fields: ' + ', '.join(sorted(set(required) - set(reader.fieldnames or []))))
        rows = list(reader)
        if any(None in row for row in rows):
            raise ValueError('CSV row has more cells than its header: ' + str(path))
        rows = [{key: ('' if value is None else value) for key, value in row.items()} for row in rows]
    if not rows and not allow_empty:
        raise ValueError('CSV has no measurements: ' + str(path))
    return rows


def _new_csv(path, rows, fields=None):
    rows = list(rows)
    fields = fields or (list(rows[0]) if rows else ['RunId'])
    # Directory is new and not shared with another report; the exclusive link
    # additionally makes publication of each CSV atomic to readers.
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', dir=str(path.parent))
    try:
        with os.fdopen(descriptor, 'w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _config(value):
    if isinstance(value, (str, os.PathLike)):
        with open(value, encoding='utf-8-sig') as stream:
            result = json.load(stream)
    else:
        result = json.loads(_json_bytes(value).decode('utf-8'))
    if not isinstance(result, dict):
        raise ValueError('Configuration must be an object')
    return result


def _number(value, name, minimum=None, strictly_positive=False):
    try:
        result = float(value)
    except (ValueError, TypeError):
        raise ValueError(name + ' must be finite')
    if (not math.isfinite(result) or (minimum is not None and result < minimum)
            or (strictly_positive and result <= 0)):
        raise ValueError(name + ' is outside its valid range')
    return result


class ClockMapping:
    """A measured mapping, never a relabelled receive timestamp.

    ``device_exposure`` mappings need paired host observations of the same
    exposure (hardware trigger or independent exposure observation). Host
    receipt samples are not that evidence. A receive-latency mapping instead
    needs independently observed exposure and receive times, and returns an
    *interval*, not an asserted exact exposure instant. Both modes stop at
    their declared validity range and report the retained evidence digest.
    """
    UNITS = {'s': 1., 'ms': .001, 'us': .000001, 'ns': .000000001}
    EXPOSURE_KINDS = ('hardware_trigger', 'independent_exposure_observation')

    def __init__(self, document, parameters):
        self._document = document
        self.parameters = parameters
        self.mapping_digest = document_digest(document)

    @classmethod
    def fit_affine(cls, device_timestamps, host_observations_s, *, device_unit,
                   host_observation_uncertainty_s, observation_source,
                   timestamp_semantics, observation_kind,
                   rate_tolerance_ppm, ticks_per_second=None,
                   max_uncertainty_s=None, evidence_ids=None, stability_certificate=None):
        """Fit host_s = slope * device_time + intercept using actual exposures.

        Uncertainty is the maximum absolute calibration residual plus the
        largest supplied host observation bound. It is an empirical bound
        over the measured range, not a probabilistic coverage guarantee.
        Mapping outside that range is rejected (no silent extrapolation).
        """
        if timestamp_semantics != 'device_exposure' or observation_kind not in cls.EXPOSURE_KINDS:
            raise ValueError('Affine sync requires actual device exposure timestamps and independent exposure observations')
        if not str(observation_source).strip():
            raise ValueError('Describe the actual synchronization instrument/trigger source')
        x = np.asarray(device_timestamps, dtype=float)
        y = np.asarray(host_observations_s, dtype=float)
        u = np.asarray(host_observation_uncertainty_s, dtype=float)
        if u.ndim == 0:
            u = np.full(x.shape, float(u))
        if (x.ndim != 1 or y.shape != x.shape or u.shape != x.shape or len(x) < 3
                or not np.isfinite(np.r_[x, y, u]).all() or np.any(u < 0)
                or np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0)):
            raise ValueError('Need at least 3 finite, strictly increasing exposure pairs and nonnegative uncertainty bounds')
        if device_unit == 'ticks':
            expected_slope = 1. / _number(ticks_per_second, 'ticks_per_second', strictly_positive=True)
        elif device_unit in cls.UNITS:
            expected_slope = cls.UNITS[device_unit]
        else:
            raise ValueError('device_unit must be s, ms, us, ns, or ticks')
        tolerance = _number(rate_tolerance_ppm, 'rate_tolerance_ppm', minimum=0)
        xc = x - x.mean()
        slope = float(np.dot(xc, y - y.mean()) / np.dot(xc, xc))
        intercept = float(y.mean() - slope * x.mean())
        rate_error = abs(slope / expected_slope - 1.) * 1e6
        if slope <= 0 or rate_error > tolerance:
            raise ValueError('Clock rate disagrees with declared device units/rate tolerance')
        residuals = y - (slope * x + intercept)
        uncertainty = float(np.max(np.abs(residuals)) + np.max(u))
        limit = None if max_uncertainty_s is None else _number(max_uncertainty_s, 'max_uncertainty_s', minimum=0)
        ids = list(evidence_ids) if evidence_ids is not None else [str(i + 1) for i in range(len(x))]
        if len(ids) != len(x) or len(set(ids)) != len(ids) or any(not str(v).strip() for v in ids):
            raise ValueError('Exposure evidence IDs must be unique and nonempty')
        document = dict(schema_version=1, mode='device_affine', timestamp_semantics=timestamp_semantics,
            device_unit=device_unit, ticks_per_second=ticks_per_second,
            observation_source=str(observation_source), observation_kind=observation_kind,
            rate_tolerance_ppm=tolerance, max_uncertainty_s=limit,
            evidence=[dict(EvidenceId=str(identifier), DeviceExposureTime=float(a),
                           HostExposureMonoTime=float(b), HostObservationUncertaintyS=float(c))
                      for identifier, a, b, c in zip(ids, x, y, u)])
        parameters = dict(slope_host_s_per_device_unit=slope, intercept_host_s=intercept,
            residual_rms_s=float(np.sqrt(np.mean(residuals ** 2))), max_residual_s=float(np.max(np.abs(residuals))),
            uncertainty_s=uncertainty, device_valid_range=[float(x[0]), float(x[-1])],
            host_valid_range_s=[float(y[0] - u[0]), float(y[-1] + u[-1])],
            rate_error_ppm=rate_error, max_uncertainty_s=limit)
        if stability_certificate is not None:
            certificate = _config(stability_certificate)
            required = {'calibration_id','observation_source','evidence_path','evidence_sha256',
                        'host_valid_range_s','max_relative_drift_ppm','bound_semantics'}
            if set(certificate) != required or certificate['bound_semantics'] != 'absolute_rate_error_relative_to_fitted_clock':
                raise ValueError('Clock stability certificate must explicitly bound rate error relative to the fitted clock')
            for key in ('calibration_id','observation_source','evidence_path','evidence_sha256'):
                if not str(certificate[key]).strip():
                    raise ValueError('Clock stability certificate lacks independent provenance: '+key)
            evidence = Path(certificate['evidence_path']).resolve()
            if _file_hash(evidence) != certificate['evidence_sha256']:
                raise ValueError('Independent clock stability evidence SHA256 differs')
            certificate['evidence_path'] = str(evidence)
            extent = list(map(float,certificate['host_valid_range_s']))
            if len(extent)!=2 or not np.isfinite(extent).all() or extent[0]>y[0] or extent[1]<y[-1]:
                raise ValueError('Certificate validity must finitely cover the measured exposure calibration')
            if limit is None:
                raise ValueError('Live clock certificate requires an explicit maximum exposure uncertainty')
            certificate['max_relative_drift_ppm'] = _number(certificate['max_relative_drift_ppm'], 'max_relative_drift_ppm',minimum=0)
            certificate['host_valid_range_s'] = extent
            document['stability_certificate'] = certificate
            parameters['certified_host_valid_range_s'] = extent
            parameters['max_relative_drift_ppm'] = certificate['max_relative_drift_ppm']
        return cls(document, parameters)

    @classmethod
    def from_exposure_pairs_csv(cls, path, *, device_unit, observation_source,
                                observation_kind, rate_tolerance_ppm,
                                ticks_per_second=None, max_uncertainty_s=None, stability_certificate=None):
        rows = _read_csv(path, ['EvidenceId', 'DeviceExposureTime', 'HostExposureMonoTime',
                                'HostObservationUncertaintyS', 'TimestampSemantics'])
        if any(r['TimestampSemantics'] != 'device_exposure' for r in rows):
            raise ValueError('Every timestamp must document device_exposure semantics')
        return cls.fit_affine([r['DeviceExposureTime'] for r in rows],
            [r['HostExposureMonoTime'] for r in rows], device_unit=device_unit,
            host_observation_uncertainty_s=[r['HostObservationUncertaintyS'] for r in rows],
            observation_source=observation_source, timestamp_semantics='device_exposure',
            observation_kind=observation_kind, rate_tolerance_ppm=rate_tolerance_ppm,
            ticks_per_second=ticks_per_second, max_uncertainty_s=max_uncertainty_s,
            evidence_ids=[r['EvidenceId'] for r in rows], stability_certificate=stability_certificate)

    @classmethod
    def from_receive_latency_evidence(cls, path, *, observation_source,
                                      observation_kind, margin_s, max_uncertainty_s,
                                      valid_host_range_s=None):
        rows = _read_csv(path, ['EvidenceId', 'HostExposureMonoTime', 'HostReceiveMonoTime', 'TimeUncertaintyS'])
        return cls._receive_from_rows(rows, observation_source=observation_source,
            observation_kind=observation_kind, margin_s=margin_s,
            max_uncertainty_s=max_uncertainty_s, valid_host_range_s=valid_host_range_s)

    @classmethod
    def _receive_from_rows(cls, rows, *, observation_source, observation_kind,
                            margin_s, max_uncertainty_s, valid_host_range_s=None):
        if observation_kind not in cls.EXPOSURE_KINDS or not str(observation_source).strip():
            raise ValueError('Receive latency requires independently measured actual exposures')
        if len(rows) < 3:
            raise ValueError('At least 3 independently measured latency samples are required')
        ids = [str(r['EvidenceId']) for r in rows]
        if len(set(ids)) != len(ids) or any(not v.strip() for v in ids):
            raise ValueError('Latency evidence IDs must be unique and nonempty')
        values = np.asarray([[r[k] for k in ('HostExposureMonoTime', 'HostReceiveMonoTime', 'TimeUncertaintyS')]
                             for r in rows], float)
        if (not np.isfinite(values).all() or np.any(values[:, 2] < 0)
                or np.any(values[:, 1] < values[:, 0]) or np.any(np.diff(values[:, 1]) <= 0)):
            raise ValueError('Latency evidence requires finite ordered receives after actual exposures')
        margin = _number(margin_s, 'margin_s', minimum=0)
        limit = _number(max_uncertainty_s, 'max_uncertainty_s', minimum=0)
        measured_range = [float(values[0, 1]), float(values[-1, 1])]
        valid_range = measured_range if valid_host_range_s is None else list(map(float, valid_host_range_s))
        if (len(valid_range) != 2 or not np.isfinite(valid_range).all() or valid_range[0] >= valid_range[1]
                or valid_range[0] < measured_range[0] or valid_range[1] > measured_range[1]):
            raise ValueError('Latency validity must be inside the range covered by real measured receive evidence')
        latency = values[:, 1] - values[:, 0]
        lower = max(0., float(np.min(latency - values[:, 2])) - margin)
        upper = float(np.max(latency + values[:, 2])) + margin
        document = dict(schema_version=1, mode='receive_latency_bound', timestamp_semantics='host_receive',
            observation_source=str(observation_source), observation_kind=observation_kind,
            margin_s=margin, max_uncertainty_s=limit, valid_host_range_s=valid_range,
            evidence=[dict(EvidenceId=i, HostExposureMonoTime=float(v[0]),
                           HostReceiveMonoTime=float(v[1]), TimeUncertaintyS=float(v[2])) for i, v in zip(ids, values)])
        return cls(document, dict(latency_lower_s=lower, latency_upper_s=upper,
            uncertainty_s=(upper - lower) / 2., host_valid_range_s=valid_range,
            max_uncertainty_s=limit, evidence_scope='empirical_measured_envelope_plus_declared_margin_no_extrapolation'))

    def to_document(self):
        result = json.loads(_json_bytes(self._document).decode('utf-8'))
        result['fit_summary'] = self.parameters.copy()
        result['mapping_digest'] = self.mapping_digest
        return result

    @classmethod
    def from_document(cls, document):
        document = _config(document)
        if document.get('schema_version') != 1:
            raise ValueError('Unsupported clock evidence schema')
        rows = document.get('evidence', [])
        if document.get('mode') == 'device_affine':
            mapping = cls.fit_affine([r['DeviceExposureTime'] for r in rows],
                [r['HostExposureMonoTime'] for r in rows], device_unit=document['device_unit'],
                host_observation_uncertainty_s=[r['HostObservationUncertaintyS'] for r in rows],
                observation_source=document['observation_source'],
                timestamp_semantics=document['timestamp_semantics'], observation_kind=document['observation_kind'],
                rate_tolerance_ppm=document['rate_tolerance_ppm'], ticks_per_second=document.get('ticks_per_second'),
                max_uncertainty_s=document.get('max_uncertainty_s'), evidence_ids=[r['EvidenceId'] for r in rows],
                stability_certificate=document.get('stability_certificate'))
        elif document.get('mode') == 'receive_latency_bound' and document.get('timestamp_semantics') == 'host_receive':
            mapping = cls._receive_from_rows(rows, observation_source=document['observation_source'],
                observation_kind=document['observation_kind'], margin_s=document['margin_s'],
                max_uncertainty_s=document['max_uncertainty_s'], valid_host_range_s=document['valid_host_range_s'])
        else:
            raise ValueError('Clock mode/semantics must explicitly identify exposure or measured receive latency')
        if document.get('mapping_digest') and document['mapping_digest'] != mapping.mapping_digest:
            raise ValueError('Clock evidence digest changed')
        return mapping

    def map_exposure(self, device_time=None, receive_time=None, now=None):
        result = dict(capture_host_s=None, lower_host_s=None, upper_host_s=None,
            uncertainty_s=self.parameters['uncertainty_s'], valid=False, reason='',
            mapping_digest=self.mapping_digest, clock_mode=self._document['mode'])
        p = self.parameters
        try:
            receive = _number(receive_time, 'receive_time') if receive_time is not None else None
            if self._document['mode'] == 'device_affine':
                device = _number(device_time, 'device_time')
                capture = p['slope_host_s_per_device_unit'] * device + p['intercept_host_s']
                uncertainty = p['uncertainty_s']
                if not p['device_valid_range'][0] <= device <= p['device_valid_range'][1]:
                    extent=p.get('certified_host_valid_range_s')
                    if extent is None or not extent[0]<=capture<=extent[1]:
                        result['reason'] = 'device_exposure_outside_measured_clock_range'
                        return result
                    distance=max(p['host_valid_range_s'][0]-capture, capture-p['host_valid_range_s'][1], 0.)
                    uncertainty += distance*p['max_relative_drift_ppm']*1e-6
                    result['uncertainty_s']=uncertainty
                    result['bound_scope']='conditional_on_independent_clock_stability_certificate'
                lower, upper = capture - uncertainty, capture + uncertainty
            else:
                if receive is None or not p['host_valid_range_s'][0] <= receive <= p['host_valid_range_s'][1]:
                    result['reason'] = 'receive_outside_measured_latency_range'
                    return result
                lower = receive - p['latency_upper_s']
                upper = receive - p['latency_lower_s']
                capture = (lower + upper) / 2.
            result.update(capture_host_s=float(capture), lower_host_s=float(lower), upper_host_s=float(upper))
            if p.get('max_uncertainty_s') is not None and result['uncertainty_s'] > p['max_uncertainty_s']:
                result['reason'] = 'measured_exposure_uncertainty_exceeds_declared_limit'
            elif receive is not None and lower > receive:
                result['reason'] = 'exposure_after_receive_inconsistent_clocks'
            elif now is not None and upper > _number(now, 'now'):
                result['reason'] = 'exposure_interval_extends_after_current_host_time'
            else:
                result.update(valid=True, reason='measured_exposure_interval')
        except (ValueError, TypeError):
            result['reason'] = 'missing_or_nonfinite_timestamp'
        return result


def build_clock_mapping_from_csv(path, config):
    """Construct retained evidence for the GUI; every physical bound is explicit."""
    cfg=_config(config)
    mode=cfg.pop('mode',None)
    if mode=='device_affine':
        if isinstance(cfg.get('stability_certificate'),str):
            cert_path=Path(cfg['stability_certificate'])
            if not cert_path.is_absolute() and isinstance(config,(str,os.PathLike)):
                cert_path=Path(config).resolve().parent/cert_path
            certificate=_config(str(cert_path))
            evidence=Path(certificate.get('evidence_path',''))
            if not evidence.is_absolute():
                certificate['evidence_path']=str((cert_path.resolve().parent/evidence).resolve())
            cfg['stability_certificate']=certificate
        return ClockMapping.from_exposure_pairs_csv(path,**cfg).to_document()
    if mode=='receive_latency_bound':
        return ClockMapping.from_receive_latency_evidence(path,**cfg).to_document()
    raise ValueError('Clock configuration mode must be device_affine or receive_latency_bound')


CALIBRATION_MEASUREMENT_FIELDS = ['MeasurementId', 'SessionId', 'CalibrationId', 'PointId', 'Role', 'Repeat',
    'HostMonoTime', 'ExpectedX', 'ExpectedY', 'ExpectedZ', 'MeasuredX', 'MeasuredY', 'MeasuredZ',
    'PositionUncertaintyMm', 'TimeUncertaintyS', 'ReferenceSystem', 'ReferenceFrame', 'IndependentReference']


def _error_summary(rows):
    values = np.asarray([r['PositionError_mm'] for r in rows], float)
    guarded = np.asarray([r['GuardedPositionError_mm'] for r in rows], float)
    return dict(measurements=len(rows), position_mean_mm=float(np.mean(values)),
        position_rmse_mm=float(np.sqrt(np.mean(values ** 2))), position_max_mm=float(values.max()),
        guarded_position_rmse_mm=float(np.sqrt(np.mean(guarded ** 2))), guarded_position_max_mm=float(guarded.max()),
        max_position_uncertainty_mm=max(r['PositionUncertainty_mm'] for r in rows))


def calibration_acceptance_report(measurement_csv, config, output_directory):
    """E1 independent checkpoints/endpoints and repeated physical calibrations.

    Required CSV fields are CALIBRATION_MEASUREMENT_FIELDS. Role is one of
    heldout_pose/checkpoint/corner/endpoint. Expected and measured positions
    are in the same independent World frame; expected points cannot be fitted
    using these validation observations. Optional directions use ExpectedDirX
    and MeasuredDirX (and Y/Z), with AngleUncertaintyDeg.

    Config must explicitly supply acceptance criteria. Missing criteria leave
    acceptance 'not_evaluated'. Uncertainty treatment must be 'add_bound' or
    'reported_only'; the former requires instrument uncertainty to be a bound.
    """
    source_digest = _file_hash(measurement_csv)
    cfg = _config(config)
    guard = cfg.get('uncertainty_treatment')
    if guard not in ('add_bound', 'reported_only'):
        raise ValueError('Predeclare uncertainty_treatment: add_bound or reported_only')
    if guard == 'add_bound' and cfg.get('uncertainty_semantics') != 'absolute_bound':
        raise ValueError('Adding uncertainty for acceptance requires absolute_bound semantics')
    rows = _read_csv(measurement_csv, CALIBRATION_MEASUREMENT_FIELDS)
    measured = []
    ids = set()
    repetition_keys = set()
    directions = ['ExpectedDir' + a for a in 'XYZ'] + ['MeasuredDir' + a for a in 'XYZ']
    for row in rows:
        if (row['MeasurementId'] in ids or not row['MeasurementId'] or not row['SessionId']
                or not row['CalibrationId'] or not row['PointId'] or row['IndependentReference'] != '1'
                or row['ReferenceFrame'] != 'World' or not row['ReferenceSystem'].strip()
                or row['Role'] not in ('heldout_pose', 'checkpoint', 'corner', 'endpoint')):
            raise ValueError('Independent calibration measurements need unique IDs, session/calibration/point IDs and World provenance')
        ids.add(row['MeasurementId'])
        key = tuple(row[k] for k in ('SessionId', 'CalibrationId', 'PointId', 'Role', 'Repeat')) + (row.get('SequenceId', ''),)
        if key in repetition_keys:
            raise ValueError('Duplicate independent calibration repetition')
        repetition_keys.add(key)
        _number(row['HostMonoTime'], 'HostMonoTime')
        _number(row['TimeUncertaintyS'], 'TimeUncertaintyS', minimum=0)
        u = _number(row['PositionUncertaintyMm'], 'PositionUncertaintyMm', minimum=0)
        expected = np.asarray([row['Expected' + a] for a in 'XYZ'], float)
        actual = np.asarray([row['Measured' + a] for a in 'XYZ'], float)
        if not np.isfinite(np.r_[expected, actual]).all():
            raise ValueError('Independent coordinates must be finite')
        residual = actual - expected
        error = float(np.linalg.norm(residual))
        item = dict(MeasurementId=row['MeasurementId'], SessionId=row['SessionId'], CalibrationId=row['CalibrationId'],
            PointId=row['PointId'], Role=row['Role'], Repeat=row['Repeat'], HostMonoTime=float(row['HostMonoTime']),
            SequenceId=str(row.get('SequenceId', '')).strip(),
            ExpectedX_mm=float(expected[0]), ExpectedY_mm=float(expected[1]), ExpectedZ_mm=float(expected[2]),
            PositionError_mm=error, GuardedPositionError_mm=error + (u if guard == 'add_bound' else 0.),
            PositionUncertainty_mm=u, ResidualX_mm=float(residual[0]), ResidualY_mm=float(residual[1]),
            ResidualZ_mm=float(residual[2]), AxisAngleError_deg=None, GuardedAxisAngleError_deg=None,
            ReferenceSystem=row['ReferenceSystem'], TimeUncertainty_s=float(row['TimeUncertaintyS']))
        if all(row.get(k, '') != '' for k in directions):
            a = np.asarray([row['ExpectedDir' + c] for c in 'XYZ'], float)
            b = np.asarray([row['MeasuredDir' + c] for c in 'XYZ'], float)
            if not np.isfinite(np.r_[a, b]).all() or min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-9:
                raise ValueError('Independent directions must be finite and nonzero')
            angle = math.degrees(math.acos(np.clip(abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)), 0., 1.)))
            au = _number(row.get('AngleUncertaintyDeg'), 'AngleUncertaintyDeg', minimum=0)
            item.update(AxisAngleError_deg=angle, GuardedAxisAngleError_deg=angle + (au if guard == 'add_bound' else 0.))
        elif any(row.get(k, '') != '' for k in directions):
            raise ValueError('Supply all six independent direction coordinates or none')
        measured.append(item)
    by_calibration = {}
    by_role = {}
    for row in measured:
        by_calibration.setdefault(row['CalibrationId'], []).append(row)
        by_role.setdefault(row['Role'], []).append(row)
    repetition_groups = {}
    for row in measured:
        repetition_groups.setdefault((row['Role'], row['PointId']), []).append(row)
    repeatability = []
    for (role, point), group in repetition_groups.items():
        residuals = np.asarray([[r['Residual' + a + '_mm'] for a in 'XYZ'] for r in group])
        calibrations = len({r['CalibrationId'] for r in group})
        repeatability.append(dict(role=role, point_id=point, observations=len(group), independent_calibrations=calibrations,
            rms_about_point_mean_mm=float(np.sqrt(np.mean(np.sum((residuals - residuals.mean(axis=0)) ** 2, axis=1))))
            if len(group) > 1 else None))
    summary = _error_summary(measured)
    summary.update(sessions=len({r['SessionId'] for r in measured}), calibrations=len(by_calibration))
    criteria = cfg.get('acceptance_criteria', {})
    checks = []
    allowed = {'position_rmse_mm', 'position_max_mm', 'max_position_uncertainty_mm',
               'repeatability_rms_mm', 'axis_angle_max_deg', 'minimum_sessions', 'minimum_calibrations', 'required_roles'}
    if set(criteria) - allowed:
        raise ValueError('Unknown acceptance criteria: ' + ', '.join(sorted(set(criteria) - allowed)))
    for name, threshold in criteria.items():
        if threshold is None or threshold == '':
            continue
        if name == 'required_roles':
            if not isinstance(threshold, list) or not threshold:
                raise ValueError('required_roles must be an explicit nonempty list')
            present = sorted(by_role)
            checks.append(dict(criterion=name, required=threshold, observed=present, passed=set(threshold).issubset(present)))
            continue
        limit = _number(threshold, name, minimum=0)
        if name == 'minimum_sessions': value = summary['sessions']
        elif name == 'minimum_calibrations': value = summary['calibrations']
        elif name == 'position_rmse_mm': value = summary['guarded_position_rmse_mm']
        elif name == 'position_max_mm': value = summary['guarded_position_max_mm']
        elif name == 'max_position_uncertainty_mm': value = summary[name]
        elif name == 'axis_angle_max_deg':
            values = [r['GuardedAxisAngleError_deg'] for r in measured if r['GuardedAxisAngleError_deg'] is not None]
            value = max(values) if len(values) == len(measured) else None
        else:
            values = [r['rms_about_point_mean_mm'] for r in repeatability if r['independent_calibrations'] > 1]
            value = max(values) if len(values) == len(repeatability) else None
        passed = value is not None and (value >= limit if name.startswith('minimum_') else value <= limit)
        checks.append(dict(criterion=name, threshold=limit, observed=value, passed=bool(passed)))
    required_acceptance = {'position_rmse_mm', 'position_max_mm', 'max_position_uncertainty_mm',
        'repeatability_rms_mm', 'minimum_sessions', 'minimum_calibrations', 'required_roles'}
    missing_criteria = sorted(required_acceptance - {k for k, v in criteria.items() if v is not None and v != ''})
    measurement_acceptance = 'not_evaluated_incomplete_criteria' if missing_criteria else ('passed' if all(c['passed'] for c in checks) else 'failed')

    # Generic metrology reports retain their original acceptance contract. E1
    # paper acceptance additionally requires the complete per-calibration design
    # and an explicitly prescribed fixed-duration repeatability acquisition.
    paper_roles = dict(heldout_pose=10, corner=8, checkpoint=10, endpoint=10)
    coverage_config = cfg.get('coverage_requirements')
    sequence_config = cfg.get('repeatability_protocol')
    paper_declared = 'coverage_requirements' in cfg or 'repeatability_protocol' in cfg
    missing_protocol, paper_checks, coverage_details, sequence_details = [], [], [], []
    coverage_limits = {}
    if coverage_config is None:
        missing_protocol.append('coverage_requirements')
    else:
        if not isinstance(coverage_config, dict) or set(coverage_config) - set(paper_roles):
            raise ValueError('coverage_requirements must map heldout_pose/corner/checkpoint/endpoint to distinct PointId counts')
        for role, paper_minimum in paper_roles.items():
            threshold = coverage_config.get(role)
            if threshold is None or threshold == '':
                missing_protocol.append('coverage_requirements.' + role)
                continue
            limit = _number(threshold, 'coverage_requirements.' + role, strictly_positive=True)
            if isinstance(threshold, bool) or not limit.is_integer():
                raise ValueError('Coverage PointId counts must be positive integers')
            coverage_limits[role] = int(limit)
            paper_checks.append(dict(criterion='paper_minimum_distinct_points_' + role,
                threshold=paper_minimum, observed=int(limit), passed=bool(limit >= paper_minimum)))

    sequence_fields = {'role', 'duration_s', 'duration_tolerance_s', 'min_samples', 'max_gap_s',
                       'min_sequences_per_calibration'}
    sequence_settings = {}
    if sequence_config is None:
        missing_protocol.append('repeatability_protocol')
    else:
        if not isinstance(sequence_config, dict) or set(sequence_config) - sequence_fields:
            raise ValueError('Unknown repeatability_protocol field')
        for name in sorted(sequence_fields):
            value = sequence_config.get(name)
            if value is None or value == '':
                missing_protocol.append('repeatability_protocol.' + name)
                continue
            if name == 'role':
                if value not in paper_roles:
                    raise ValueError('Repeatability role must be a valid independent measurement role')
                sequence_settings[name] = value
                continue
            number = _number(value, 'repeatability_protocol.' + name,
                minimum=0 if name == 'duration_tolerance_s' else None,
                strictly_positive=name != 'duration_tolerance_s')
            if isinstance(value, bool) or (name in ('min_samples', 'min_sequences_per_calibration') and not number.is_integer()):
                raise ValueError('Repeatability sample/sequence counts must be positive integers')
            sequence_settings[name] = int(number) if name in ('min_samples', 'min_sequences_per_calibration') else number
        if 'min_samples' in sequence_settings and sequence_settings['min_samples'] < 2:
            raise ValueError('A fixed-duration repeatability sequence requires at least two samples')
        if {'duration_s', 'duration_tolerance_s'}.issubset(sequence_settings) and sequence_settings['duration_tolerance_s'] >= sequence_settings['duration_s']:
            raise ValueError('Repeatability duration tolerance must be smaller than prescribed duration')

    physical_calibrations = {}
    for row in measured:
        physical_calibrations.setdefault((row['SessionId'], row['CalibrationId']), []).append(row)
    for (session, calibration), group in sorted(physical_calibrations.items()):
        coverage = dict(SessionId=session, CalibrationId=calibration, roles={}, passed=None)
        for role, paper_minimum in paper_roles.items():
            points = sorted({r['PointId'] for r in group if r['Role'] == role})
            limit = coverage_limits.get(role)
            passed = len(points) >= limit if limit is not None else None
            coverage['roles'][role] = dict(distinct_point_ids=points, observed=len(points),
                required=limit, paper_minimum=paper_minimum, missing_count=max(0, limit-len(points)) if limit is not None else None,
                passed=passed)
            if limit is not None:
                paper_checks.append(dict(criterion='per_calibration_distinct_points', SessionId=session,
                    CalibrationId=calibration, role=role, threshold=limit, observed=len(points), passed=passed))
        coverage['passed'] = all(v['passed'] for v in coverage['roles'].values()) if len(coverage_limits) == len(paper_roles) else None
        coverage_details.append(coverage)
        if set(sequence_settings) != sequence_fields:
            continue
        candidates = [r for r in group if r['Role'] == sequence_settings['role']]
        groups = {}
        for row in candidates:
            if row['SequenceId']:
                groups.setdefault(row['SequenceId'], []).append(row)
        missing_sequence_ids = len(candidates) - sum(map(len, groups.values()))
        valid_sequences = 0
        for sequence_id, sequence in sorted(groups.items()):
            times = np.asarray([r['HostMonoTime'] for r in sequence], float)
            uncertainties = np.asarray([r['TimeUncertainty_s'] for r in sequence], float)
            expected_points = np.asarray([[r['Expected' + axis + '_mm'] for axis in 'XYZ'] for r in sequence])
            residual_vectors = np.asarray([[r['Residual' + axis + '_mm'] for axis in 'XYZ'] for r in sequence])
            sequence_rms = float(np.sqrt(np.mean(np.sum((residual_vectors-residual_vectors.mean(axis=0))**2, axis=1))))
            gaps = np.diff(times)
            duration = float(times[-1] - times[0])
            duration_uncertainty = float(uncertainties[0] + uncertainties[-1])
            guarded_gap = float(np.max(gaps + uncertainties[:-1] + uncertainties[1:])) if len(gaps) else None
            requirements = dict(
                distinct_single_point=len({r['PointId'] for r in sequence}) == 1,
                fixed_expected_position=bool(np.allclose(expected_points, expected_points[0], rtol=0, atol=1e-9)),
                chronological=bool(len(gaps) and np.all(gaps > 0)),
                min_samples=len(sequence) >= sequence_settings['min_samples'],
                duration=bool(abs(duration-sequence_settings['duration_s']) + duration_uncertainty <= sequence_settings['duration_tolerance_s'] + 1e-9),
                max_gap=bool(guarded_gap is not None and guarded_gap <= sequence_settings['max_gap_s'] + 1e-9),
                repeatability_rms=bool(criteria.get('repeatability_rms_mm') is not None
                    and sequence_rms <= float(criteria['repeatability_rms_mm'])))
            passed = all(requirements.values())
            valid_sequences += int(passed)
            sequence_details.append(dict(SessionId=session, CalibrationId=calibration, SequenceId=sequence_id,
                role=sequence_settings['role'], PointIds=sorted({r['PointId'] for r in sequence}), samples=len(sequence),
                prescribed_duration_s=sequence_settings['duration_s'], observed_duration_s=duration,
                rms_about_point_mean_mm=sequence_rms,
                duration_uncertainty_bound_s=duration_uncertainty, maximum_observed_gap_s=float(np.max(gaps)) if len(gaps) else None,
                maximum_guarded_gap_s=guarded_gap, requirements=requirements, passed=passed))
            paper_checks.append(dict(criterion='fixed_duration_repeatability_sequence',
                SessionId=session, CalibrationId=calibration, SequenceId=sequence_id,
                failed_requirements=sorted(k for k, v in requirements.items() if not v), passed=passed))
        required_sequences = sequence_settings['min_sequences_per_calibration']
        paper_checks.append(dict(criterion='per_calibration_fixed_duration_repeatability',
            SessionId=session, CalibrationId=calibration, threshold=required_sequences,
            observed=valid_sequences, missing_count=max(0, required_sequences-valid_sequences),
            missing_sequence_id_observations=missing_sequence_ids, passed=bool(valid_sequences >= required_sequences)))
    paper_checks.extend([
        dict(criterion='paper_minimum_independent_sessions', threshold=3, observed=summary['sessions'], passed=summary['sessions'] >= 3),
        dict(criterion='paper_minimum_independent_calibrations', threshold=3, observed=summary['calibrations'], passed=summary['calibrations'] >= 3)])
    paper_acceptance = ('not_evaluated_no_paper_protocol' if not paper_declared else
        'not_evaluated_incomplete_paper_protocol' if missing_protocol or missing_criteria else
        'passed' if measurement_acceptance == 'passed' and all(c['passed'] for c in paper_checks) else 'failed')
    acceptance = paper_acceptance if paper_declared else measurement_acceptance
    if _file_hash(measurement_csv) != source_digest:
        raise ValueError('Independent calibration source changed during analysis')
    report = dict(schema_version=1, experiment='E1', source_sha256=source_digest, configuration=cfg,
        summary=summary, by_calibration={k: _error_summary(v) for k, v in by_calibration.items()},
        by_role={k: _error_summary(v) for k, v in by_role.items()}, repeatability=repeatability, checks=checks,
        acceptance=acceptance, measurement_acceptance=measurement_acceptance,
        paper_protocol_acceptance=paper_acceptance, missing_acceptance_criteria=missing_criteria,
        missing_paper_protocol_fields=sorted(missing_protocol), paper_protocol_checks=paper_checks,
        per_calibration_coverage=coverage_details, fixed_duration_repeatability_sequences=sequence_details,
        measurement_population='independent_validation_measurements_not_NDI_fit_closure',
        uncertainty_note='Reported uncertainties are instrument-supplied; no independent instrument is simulated.')
    out = Path(output_directory)
    out.mkdir(parents=True, exist_ok=False)
    _new_csv(out / 'calibration_measurements.csv', measured)
    atomic_new(out / 'calibration_acceptance.json', report)
    return report


def _study_tools():
    # Reuse the established independent reference/axis-angle contract.
    try:
        from module1_study import TaskReference, task_errors
    except ImportError:
        from .module1_study import TaskReference, task_errors
    return TaskReference, task_errors


REFERENCE_CLOCK_FIELDS = ['ClockEvidencePath', 'ClockEvidenceSha256', 'DeviceExposureTime',
                          'HostReceiveMonoTime', 'TimeUncertaintyS']


def validate_reference_clock_evidence(reference_csv, sync_tolerance_s):
    """Validate each independent reference time from retained measured clocks.

    Extra CSV fields are REFERENCE_CLOCK_FIELDS. Paths are relative to the
    reference CSV, SHA256 is the actual evidence JSON file hash (not the
    mapping_digest). Empty files with complete headers are valid missing-data
    inputs. Declared TimeUncertaintyS cannot understate the fitted bound.
    """
    tolerance = _number(sync_tolerance_s, 'sync_tolerance_s', strictly_positive=True)
    rows = _read_csv(reference_csv, ['HostMonoTime'] + REFERENCE_CLOCK_FIELDS, allow_empty=True)
    cache, summaries = {}, []
    for row_number, row in enumerate(rows, 2):
        path = Path(row['ClockEvidencePath'])
        if not path.is_absolute():
            path = Path(reference_csv).resolve().parent / path
        path = path.resolve()
        key = str(path), row['ClockEvidenceSha256']
        if not row['ClockEvidencePath'].strip() or not row['ClockEvidenceSha256'].strip():
            raise ValueError('Independent reference requires measured clock evidence at CSV row ' + str(row_number))
        if key not in cache:
            actual_digest = _file_hash(path)
            if actual_digest != row['ClockEvidenceSha256']:
                raise ValueError('Independent reference clock evidence file digest changed')
            cache[key] = ClockMapping.from_document(path)
        mapping = cache[key]
        device = row['DeviceExposureTime'] if row['DeviceExposureTime'].strip() else None
        result = mapping.map_exposure(device, row['HostReceiveMonoTime'])
        declared_uncertainty = _number(row['TimeUncertaintyS'], 'TimeUncertaintyS', minimum=0)
        host_time = _number(row['HostMonoTime'], 'HostMonoTime')
        if (not result['valid'] or result['uncertainty_s'] > tolerance
                or declared_uncertainty + 1e-12 < result['uncertainty_s'] or declared_uncertainty > tolerance
                or not result['lower_host_s'] - 1e-12 <= host_time <= result['upper_host_s'] + 1e-12):
            raise ValueError('Independent reference exposure mapping/uncertainty is invalid at CSV row ' + str(row_number))
        summaries.append(dict(row=row_number, mapping_digest=mapping.mapping_digest,
            clock_evidence_sha256=row['ClockEvidenceSha256'], uncertainty_s=declared_uncertainty))
    return dict(validated_reference_rows=len(rows), clock_evidence_documents=len(cache),
                maximum_time_uncertainty_s=max((r['uncertainty_s'] for r in summaries), default=None),
                mapping_digests=sorted({r['mapping_digest'] for r in summaries}))


def _journal(path):
    records = []
    with open(path, encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError:
                raise ValueError('Malformed attempt journal line ' + str(line_number))
            if not isinstance(value, dict):
                raise ValueError('Attempt journal line must be an object: ' + str(line_number))
            records.append(value)
    return records


def _plan_key(row):
    return str(row.get('SessionId', '')), str(row.get('TrialIndex', ''))


def _context_key(start):
    context = start.get('Context') or {}
    return str(context.get('experiment_session', '')), str(context.get('trial_index', ''))


def _paired_bootstrap(pairs, metric, reducer, rng, replicates, alpha, estimand):
    """Resample independent sessions, retaining all method-paired rows per draw."""
    sessions = sorted({r['session'] for r in pairs})
    groups = [[r for r in pairs if r['session'] == session] for session in sessions]
    def statistic(rows):
        values = np.asarray([[r['candidate'][metric], r['reference'][metric]] for r in rows], float)
        if reducer == 'mean': result = values.mean(axis=0)
        elif reducer == 'rmse': result = np.sqrt(np.mean(values ** 2, axis=0))
        elif reducer == 'p95': result = np.quantile(values, .95, axis=0)
        else: raise ValueError('Reducer must be mean, rmse or p95')
        return result
    def estimate(indices):
        if estimand == 'equal_session_mean':
            values = np.asarray([statistic(groups[i]) for i in indices]).mean(axis=0)
        else:
            values = statistic([row for i in indices for row in groups[i]])
        return float(values[0] - values[1])
    point = estimate(list(range(len(groups))))
    if len(groups) < 2:
        return dict(difference=point, confidence_interval=None, reason='fewer_than_two_independent_paired_sessions',
                    sessions=len(groups), pairs=len(pairs))
    samples = np.asarray([estimate(rng.integers(0, len(groups), size=len(groups))) for _ in range(replicates)])
    low, high = np.quantile(samples, [alpha / 2., 1. - alpha / 2.])
    # Both limits are retained for explicitly directional tests. A two-sided
    # Bonferroni interval supplies simultaneous familywise directional bounds.
    result = dict(difference=point, confidence_interval=[float(low), float(high)], sessions=len(groups), pairs=len(pairs),
                bootstrap_replicates=replicates, interval='session_cluster_percentile',
                estimand=estimand, difference_definition='candidate_minus_reference')
    if metric == 'IndependentSuccess':
        # Sparse paired binary data can give a bootstrap [0, 0] when no
        # discordance was observed. That is not evidence of zero population
        # uncertainty. Each independent session's paired risk difference is
        # bounded in [-1, 1]. Hoeffding supplies a conservative finite-sample
        # interval without treating correlated trials as independent.
        weights = (np.ones(len(groups)) / len(groups) if estimand == 'equal_session_mean'
                   else np.asarray([len(group) for group in groups], float) / len(pairs))
        radius = math.sqrt(2. * math.log(2. / alpha) * float(np.sum(weights ** 2)))
        result.update(bootstrap_confidence_interval=result['confidence_interval'],
            confidence_interval=[max(-1., point - radius), min(1., point + radius)],
            interval='bounded_independent_session_hoeffding',
            success_interval_note='Finite-sample bound for independent session paired risk differences; bootstrap retained as sensitivity. Fixed design session weights assumed.')
    return result


ENDPOINT_METRICS = {'PositionError_mm': 'lower', 'AxisAngleError_deg': 'lower',
    'IndependentSuccess': 'higher', 'Duration_s': 'lower', 'AcceptedControlCommands': 'lower',
    'WrittenControlCommands': 'lower', 'CompletedControlCommands': 'lower'}


def _statistics_configuration(cfg):
    hypotheses = cfg.get('hypotheses', [])
    alpha = 1. - _number(cfg.get('confidence_level', .95), 'confidence_level')
    if not 0 < alpha < .5:
        raise ValueError('confidence_level must be between .5 and 1')
    repetitions = int(cfg.get('bootstrap_replicates', 10000))
    if repetitions < 200:
        raise ValueError('At least 200 bootstrap replicates are required')
    multiplicity = cfg.get('multiplicity')
    if multiplicity not in ('bonferroni', 'none') or (multiplicity == 'none' and len(hypotheses) > 1):
        raise ValueError('Declare bonferroni multiplicity for multiple hypotheses; none is valid for a single contrast')
    estimand = cfg.get('estimand', 'equal_session_mean')
    if estimand not in ('equal_session_mean', 'pooled_paired_attempts'):
        raise ValueError('Unknown paired estimand')
    names = set()
    for h in hypotheses:
        if (not h.get('name') or h['name'] in names or not h.get('candidate') or not h.get('reference')
                or h['candidate'] == h['reference'] or h.get('metric') not in ENDPOINT_METRICS
                or h.get('kind') not in ('superiority', 'noninferiority')):
            raise ValueError('Each hypothesis requires unique name, distinct methods, known metric and explicit kind')
        names.add(h['name'])
        margin = _number(h.get('margin'), 'hypothesis margin', minimum=0)
        if h['kind'] == 'noninferiority' and margin <= 0:
            raise ValueError('Noninferiority needs a positive, scientifically justified margin')
        if h['kind'] == 'noninferiority' and not str(h.get('margin_rationale', '')).strip():
            raise ValueError('Predeclare the scientific rationale for each noninferiority margin')
        if h.get('reducer', 'mean') not in ('mean', 'rmse', 'p95'):
            raise ValueError('Unknown endpoint reducer')
        if h['metric'] == 'IndependentSuccess' and h.get('reducer', 'mean') != 'mean':
            raise ValueError('Success-rate differences use the mean of paired binary outcomes')
    return hypotheses, alpha / max(1, len(hypotheses)) if multiplicity == 'bonferroni' else alpha, repetitions, estimand


def endpoint_study_report(plan_csv, journal_jsonl, reference_csv, config, output_directory):
    """E4 merge frozen plan, EVERY started attempt, and independent endpoints.

    Plan uses the existing generate_trial_plan fields SessionId, TrialIndex,
    TargetId, Repeat, StudyVariant, PX/PY/PZ, DX/DY/DZ. PairId may replace the
    (SessionId,TargetId,Repeat) pairing key. Runtime Context must retain
    experiment_session/trial_index. A plan RunId, when supplied, is checked.
    Retries stay in the denominator but ambiguous repeated planned rows are
    excluded from paired inference; duplicate RunIds/start/end records error.

    Missing independent endpoints remain null for continuous errors and fail
    success. Timeouts and missing terminal records remain attempted trials.
    Confidence intervals resample sessions, never overlapped event windows.
    Independent reference CSV additionally needs REFERENCE_CLOCK_FIELDS; the
    recorded exposure times are verified against measured clock evidence.
    """
    plan_paths = [plan_csv] if isinstance(plan_csv, (str, os.PathLike)) else list(plan_csv)
    if not plan_paths:
        raise ValueError('Supply at least one frozen trial plan CSV')
    if len({str(Path(p).resolve()) for p in plan_paths}) != len(plan_paths):
        raise ValueError('Duplicate trial plan source path')
    source_hashes = {str(p): _file_hash(p) for p in plan_paths + [journal_jsonl, reference_csv]}
    cfg = _config(config)
    hypotheses, adjusted_alpha, replicates, estimand = _statistics_configuration(cfg)
    position_tolerance = _number(cfg.get('position_tolerance_mm'), 'position_tolerance_mm', strictly_positive=True)
    angle_tolerance = _number(cfg.get('angle_tolerance_deg'), 'angle_tolerance_deg', strictly_positive=True)
    sync_tolerance = _number(cfg.get('sync_tolerance_s'), 'sync_tolerance_s', strictly_positive=True)
    if sync_tolerance > 1:
        raise ValueError('sync_tolerance_s cannot exceed TaskReference contract of 1 second')
    reference_clock_validation = validate_reference_clock_evidence(reference_csv, sync_tolerance)
    plan, plan_owner = [], {}
    for path in plan_paths:
        source_rows = _read_csv(path, ['SessionId', 'TrialIndex', 'TargetId', 'Repeat', 'StudyVariant',
                                      'PX', 'PY', 'PZ', 'DX', 'DY', 'DZ'])
        for row in source_rows:
            plan_owner[_plan_key(row)] = source_hashes[str(path)]
        plan.extend(source_rows)
    plan_index = {}
    planned_run_ids = set()
    for row in plan:
        key = _plan_key(row)
        if not all(key) or key in plan_index or not row['StudyVariant'] or not row['TargetId'] or not row['Repeat']:
            raise ValueError('Plan trial keys must be unique and session/variant/target/repeat nonempty')
        values = np.asarray([row[k] for k in ('PX', 'PY', 'PZ', 'DX', 'DY', 'DZ')], float)
        if not np.isfinite(values).all() or np.linalg.norm(values[3:]) < 1e-9:
            raise ValueError('Plan targets must be finite with a nonzero axis')
        if row.get('RunId'):
            if row['RunId'] in planned_run_ids:
                raise ValueError('Duplicate RunId in trial plan')
            planned_run_ids.add(row['RunId'])
        plan_index[key] = row
    journal = _journal(journal_jsonl)
    starts, ends, finals = {}, {}, {}
    requested, written, completed = {}, {}, {}
    for event in journal:
        kind, run = event.get('Event'), str(event.get('RunId', ''))
        if kind in ('attempt_start', 'attempt_end', 'FinalMeasurement'):
            if not run:
                raise ValueError('Attempt records require a RunId')
            table = {'attempt_start': starts, 'attempt_end': ends, 'FinalMeasurement': finals}[kind]
            if run in table:
                raise ValueError('Duplicate ' + kind + ' for RunId ' + run)
            table[run] = event
        if kind == 'Command' and str(event.get('payload', '')).upper().startswith('GOTO '):
            requested.setdefault(run, set()).add(event.get('command_id'))
        elif kind == 'WriteResult' and event.get('state') == 'written':
            written.setdefault(run, set()).add(event.get('command_id'))
        elif kind == 'Done' and event.get('accepted', True):
            completed.setdefault(run, set()).add(event.get('command_id'))
    orphan_ends = sorted(set(ends) - set(starts))
    if orphan_ends:
        raise ValueError('Terminal records without attempt_start: ' + ', '.join(orphan_ends))
    TaskReference, task_errors = _study_tools()
    reference = TaskReference(reference_csv, sync_tolerance)
    records, attempts_per_plan = [], {}
    completed_states = ('complete', 'success', 'brake', 'braked', 'converged')
    for run, start in starts.items():
        # A shared ledger can also contain E1 motions and continuous following.
        # These are enumerated separately and never silently enter E4 pairing.
        if start.get('AttemptKind') not in ('feedback', 'motion') or start.get('ControlTask') == 'continuous_head_follow':
            continue
        key = _context_key(start)
        planned = plan_index.get(key)
        context = start.get('Context') or {}
        if planned:
            attempts_per_plan.setdefault(key, []).append(run)
            if planned.get('RunId') and planned['RunId'] != run:
                raise ValueError('Logged RunId disagrees with frozen plan')
            group = planned['StudyVariant']
            logged_group = context.get('study_variant') or start.get('Group')
            if logged_group and str(logged_group) != group:
                raise ValueError('Logged method disagrees with frozen plan for ' + run)
            target_position = [float(planned[k]) for k in ('PX', 'PY', 'PZ')]
            target_direction = [float(planned[k]) for k in ('DX', 'DY', 'DZ')]
            target = start.get('Target')
            if not target or not np.allclose(target.get('pos', []), target_position, atol=1e-6, rtol=0):
                raise ValueError('Logged target position disagrees with frozen plan for ' + run)
            a, b = np.asarray(target.get('dir', []), float), np.asarray(target_direction, float)
            if a.shape != (3,) or np.linalg.norm(a) < 1e-9 or abs(float(np.dot(a, b))) / (np.linalg.norm(a) * np.linalg.norm(b)) < 1 - 1e-8:
                raise ValueError('Logged target axis disagrees with frozen plan for ' + run)
        else:
            group = str(context.get('study_variant') or start.get('Group') or 'unplanned')
            target = start.get('Target') or {}
            target_position, target_direction = target.get('pos'), target.get('dir')
        end = ends.get(run, {})
        final = finals.get(run) or end
        when = final.get('FinalSamplingEndMonoTime')
        if when is None:
            when = final.get('HostMonoTime')
        match = reference.match(run, float(when), endpoint=True) if when is not None else None
        position = angle = None
        if match and target_position is not None and target_direction is not None:
            position, angle = task_errors(match['entry'], match['direction'], target_position, target_direction)
        valid = end.get('DataValidity') in (True, 1, '1')
        status = str(end.get('CompletionStatus', 'missing_end'))
        success = bool(valid and status in completed_states and match and position is not None
                       and position <= position_tolerance and angle <= angle_tolerance)
        duration = None
        if end:
            duration = _number(end.get('HostMonoTime'), 'attempt end time') - _number(start.get('HostMonoTime'), 'attempt start time')
            if duration < 0:
                raise ValueError('Attempt end precedes its start for ' + run)
        pair = (planned.get('PairId') or (planned['TargetId'] + ':' + planned['Repeat'])) if planned else ''
        records.append(dict(RunId=run, SessionId=key[0], TrialIndex=key[1], Group=group,
            TargetId=planned['TargetId'] if planned else str(context.get('target_id', '')),
            Repeat=planned['Repeat'] if planned else str(context.get('repeat', '')), PairId=pair,
            Planned=int(planned is not None), Attempted=1, CompletionStatus=status, DataValidity=int(valid),
            IndependentMatched=int(match is not None), IndependentSuccess=int(success),
            PositionError_mm=position, AxisAngleError_deg=angle, Duration_s=duration,
            SyncError_s=match['dt'] if match else None,
            PositionUncertainty_mm=match['position_uncertainty_mm'] if match else None,
            AngleUncertainty_deg=match['angle_uncertainty_deg'] if match else None,
            AcceptedControlCommands=len(requested.get(run, set())),
            WrittenControlCommands=len(requested.get(run, set()) & written.get(run, set())),
            CompletedControlCommands=len(requested.get(run, set()) & completed.get(run, set())),
            FailureReason=str(end.get('FailureReason') or ('missing_end' if not end else ''))))
    groups = {}
    for row in records:
        groups.setdefault(row['Group'], []).append(row)
    summaries = {}
    for group, rows in groups.items():
        matched = [r for r in rows if r['PositionError_mm'] is not None]
        summaries[group] = dict(attempts=len(rows), successes=sum(r['IndependentSuccess'] for r in rows),
            success_ratio=sum(r['IndependentSuccess'] for r in rows) / len(rows),
            independent_matched=len(matched), missing_independent=len(rows) - len(matched),
            missing_terminal_records=sum(r['CompletionStatus'] == 'missing_end' for r in rows),
            timeouts=sum('timeout' in r['CompletionStatus'].lower() or 'timeout' in r['FailureReason'].lower() for r in rows),
            failed_attempts=len(rows) - sum(r['IndependentSuccess'] for r in rows), unplanned_attempts=sum(not r['Planned'] for r in rows),
            continuous_endpoint_population='all_independently_measured_attempts_including_failures',
            position_rmse_mm=float(np.sqrt(np.mean([r['PositionError_mm'] ** 2 for r in matched]))) if matched else None,
            angle_rmse_deg=float(np.sqrt(np.mean([r['AxisAngleError_deg'] ** 2 for r in matched]))) if matched else None)
    pairs_index = {}
    for row in records:
        if row['Planned']:
            pairs_index.setdefault((row['SessionId'], row['PairId']), {}).setdefault(row['Group'], []).append(row)
    rng = np.random.default_rng(int(cfg.get('seed', 20261108)))
    inference = []
    for hypothesis in hypotheses:
        metric = hypothesis['metric']
        pairs, excluded = [], dict(missing_method=0, ambiguous_repeated_method=0, missing_metric=0)
        for (session, pair_id), methods in sorted(pairs_index.items()):
            candidate = methods.get(hypothesis['candidate'], [])
            baseline = methods.get(hypothesis['reference'], [])
            if not candidate or not baseline:
                excluded['missing_method'] += 1
            elif len(candidate) != 1 or len(baseline) != 1:
                excluded['ambiguous_repeated_method'] += 1
            elif candidate[0][metric] is None or baseline[0][metric] is None:
                excluded['missing_metric'] += 1
            else:
                pairs.append(dict(session=session, pair_id=pair_id, candidate=candidate[0], reference=baseline[0]))
        result = dict(hypothesis=hypothesis, exclusions=excluded, familywise_confidence_level=float(cfg.get('confidence_level', .95)),
            contrast_confidence_level=1 - adjusted_alpha, attempted_pair_blocks=len(pairs_index), complete_pairs=len(pairs))
        if pairs:
            result.update(_paired_bootstrap(pairs, metric, hypothesis.get('reducer', 'mean'), rng, replicates, adjusted_alpha, estimand))
            interval = result.get('confidence_interval')
            favorable = None if interval is None else ([-interval[1], -interval[0]] if ENDPOINT_METRICS[metric] == 'lower' else interval)
            result['favorable_difference_interval'] = favorable
            boundary = -float(hypothesis['margin']) if hypothesis['kind'] == 'noninferiority' else float(hypothesis['margin'])
            result['decision_boundary_favorable_units'] = boundary
            result['statistical_criterion_met'] = bool(favorable is not None and favorable[0] > boundary)
        else:
            result.update(difference=None, confidence_interval=None, statistical_criterion_met=False, reason='no_complete_method_pairs')
        inference.append(result)
    declaration = cfg.get('declaration') or {}
    wall_times = [float(s['WallTime']) for s in starts.values() if s.get('WallTime') is not None]
    config_hash = document_digest(cfg)
    binding = []
    for start in starts.values():
        key = _context_key(start)
        if key not in plan_index:
            continue
        context = start.get('Context') or {}
        context_freeze = context.get('statistics_plan_frozen_wall_time')
        event_wall = start.get('WallTime')
        binding.append(bool(context.get('statistics_plan_sha256') == config_hash
            and (context.get('TargetPlanSha256') or context.get('target_plan_sha256')) == plan_owner[key]
            and context_freeze is not None and event_wall is not None
            and _number(context_freeze, 'statistics_plan_frozen_wall_time') < _number(event_wall, 'start WallTime')))
    freeze_time = declaration.get('frozen_at_unix_s')
    if freeze_time is not None:
        freeze_time = _number(freeze_time, 'frozen_at_unix_s')
    declared_plan_hashes = declaration.get('plan_sha256')
    if declared_plan_hashes is None:
        declared_plan_binding = True  # Runtime contexts bind the later generated plans without a circular hash.
    else:
        expected = [declared_plan_hashes] if isinstance(declared_plan_hashes, str) else list(declared_plan_hashes)
        declared_plan_binding = set(expected) == {source_hashes[str(p)] for p in plan_paths}
    predeclared = bool(wall_times and binding and all(binding) and freeze_time is not None
        and declared_plan_binding
        and freeze_time < min(wall_times)) if declaration else False
    for result in inference:
        result['confirmatory_eligible'] = predeclared
        result['confirmatory_claim_supported'] = bool(predeclared and result['statistical_criterion_met'])
    if any(_file_hash(path) != digest for path, digest in source_hashes.items()):
        raise ValueError('Plan, journal or independent reference changed during analysis')
    report = dict(schema_version=1, experiment='E4', configuration=cfg, statistics_plan_sha256=config_hash,
        predeclaration_verified=predeclared, inference_status='predeclared' if predeclared else 'exploratory_no_verified_predeclaration',
        source_hashes=source_hashes,
        groups=summaries, planned_trials=len(plan), started_attempts=len(records),
        planned_trials_started=len(attempts_per_plan), not_started_trials=[dict(SessionId=k[0], TrialIndex=k[1]) for k in plan_index if k not in attempts_per_plan],
        repeated_planned_trials=[dict(SessionId=k[0], TrialIndex=k[1], RunIds=v) for k, v in attempts_per_plan.items() if len(v) > 1],
        unmatched_reference_rows=len(reference.rows) - len(reference.used), inference=inference,
        reference_clock_validation=reference_clock_validation,
        success_denominator='every_attempt_start_including_timeout_failure_missing_end_or_missing_independent_reference',
        continuous_missingness='null_errors_excluded_from_continuous_metrics_with_pairwise_missing_counts_no_zero_imputation',
        bootstrap_unit='independent_session_cluster_with_method_pairs_retained',
        precision_note='Endpoint uncertainty is reported; it is not subtracted from observed task error.')
    out = Path(output_directory)
    out.mkdir(parents=True, exist_ok=False)
    _new_csv(out / 'independent_endpoints.csv', records)
    atomic_new(out / 'endpoint_study_summary.json', report)
    return report


ACQUISITION_SESSION_FIELDS = ['SessionId', 'Policy', 'BudgetKind', 'BudgetValue',
    'ReferenceSha256', 'ConditionSignature', 'FitSourceSha256', 'TestSourceSha256',
    'DownstreamModelSha256', 'EligibleFitEvents', 'RecordedCommandRequests',
    'InvalidBoundaryCount', 'UnfinishedCommands', 'ChargedWallS', 'Metric', 'Value']


def acquisition_session_report(session_csv, config, output_directory):
    """E2 independently acquired session/policy outcomes at nested budgets.

    Input is long-format (one Metric/Value per session/policy/budget), using
    ACQUISITION_SESSION_FIELDS. SessionId denotes one independent acquisition
    session and cannot be reused across policies. All policies must freeze the
    same REF/condition and the same independent TEST per configured comparison.
    FitSourceSha256 and TestSourceSha256 must be different; optional CAL source
    must be disjoint. Continuous missing outcomes use an empty Value (not 0).

    ChargedWallS includes REF fitting, planning, acquisition and unfinished
    command time once each. Command budgets count requests, including an
    unfinished command. Prefix counts must be nested. Sessions, not budget
    rows/windows, are the resampling units. Comparisons are unpaired because
    the physical acquisition sessions for the policies are independent.
    """
    source_digest = _file_hash(session_csv)
    cfg = _config(config)
    rows = _read_csv(session_csv, ACQUISITION_SESSION_FIELDS)
    policies = cfg.get('policies')
    if not isinstance(policies, list) or len(set(policies)) != len(policies) or len(policies) < 2:
        raise ValueError('Predeclare at least two unique acquisition policies')
    kind = cfg.get('budget_kind')
    if kind not in ('wall_s', 'commands'):
        raise ValueError('Predeclare budget_kind wall_s or commands')
    budgets = [_number(b, 'budget', strictly_positive=True) for b in cfg.get('budgets', [])]
    if not budgets or budgets != sorted(set(budgets)):
        raise ValueError('Budgets must be a strictly increasing nonempty sequence')
    if kind == 'commands' and any(not b.is_integer() for b in budgets):
        raise ValueError('Command budgets must be integers')
    tolerance = _number(cfg.get('budget_tolerance'), 'budget_tolerance', minimum=0)
    reference = str(cfg.get('reference_sha256', ''))
    condition = str(cfg.get('condition_signature', ''))
    test_source = str(cfg.get('test_source_sha256', ''))
    if not reference or not condition or not test_source:
        raise ValueError('Freeze reference_sha256, condition_signature and test_source_sha256')
    cost_definition = cfg.get('charged_wall_definition')
    if cost_definition != 'reference_plus_planning_plus_acquisition_including_unfinished_no_double_count':
        raise ValueError('Explicitly declare the complete non-overlapping charged-wall cost definition')
    minimum_sessions = int(cfg.get('minimum_sessions_per_policy', 1))
    if minimum_sessions < 2:
        raise ValueError('At least two independent sessions per policy must be predeclared')
    alpha = 1. - _number(cfg.get('confidence_level', .95), 'confidence_level')
    if not 0 < alpha < .5:
        raise ValueError('confidence_level must be between .5 and 1')
    repeats = int(cfg.get('bootstrap_replicates', 10000))
    if repeats < 200:
        raise ValueError('At least 200 bootstrap replicates are required')
    contrasts = cfg.get('contrasts', [])
    multiplicity = cfg.get('multiplicity')
    if multiplicity not in ('bonferroni', 'none') or (multiplicity == 'none' and len(contrasts) > 1):
        raise ValueError('Declare bonferroni for multiple acquisition contrasts')
    adjusted_alpha = alpha / max(1, len(contrasts)) if multiplicity == 'bonferroni' else alpha
    session_policies, seen, parsed, prefixes = {}, set(), [], {}
    prefix_fields = ('EligibleFitEvents', 'RecordedCommandRequests', 'InvalidBoundaryCount', 'UnfinishedCommands', 'ChargedWallS')
    for row in rows:
        session, policy = row['SessionId'], row['Policy']
        budget = _number(row['BudgetValue'], 'BudgetValue', strictly_positive=True)
        key = session, budget, row['Metric']
        if not session or not row['Metric'] or key in seen or policy not in policies or row['BudgetKind'] != kind or budget not in budgets:
            raise ValueError('Session outcomes need unique session/budget/metric keys and frozen policy/budget membership')
        seen.add(key)
        if session in session_policies and session_policies[session] != policy:
            raise ValueError('Independent acquisition SessionId cannot be reused across policies')
        session_policies[session] = policy
        if row['ReferenceSha256'] != reference or row['ConditionSignature'] != condition or row['TestSourceSha256'] != test_source:
            raise ValueError('Policy sessions disagree with frozen REF, condition, or independent TEST')
        hashes = [row['ReferenceSha256'], row['FitSourceSha256'], row['TestSourceSha256']]
        if row.get('CalSourceSha256'):
            hashes.append(row['CalSourceSha256'])
        has_outcome=str(row.get('Value','')).strip()!=''
        if any(not h for h in hashes) or len(set(hashes)) != len(hashes) or (has_outcome and not row['DownstreamModelSha256']):
            raise ValueError('REF/FIT/CAL/TEST sources must be disjoint and a newly fitted downstream artifact identified')
        count_values = [_number(row[f], f, minimum=0) for f in prefix_fields]
        if any(not v.is_integer() for v in count_values[:4]):
            raise ValueError('Event, boundary and command counts must be integers')
        charged = count_values[-1] if kind == 'wall_s' else count_values[1]
        cost_conforms=abs(charged-budget)<=tolerance
        if has_outcome and not cost_conforms:
            raise ValueError('Reported charged cost differs from the frozen assigned budget')
        prefix_key = session, budget
        if prefix_key in prefixes and prefixes[prefix_key] != tuple(count_values):
            raise ValueError('Metrics at the same prefix disagree on acquisition cost/counts')
        prefixes[prefix_key] = tuple(count_values)
        value = None if row['Value'].strip() == '' else _number(row['Value'], 'metric Value')
        parsed.append(dict(SessionId=session, Policy=policy, BudgetKind=kind, BudgetValue=budget,
            Metric=row['Metric'], Value=value, EligibleFitEvents=int(count_values[0]),
            RecordedCommandRequests=int(count_values[1]), InvalidBoundaryCount=int(count_values[2]),
            UnfinishedCommands=int(count_values[3]), ChargedWallS=count_values[4],
            DownstreamModelSha256=row['DownstreamModelSha256'],
            OutcomeAvailable=int(has_outcome),CostConforms=int(cost_conforms),
            OutcomeStatus=str(row.get('OutcomeStatus') or ('complete' if has_outcome else 'missing_outcome'))))
    for session in session_policies:
        ordered = sorted((budget, values) for (s, budget), values in prefixes.items() if s == session)
        for (_, a), (_, b) in zip(ordered, ordered[1:]):
            # An unfinished count can fall after command completion; all other
            # cumulative prefix costs/counts must increase monotonically.
            if any(b[i] < a[i] for i in (0, 1, 2, 4)):
                raise ValueError('Acquisition budget prefixes are not nested for ' + session)
    metrics = sorted({r['Metric'] for r in parsed})
    summary = []
    for policy in policies:
        expected_sessions = sum(p == policy for p in session_policies.values())
        for budget in budgets:
            for metric in metrics:
                population = [r for r in parsed if r['Policy'] == policy and r['BudgetValue'] == budget and r['Metric'] == metric]
                measured = [r['Value'] for r in population if r['Value'] is not None]
                summary.append(dict(Policy=policy, BudgetValue=budget, Metric=metric,
                    expected_sessions=expected_sessions, recorded_sessions=len(population), measured_sessions=len(measured),
                    missing_session_rows=expected_sessions - len(population), missing_outcomes=expected_sessions - len(measured),
                    mean=float(np.mean(measured)) if measured else None,
                    between_session_sd=float(np.std(measured, ddof=1)) if len(measured) > 1 else None,
                    meets_predeclared_session_count=len(population) >= minimum_sessions,
                    meets_outcome_session_count=len(measured)>=minimum_sessions,
                    incomplete_cost_prefixes=sum(not r['CostConforms'] for r in population)))
    rng = np.random.default_rng(int(cfg.get('seed', 20261108)))
    inference, contrast_names = [], set()
    for contrast in contrasts:
        name = contrast.get('name')
        if (not name or name in contrast_names or contrast.get('candidate') not in policies
                or contrast.get('reference') not in policies or contrast['candidate'] == contrast['reference']
                or contrast.get('metric') not in metrics or float(contrast.get('budget', -1)) not in budgets):
            raise ValueError('Each contrast needs a unique name and predeclared candidate/reference/metric/budget')
        contrast_names.add(name)
        budget = float(contrast['budget'])
        populations = [[r for r in parsed if r['Policy'] == policy and r['BudgetValue'] == budget and r['Metric'] == contrast['metric']]
                       for policy in (contrast['candidate'], contrast['reference'])]
        values = [np.asarray([r['Value'] for r in pop if r['Value'] is not None], float) for pop in populations]
        item = dict(contrast=contrast, candidate_sessions=len(populations[0]), reference_sessions=len(populations[1]),
            candidate_measured=len(values[0]), reference_measured=len(values[1]),
            candidate_missing=len(populations[0]) - len(values[0]), reference_missing=len(populations[1]) - len(values[1]),
            difference_definition='candidate_minus_reference_session_mean',
            contrast_confidence_level=1 - adjusted_alpha,
            meets_predeclared_session_count=all(len(v) >= minimum_sessions for v in values))
        if all(len(v) >= 2 for v in values):
            differences = np.asarray([rng.choice(values[0], len(values[0]), replace=True).mean()
                                      - rng.choice(values[1], len(values[1]), replace=True).mean() for _ in range(repeats)])
            interval = np.quantile(differences, [adjusted_alpha / 2., 1 - adjusted_alpha / 2.])
            item.update(difference=float(values[0].mean() - values[1].mean()),
                        confidence_interval=interval.tolist(), bootstrap_unit='independent_acquisition_session')
        else:
            item.update(difference=None, confidence_interval=None, reason='fewer_than_two_measured_sessions_per_policy')
        inference.append(item)
    missing_prefixes = [dict(SessionId=session, BudgetValue=budget)
                        for session in session_policies for budget in budgets if (session, budget) not in prefixes]
    if _file_hash(session_csv) != source_digest:
        raise ValueError('Acquisition session outcomes changed during analysis')
    report = dict(schema_version=1, experiment='E2', source_sha256=source_digest, configuration=cfg,
        independent_sessions=len(session_policies), sessions_per_policy={p: sum(v == p for v in session_policies.values()) for p in policies},
        summary=summary, contrasts=inference, missing_budget_prefixes=missing_prefixes,
        metric_population='new_downstream_predictors_evaluated_on_common_independent_TEST',
        inference_status='session_level_estimates_no_posthoc_confirmatory_claim',
        budget_dependency='budgets_within_session_are_nested_not_independent_replicates')
    out = Path(output_directory)
    out.mkdir(parents=True, exist_ok=False)
    _new_csv(out / 'acquisition_session_metrics.csv', parsed)
    atomic_new(out / 'acquisition_session_summary.json', report)
    return report
