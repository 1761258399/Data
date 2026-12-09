"""Derive auditable event windows without editing or compacting raw boundaries."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from collections import Counter


_OUTPUTS = {'filter_report.json', 'boundary_quality.csv',
            'events_gp32.csv', 'events_pmgp60.csv'}
_QUALITY_COLUMNS = ('NdiAverageFrameCount', 'NdiAverageTargetFrameCount',
    'NdiAverageTranslationRmsMm', 'NdiAverageRotationRmsDeg',
    'NdiAverageAxisRmsMaxMm', 'MotionMismatchMaxAbsMm', 'MotionMismatchLimitMm')
_DESIGN_THRESHOLDS = ('BoundaryAverageMaxTranslationRmsMm',
    'BoundaryAverageMaxRotationRmsDeg', 'BoundaryAverageMaxAxisRmsMm',
    'BoundaryAverageTargetFrames', 'BoundaryAverageMinFraction',
    'BoundaryAverageTimeoutMs', 'BoundaryMeasurementTimeoutMs',
    'MotionMismatchLimitMm', 'NdiMaxBoundaryJumpMm')


def _sha256(path):
    with path.open('rb') as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def _atomic_write(path, rows=None, fields=None, document=None):
    fd, temporary = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig' if rows is not None else 'utf-8', newline='') as stream:
            if rows is not None:
                writer = csv.DictWriter(stream, fields)
                writer.writeheader()
                writer.writerows(rows)
            else:
                json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _output_directory(source, requested):
    raw = Path(requested) if requested is not None else source.with_name(source.stem + '_filtered')
    if raw.is_symlink():
        raise ValueError('Derived output directory must not be a symbolic link')
    output = raw.resolve()
    if output.parent != source.parent or output == source or output.is_file():
        raise ValueError('Use a dedicated sibling directory of the raw CSV')
    if output.exists():
        if any(p.name not in _OUTPUTS or p.is_symlink() or not p.is_file() for p in output.iterdir()):
            raise ValueError('Derived output directory contains unrelated files')
        previous = output / 'filter_report.json'
        if previous.exists() and Path(json.loads(previous.read_text(encoding='utf-8'))['source_csv']) != source:
            raise ValueError('Derived directory belongs to another raw CSV')
    return output


def export_filtered_events(csv_path, output_dir=None):
    """Export v9/v10 evaluation windows; never delete, renumber or join boundaries.

    The CSV remains the source for the GUI's read-only TEST action. These tables
    audit data selection, and do not train, load or score a saved GP model.
    """
    try:
        from .module1_learning import EventLearning
    except ImportError:
        from module1_learning import EventLearning
    source = Path(csv_path).resolve(strict=True)
    if not source.is_file() or source.suffix.lower() != '.csv':
        raise ValueError('Select one raw event CSV')
    output = _output_directory(source, output_dir)
    original_hash = _sha256(source)
    with source.open(encoding='utf-8-sig', newline='') as stream:
        raw = list(csv.DictReader(stream))
    sessions = {str(row.get('SessionId', '')).strip() for row in raw}
    if len(sessions) != 1 or '' in sessions:
        raise ValueError('A raw CSV must contain one nonempty SessionId')
    # Physical-memory features have no model attached here. Preserve the logged
    # acquisition radii and state this choice; TEST replays its frozen model.
    logged = {(float(r['P2PlayRadiusSmallMm']), float(r['P2PlayRadiusLargeMm']))
              for r in raw if r.get('P2PlayRadiusSmallMm') and r.get('P2PlayRadiusLargeMm')}
    if len(logged) > 1 or any(not math.isfinite(v) or v <= 0 for pair in logged for v in pair):
        raise ValueError('Invalid or changing logged physical-memory radii')
    radii = list(next(iter(logged))) if logged else list(EventLearning().p2_play_radii_mm)
    datasets = {}
    for version, name, width in ((9, 'gp32', 32), (10, 'pmgp60', 60)):
        api = EventLearning(feature_version=version, p2_play_radii_mm=radii)
        samples, metadata = api._build_gpr_samples_from_csvs([str(source)], purpose='evaluation')
        datasets[name] = (samples, metadata['sample_flow'])
        if any(len(s['features']) != width for s in samples):
            raise ValueError('Unexpected feature width in event replay')
    keys = [{(s['session_id'], s['sample_k']) for s in entry[0]} for entry in datasets.values()]
    if keys[0] != keys[1]:
        raise ValueError('GP32 and PMGP60 event identities differ')
    quality, reasons = [], Counter()
    for row in raw:
        valid = int(row['MeasurementValid']) == 1
        finite = all(math.isfinite(float(row[k])) for k in ('X1', 'Y1', 'X2', 'Y2', 'Act_q1', 'Act_q2', 'Act_q3', 'Act_q4'))
        role = str(row.get('EventRole') or 'sweep').lower()
        extra = '|'.join(s for s, bad in (('nonfinite_axis_state', not finite), ('non_sweep_role', role != 'sweep')) if bad)
        if not valid:
            reasons[str(row['InvalidReason'])] += 1
        quality.append(dict(SourceSession=row['SessionId'], BoundaryIndex=row['BoundaryIndex'],
            SegmentId=row.get('SegmentId', 0) or 0, EventRole=role,
            MeasurementValid=int(valid), FiniteAxisState=int(finite),
            EvaluationBoundaryEligible=int(valid and finite and role == 'sweep'),
            InvalidReason=row['InvalidReason'], DerivedInvalidReason=extra))
        quality[-1].update({name: row.get(name, '') for name in _QUALITY_COLUMNS})
    design = {}
    design_path = source.with_name(source.stem + '_sweep_design.json')
    if design_path.is_file():
        design = json.loads(design_path.read_text(encoding='utf-8-sig'))
    report = dict(schema_version=1, source_csv=str(source), source_sha256=original_hash,
        output_directory=str(output), source_unchanged=True, session_id=next(iter(sessions)),
        measurement_policy=metadata['measurement_policy'],
        quality_thresholds={name: design[name] for name in _DESIGN_THRESHOLDS if name in design},
        requested_commands=design.get('RequestedCommands'), recorded_commands=max(0, len(raw)-1),
        total_boundaries=len(raw), invalid_boundaries=sum(not q['MeasurementValid'] for q in quality),
        eligible_boundaries=sum(q['EvaluationBoundaryEligible'] for q in quality),
        invalid_reasons=dict(reasons), common_event_count=len(keys[0]),
        status='ok' if keys[0] else 'no_valid_events',
        purpose='posthoc_event_selection_only_no_model_fit_or_scoring',
        physical_memory_radii_mm=radii, physical_memory_radii_source='logged_CSV_or_default',
        sample_flow={name: flow for name, (samples, flow) in datasets.items()},
        rules=['Original boundary indices and all raw rows are retained.',
               'Replay validates schema, complete DONE, timing, frames, conditions and finite axis states.',
               'Each event needs four consecutive valid sweep boundaries in one segment.',
               'Invalid boundaries and segment changes break history; no gaps are joined.',
               'Evaluation adds no FIT-domain label truncation or FIT edge guard.',
               'Recorded MeasurementValid already includes acquisition motion-mismatch rejection.',
               'No filtering by model prediction error; read-only TEST selects the original CSV.',
               'PMGP60 table uses logged acquisition radii; TEST uses frozen model radii.'])
    if _sha256(source) != original_hash:
        raise ValueError('Raw CSV changed during event replay')
    output.mkdir(exist_ok=True)
    _atomic_write(output / 'boundary_quality.csv', quality, list(quality[0]))
    for name, (samples, flow) in datasets.items():
        width = 32 if name == 'gp32' else 60
        fields = ['SourceSession', 'SampleIndex', 'SegmentId', 'SourceFile', 'Boundary_km2',
                  'Boundary_km1', 'Boundary_k', 'Boundary_kp1', 'FitDomain', 'FitGuard']
        fields += ['Feature_%02d' % (i+1) for i in range(width)] + ['TrueResidual_%d' % (i+1) for i in range(4)]
        events = []
        for sample in samples:
            k = sample['sample_k']
            values = [sample['session_id'], k, sample['segment_id'], sample['source_file'],
                      k-2, k-1, k, k+1, sample['fit_domain'], sample['fit_guard']]
            values += [float(v) for v in sample['features']] + [float(v) for v in sample['target_delta_d']]
            events.append(dict(zip(fields, values)))
        _atomic_write(output / ('events_' + name + '.csv'), events, fields)
    if _sha256(source) != original_hash:
        raise ValueError('Raw CSV changed while exporting event tables')
    _atomic_write(output / 'filter_report.json', document=report)
    return report
