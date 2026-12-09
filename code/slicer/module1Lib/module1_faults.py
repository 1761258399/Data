"""E6 independent fault/physical-stop reports for static or dynamic attempts.

No device access. Software STOP/ACK times are never promoted to physical stop
measurements. Every external timestamp is replayed from retained clock evidence.
"""
import csv
import hashlib
import json
import math
import os
from pathlib import Path

try:
    from .module1_metrology import ClockMapping, atomic_new
except ImportError:
    from module1_metrology import ClockMapping, atomic_new


PHYSICAL_FAULT_STOP_FIELDS = [
    'RunId', 'FaultId', 'FaultType', 'FaultMonoTime', 'MechanicalStopMonoTime',
    'IndependentReference', 'ClockDomain', 'ReferenceSystem', 'CalibrationId',
    'StopCriterion', 'FaultClockEvidencePath', 'FaultClockEvidenceSha256',
    'FaultDeviceExposureTime', 'FaultHostReceiveMonoTime', 'FaultTimeUncertaintyS',
    'StopClockEvidencePath', 'StopClockEvidenceSha256', 'StopDeviceExposureTime',
    'StopHostReceiveMonoTime', 'StopTimeUncertaintyS']

DEFAULT_FAULT_EVENTS = ('FaultObserved', 'NdiDropoutRequested', 'NdiDropoutStart', 'PaperWatchdog')
SOFTWARE_STOP_EVENTS = ('StopRequested', 'StopAcknowledged')


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _number(value, name, nonnegative=False):
    try:
        result = float(value)
    except (ValueError, TypeError):
        raise ValueError(name + ' must be finite')
    if not math.isfinite(result) or (nonnegative and result < 0):
        raise ValueError(name + ' must be finite and nonnegative')
    return result


def _configuration(value):
    if isinstance(value, (str, os.PathLike)):
        path = Path(value).resolve()
        digest = _hash(path)
        cfg = json.loads(path.read_text(encoding='utf-8-sig'))
        return cfg, dict(path=str(path), sha256=digest)
    # Round-trip rejects non-JSON inputs/NaN and isolates the report configuration.
    return json.loads(json.dumps(value, allow_nan=False)), None


def _write_csv(path, rows, empty_fields):
    with Path(path).open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, list(rows[0]) if rows else empty_fields)
        writer.writeheader()
        writer.writerows(rows)


def _event_time(event):
    name = event['Event']
    if name == 'StopRequested':
        value = event.get('RequestMonoTime', event.get('HostMonoTime'))
    elif name == 'StopAcknowledged':
        value = event.get('AckMonoTime', event.get('HostMonoTime'))
    elif name == 'PaperWatchdog':
        value = (event.get('Watchdog') or {}).get('triggered_monotonic', event.get('HostMonoTime'))
    else:
        value = event.get('FaultMonoTime', event.get('HostMonoTime'))
    return _number(value, name + ' monotonic time')


def fault_stop_report(journal_jsonl, physical_stop_csv, config, new_output_dir):
    """Join every logged STOP and independent fault/stop measurement by RunId.

    ``physical_fault_stops.csv`` uses PHYSICAL_FAULT_STOP_FIELDS. A measured
    fault is required for a physical row. A missing mechanical stop is blank,
    with all Stop* evidence columns blank. Both actual observations retain
    separate device/receipt times even when they use one clock mapping.

    Config keys: schema_version=1, time_uncertainty_semantics='absolute_bound',
    max_time_uncertainty_s, stop_window_s,
    require_attempt_start (bool), fault_types (nonempty predeclared list),
    fault_event_names (optional), mechanical_stop_latency_limit_s (optional).
    Software event times describe detection/request/ACK only; no physical
    latency is assigned to an unmatched software event. Empty external CSV
    (header only) is allowed and produces an explicit missing-evidence report.
    """
    journal_path, measurements_path = Path(journal_jsonl).resolve(), Path(physical_stop_csv).resolve()
    sources = dict(journal=dict(path=str(journal_path), sha256=_hash(journal_path)),
                   physical_measurements=dict(path=str(measurements_path), sha256=_hash(measurements_path)))
    cfg, config_source = _configuration(config)
    if not isinstance(cfg, dict) or cfg.get('schema_version') != 1:
        raise ValueError('Fault report configuration requires schema_version 1')
    if cfg.get('time_uncertainty_semantics') != 'absolute_bound':
        raise ValueError('Physical latency intervals require declared absolute timing bounds')
    max_uncertainty = _number(cfg.get('max_time_uncertainty_s'), 'max_time_uncertainty_s', True)
    stop_window = _number(cfg.get('stop_window_s'), 'stop_window_s', True)
    if stop_window <= 0:
        raise ValueError('stop_window_s must be positive')
    if not isinstance(cfg.get('require_attempt_start'), bool):
        raise ValueError('Explicitly declare require_attempt_start')
    fault_types = cfg.get('fault_types')
    fault_events = cfg.get('fault_event_names', list(DEFAULT_FAULT_EVENTS))
    for name, values in (('fault_types', fault_types), ('fault_event_names', fault_events)):
        if (not isinstance(values, list) or not values or
                any(not isinstance(v, str) or not v.strip() for v in values) or len(set(values)) != len(values)):
            raise ValueError(name + ' must contain distinct nonempty strings')
    limit = cfg.get('mechanical_stop_latency_limit_s')
    if limit is not None:
        limit = _number(limit, 'mechanical_stop_latency_limit_s', True)
    starts, ends, journal = {}, {}, []
    with journal_path.open(encoding='utf-8-sig') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError('Invalid journal JSON at line ' + str(line_number)) from error
            if not isinstance(row, dict) or not row.get('Event'):
                raise ValueError('Journal event object required at line ' + str(line_number))
            if row['Event'] == 'attempt_start':
                if not row.get('RunId') or row['RunId'] in starts:
                    raise ValueError('Missing or duplicate attempt_start RunId')
                _number(row.get('HostMonoTime'), 'attempt_start HostMonoTime')
                starts[row['RunId']] = row
            if row['Event'] == 'attempt_end':
                if not row.get('RunId') or row['RunId'] in ends:
                    raise ValueError('Missing or duplicate attempt_end RunId')
                _number(row.get('HostMonoTime'), 'attempt_end HostMonoTime')
                ends[row['RunId']] = row
            if row['Event'] in set(SOFTWARE_STOP_EVENTS).union(fault_events):
                if not row.get('RunId'):
                    raise ValueError('Fault/STOP event requires its actual RunId')
                journal.append(dict(source_line=line_number, run_id=str(row['RunId']),
                                    event=row['Event'], time=_event_time(row), raw_event=row))
    with measurements_path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(PHYSICAL_FAULT_STOP_FIELDS).issubset(fields):
            raise ValueError('Physical fault/stop CSV is missing required fields or has duplicate headers')
        raw_measurements = list(reader)
    mappings, seen, verified = {}, set(), []

    def verify_clock(row, prefix, declared):
        names = [prefix + suffix for suffix in ('ClockEvidencePath', 'ClockEvidenceSha256',
                                                'HostReceiveMonoTime', 'TimeUncertaintyS')]
        if any(not str(row.get(key) or '').strip() for key in names):
            raise ValueError(prefix + ' needs retained clock evidence, original receipt time and uncertainty')
        uncertainty = _number(row[prefix + 'TimeUncertaintyS'], prefix + 'TimeUncertaintyS', True)
        if uncertainty > max_uncertainty:
            raise ValueError(prefix + ' uncertainty exceeds the predeclared maximum')
        path = (measurements_path.parent / row[prefix + 'ClockEvidencePath']).resolve()
        digest = _hash(path)
        if digest != row[prefix + 'ClockEvidenceSha256']:
            raise ValueError(prefix + ' clock evidence file SHA256 differs')
        if path not in mappings:
            mappings[path] = (ClockMapping.from_document(str(path)), digest)
        clock, cached_hash = mappings[path]
        if cached_hash != digest:
            raise ValueError('Clock evidence changed during analysis')
        mapped = clock.map_exposure(device_time=row.get(prefix + 'DeviceExposureTime') or None,
                                    receive_time=row[prefix + 'HostReceiveMonoTime'])
        if (not mapped['valid'] or uncertainty + 1e-9 < mapped['uncertainty_s'] or
                not mapped['lower_host_s'] - 1e-9 <= declared <= mapped['upper_host_s'] + 1e-9):
            raise ValueError(prefix + ' timestamp is unsupported by independently retained clock evidence')
        return dict(path=str(path), sha256=digest, mapping_digest=clock.mapping_digest,
                    uncertainty_s=uncertainty, lower_host_s=mapped['lower_host_s'], upper_host_s=mapped['upper_host_s'],
                    bound_scope=mapped.get('bound_scope', clock.parameters.get('evidence_scope', 'measured_clock_range')))

    for row_number, raw in enumerate(raw_measurements, 2):
        if None in raw or any(value is None for value in raw.values()):
            raise ValueError('Malformed physical CSV row ' + str(row_number))
        row = dict(raw)
        key = (row['RunId'], row['FaultId'])
        if (not all(key) or key in seen or row['IndependentReference'] != '1' or
                row['ClockDomain'] != 'host_monotonic' or row['FaultType'] not in fault_types or
                not row['ReferenceSystem'].strip() or not row['CalibrationId'].strip() or not row['StopCriterion'].strip()):
            raise ValueError('Each independent physical fault needs a unique ID, instrument/calibration and stop criterion')
        seen.add(key)
        if cfg['require_attempt_start'] and row['RunId'] not in starts:
            raise ValueError('Physical measurement RunId has no persisted actual attempt_start')
        fault = _number(row['FaultMonoTime'], 'FaultMonoTime')
        if row['RunId'] in starts and fault < float(starts[row['RunId']]['HostMonoTime']):
            raise ValueError('Observed fault precedes its actual attempt_start')
        if row['RunId'] in ends and fault > float(ends[row['RunId']]['HostMonoTime']):
            raise ValueError('Observed fault is after its actual attempt_end')
        fault_clock = verify_clock(row, 'Fault', fault)
        stop = _number(row['MechanicalStopMonoTime'], 'MechanicalStopMonoTime') if row['MechanicalStopMonoTime'].strip() else None
        if stop is not None and stop < fault:
            raise ValueError('Mechanical stop precedes observed fault')
        if stop is None:
            if any(row[k].strip() for k in PHYSICAL_FAULT_STOP_FIELDS if k.startswith('Stop') and k != 'StopCriterion'):
                raise ValueError('Missing mechanical stop cannot contain fabricated Stop* clock observations')
            stop_clock = None
        else:
            stop_clock = verify_clock(row, 'Stop', stop)
        verified.append(dict(row=row, source_row_number=row_number, fault=fault, stop=stop,
                             fault_clock=fault_clock, stop_clock=stop_clock))
    if len({(r['row']['RunId'], r['fault']) for r in verified}) != len(verified):
        raise ValueError('Duplicate fault time in the same actual RunId')
    verified.sort(key=lambda r: (r['row']['RunId'], r['fault']))
    records, matched_software_lines = [], set()
    for index, item in enumerate(verified):
        row, fault, stop = item['row'], item['fault'], item['stop']
        future = [r['fault'] for r in verified[index + 1:] if r['row']['RunId'] == row['RunId']]
        upper = min(fault + stop_window, future[0]) if future else fault + stop_window
        events = [e for e in journal if e['run_id'] == row['RunId'] and fault <= e['time'] < upper]
        requests = [e for e in events if e['event'] == 'StopRequested']
        acknowledgements = [e for e in events if e['event'] == 'StopAcknowledged']
        matched_software_lines.update(e['source_line'] for e in events)
        latency = stop - fault if stop is not None else None
        uncertainty = item['fault_clock']['uncertainty_s'] + item['stop_clock']['uncertainty_s'] if stop is not None else None
        bound = [max(0., latency - uncertainty), latency + uncertainty] if latency is not None else [None, None]
        metric = dict(RunId=row['RunId'], FaultId=row['FaultId'], FaultType=row['FaultType'],
            FaultMonoTime=fault, MechanicalStopMonoTime=stop, IndependentMechanicalStopAvailable=stop is not None,
            PhysicalStopLatency_s=latency, PhysicalStopLatencyLower_s=bound[0], PhysicalStopLatencyUpper_s=bound[1],
            PhysicalTimingUncertaintyBound_s=uncertainty,
            StopRequestCount=len(requests), StopAckCount=len(acknowledgements),
            FirstStopRequestMonoTime=min((e['time'] for e in requests), default=None),
            FirstStopAckMonoTime=min((e['time'] for e in acknowledgements), default=None),
            SoftwareRequestLatency_s=min((e['time'] - fault for e in requests), default=None),
            SoftwareAckLatency_s=min((e['time'] - fault for e in acknowledgements), default=None),
            PredeclaredStopLatencyLimit_s=limit,
            MeetsPredeclaredPhysicalLatencyLimit=(bound[1] <= limit) if stop is not None and limit is not None else None,
            ReferenceSystem=row['ReferenceSystem'], CalibrationId=row['CalibrationId'], StopCriterion=row['StopCriterion'],
            SourceRowNumber=item['source_row_number'], MeasurementStatus='independent_stop_measured' if stop is not None else 'missing_independent_mechanical_stop')
        metric['NextFaultBeforeMechanicalStop'] = bool(future and stop is not None and future[0] < stop)
        records.append(dict(metrics=metric, raw_measurement=row, fault_clock=item['fault_clock'],
                            stop_clock=item['stop_clock'], linked_software_events=events))
    software_rows = [dict(RunId=e['run_id'], Event=e['event'], EventMonoTime=e['time'], SourceLine=e['source_line'],
        MatchedIndependentFault=e['source_line'] in matched_software_lines,
        MechanicalStopConfirmedBySoftwareEvent=False,
        Origin=e['raw_event'].get('Origin', ''), Reason=e['raw_event'].get('Reason', ''),
        RawEventJSON=json.dumps(e['raw_event'], sort_keys=True, ensure_ascii=False, allow_nan=False)) for e in journal]
    for source in sources.values():
        if _hash(source['path']) != source['sha256']:
            raise ValueError('Source changed during fault analysis')
    if config_source and _hash(config_source['path']) != config_source['sha256']:
        raise ValueError('Configuration changed during fault analysis')
    for path, (_, digest) in mappings.items():
        if _hash(path) != digest:
            raise ValueError('Clock evidence changed during fault analysis')
    out = Path(new_output_dir).resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(schema_version=1, experiment='E6_static_or_dynamic_fault_stop', run_directory=str(out),
        sources=sources, config_source=config_source, configuration=cfg, records=records,
        software_events=journal, independent_fault_measurements=len(records),
        independent_mechanical_stops=sum(r['metrics']['IndependentMechanicalStopAvailable'] for r in records),
        missing_independent_mechanical_stops=sum(not r['metrics']['IndependentMechanicalStopAvailable'] for r in records),
        software_stop_requests=sum(e['event'] == 'StopRequested' for e in journal),
        software_stop_acknowledgements=sum(e['event'] == 'StopAcknowledged' for e in journal),
        unmatched_software_events=[e for e in journal if e['source_line'] not in matched_software_lines],
        unmatched_physical_run_ids=sorted({r['row']['RunId'] for r in verified} - set(starts)),
        event_time_semantics='software detection/request/ACK never establishes mechanical stopping',
        uncertainty_semantics='sum of separately declared conservative absolute timing bounds; no covariance reduction',
        physical_completeness='complete_for_supplied_independent_fault_rows' if records and all(r['metrics']['IndependentMechanicalStopAvailable'] for r in records) else 'independent_stop_evidence_missing',
        coverage_note='Inspect unmatched software events; no inference that the supplied physical CSV contains every actual fault.')
    _write_csv(out / 'fault_stop_metrics.csv', [r['metrics'] for r in records], ['RunId', 'FaultId', 'MeasurementStatus'])
    _write_csv(out / 'software_stop_events.csv', software_rows, ['RunId', 'Event', 'EventMonoTime', 'SourceLine'])
    atomic_new(out / 'fault_stop_summary.json', report)
    return report
