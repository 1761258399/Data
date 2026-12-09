"""Run cancellation, fresh endpoint collection, and durable attempt journaling."""
import json
import math
import os
import queue
import threading
import time
import uuid
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


class PoseBoundaryCollector:
    """Incremental raw-pose window; offer never waits for another frame."""
    def __init__(self,start,deadline,count,min_fraction=.8):
        if not np.isfinite([start,deadline]).all() or deadline<=start or int(count)<1:
            raise ValueError('Invalid pose window')
        self.start,self.deadline,self.count=float(start),float(deadline),int(count)
        self.minimum=max(1,int(math.ceil(self.count*float(min_fraction))))
        self.rows=[];self.frame_ids=set();self.capture_evidence=[]

    def offer(self,frame_id,receive,now,matrix,axes,quality=np.nan,capture_evidence=None):
        if (self.finished(now) or frame_id in self.frame_ids or receive<self.start or receive>now+1e-6):return False
        a=np.asarray(matrix,float).reshape(4,4);q=np.asarray(axes,float).reshape(4)
        if frame_id<0 or not np.isfinite([receive,now]).all() or not np.isfinite(a).all() or not np.isfinite(q).all():return False
        if (not np.allclose(a[3],[0,0,0,1],atol=1e-6) or
                not np.allclose(a[:3,:3].T@a[:3,:3],np.eye(3),atol=1e-5) or np.linalg.det(a[:3,:3])<0):return False
        self.frame_ids.add(int(frame_id));self.rows.append((int(frame_id),float(receive),a.copy(),q.copy(),float(quality)))
        self.capture_evidence.append(dict(capture_evidence or {}))
        return True

    def finished(self,now):return len(self.rows)>=self.count or now>=self.deadline

    def result(self):
        rows=self.rows
        meta=dict(frame_count=len(rows),target_frame_count=self.count,start_frame_id=rows[0][0] if rows else -1,
            end_frame_id=rows[-1][0] if rows else -1,span_ms=1000*(rows[-1][1]-rows[0][1]) if rows else 0.,
            translation_rms_mm=np.nan,rotation_rms_deg=np.nan,axis_rms_max_mm=np.nan,axis_range_max_mm=np.nan,quality_mean=np.nan)
        if not rows:return None,meta,'ndi_average_insufficient_frames:0'
        matrices=np.asarray([r[2] for r in rows]);q=np.asarray([r[3] for r in rows])
        avg=np.eye(4);avg[:3,3]=matrices[:,:3,3].mean(0)
        rotations=Rotation.from_matrix(matrices[:,:3,:3]);rmean=rotations.mean();avg[:3,:3]=rmean.as_matrix()
        angles=(rmean.inv()*rotations).magnitude()*180/np.pi
        quality=np.asarray([r[4] for r in rows]);valid_quality=quality[np.isfinite(quality)]
        meta.update(translation_rms_mm=float(np.sqrt(np.mean(np.sum((matrices[:,:3,3]-avg[:3,3])**2,axis=1)))),
            rotation_rms_deg=float(np.sqrt(np.mean(angles**2))),
            axis_rms_max_mm=float(np.sqrt(np.mean((q-q.mean(0))**2,axis=0)).max()),
            axis_range_max_mm=float(np.ptp(q,axis=0).max()),quality_mean=float(valid_quality.mean()) if len(valid_quality) else np.nan)
        evidence=self.capture_evidence
        meta['capture_frame_evidence']=evidence
        if evidence and all(item.get('valid') for item in evidence):
            meta['capture_interval']=dict(valid=True,
                capture_host_s=float(np.mean([item['capture_host_s'] for item in evidence])),
                lower_host_s=min(item['lower_host_s'] for item in evidence),
                upper_host_s=max(item['upper_host_s'] for item in evidence),
                mapping_digest=evidence[0]['mapping_digest'],clock_mode=evidence[0]['clock_mode'])
        reason='' if len(rows)>=self.minimum else f'ndi_average_insufficient_frames:{len(rows)}'
        return avg,meta,reason


class RunLifecycle:
    PHASES = {'IDLE', 'PREPARING', 'RUNNING', 'WAITING_DONE', 'SETTLING',
              'FINAL_SAMPLING', 'EXPORTING', 'STOPPING', 'FAULT', 'RESYNC_REQUIRED'}

    def __init__(self):
        self.phase, self.reason, self.token = 'IDLE', '', 0

    @property
    def busy(self):
        return self.phase != 'IDLE'

    def invalidate(self):
        self.token += 1
        return self.token

    def transition(self, phase, reason=''):
        if phase not in self.PHASES:
            raise ValueError('Unknown lifecycle phase: ' + str(phase))
        # A lost hardware ledger cannot be cleared by a late sampling callback.
        if self.phase in ('FAULT', 'RESYNC_REQUIRED') and phase not in (
                'FAULT', 'RESYNC_REQUIRED', 'PREPARING', 'WAITING_DONE', 'STOPPING', 'IDLE'):
            return False
        if phase == 'IDLE' and self.phase in ('FAULT', 'RESYNC_REQUIRED') and reason != 'home_complete':
            return False
        self.phase, self.reason = phase, str(reason)
        return True


class FinalSampler:
    def __init__(self, token, start, deadline, count):
        if not math.isfinite(start) or not math.isfinite(deadline) or deadline <= start or count < 1:
            raise ValueError('Invalid final-sampling budget')
        self.token, self.start, self.deadline, self.count = token, start, deadline, int(count)
        self.frame_ids, self.samples = set(), []

    def offer(self, frame_id, receive_time, now, measure, quality=None, device_time=None):
        if self.finished(now) or measure is None or frame_id in self.frame_ids:
            return False
        if (not math.isfinite(receive_time) or receive_time < self.start
                or receive_time > now + 1e-6 or now < self.start or int(frame_id) < 0):
            return False
        value = np.asarray(measure, float).reshape(-1)
        if value.size != 2 or not np.all(np.isfinite(value)) or np.any(value < 0):
            return False
        self.frame_ids.add(int(frame_id))
        self.samples.append({'frame_id': int(frame_id), 'receive_time': float(receive_time),
                             'error_mm': float(value[0]), 'angle_deg': float(value[1]),
                             'quality': quality, 'device_time': device_time})
        return True

    def finished(self, now):
        return len(self.samples) >= self.count or now >= self.deadline

    def result(self):
        values = np.asarray([[s['error_mm'], s['angle_deg']] for s in self.samples])
        has_samples = bool(len(self.samples))
        valid = len(self.samples) >= max(1,int(math.ceil(.8*self.count)))
        return {'FinalMeasurementValid': valid, 'ValidFinalSamples': len(self.samples),
                'MinimumFinalSamples':max(1,int(math.ceil(.8*self.count))),
                'RequestedFinalSamples': self.count, 'FinalSamplingComplete': len(self.samples) >= self.count,
                'MeasuredFinalError': float(values[:, 0].mean()) if has_samples else None,
                'MeasuredFinalAngle': float(values[:, 1].mean()) if has_samples else None,
                'FrameIds': sorted(self.frame_ids),
                'ReferenceSource': 'NDI_surface_intersection_raw',
                'FinalSamplingStartMonoTime': self.start, 'FinalSamplingDeadlineMonoTime': self.deadline,
                'FinalSamplingEndMonoTime': max((s['receive_time'] for s in self.samples),default=None)}


def json_value(value):
    """Keep unavailable diagnostics as null; never emit nonstandard JSON NaN."""
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError('Unsupported journal value: ' + type(value).__name__)


def recover_attempts(path):
    """Return started runs lacking an end record; do not invent successful outcomes."""
    runs, malformed = {}, []
    if not Path(path).exists():
        return {'incomplete_runs': [], 'malformed_lines': []}
    with open(path, encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except (ValueError, TypeError):
                malformed.append(number)
                continue
            if row.get('Event') == 'attempt_start':
                runs[row['RunId']] = row
            elif row.get('Event') == 'attempt_end':
                runs.pop(row.get('RunId'), None)
    return {'incomplete_runs': list(runs.values()), 'malformed_lines': malformed}


class AttemptJournal:
    """Motion may begin only after poll() acknowledges fsync of attempt_start."""
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.recovery = recover_attempts(path)
        # Separate a torn last line before append, preserving all original bytes.
        if Path(path).exists() and Path(path).stat().st_size:
            with open(path, 'rb+') as stream:
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b'\n':
                    stream.seek(0, os.SEEK_END); stream.write(b'\n'); stream.flush(); os.fsync(stream.fileno())
        self._requests, self._results = queue.Queue(), queue.Queue()
        self._closed, self._failed = False, None
        self._lock = threading.Lock()
        self._worker = threading.Thread(target=self._write_loop, daemon=True, name='module1-journal')
        self._worker.start()

    def append(self, event_type, run_id, **fields):
        with self._lock:
            if self._closed or self._failed:
                raise OSError(self._failed or 'Attempt journal closed')
            identifier = uuid.uuid4().hex
            record = json_value(dict(fields, Event=str(event_type), RunId=str(run_id),
                                     EventId=identifier, WallTime=time.time(), HostMonoTime=time.monotonic(),
                                     SchemaVersion=2))
            self._requests.put(record)
            return identifier

    def _write_loop(self):
        while True:
            row = self._requests.get()
            if row is None:
                self._requests.task_done(); return
            result = {k: row[k] for k in ('Event', 'RunId', 'EventId')}
            try:
                if self._failed:
                    raise OSError(self._failed)
                payload = (json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
                with open(self.path, 'ab', buffering=0) as stream:
                    written = stream.write(payload)
                    if written != len(payload):
                        raise OSError('Short journal write')
                    os.fsync(stream.fileno())
                result['ok'] = True
            except Exception as error:
                self._failed = str(error)
                result.update(ok=False, error=str(error))
            self._results.put(result)
            self._requests.task_done()

    def poll(self):
        values = []
        while True:
            try:
                values.append(self._results.get_nowait())
            except queue.Empty:
                return values

    def close(self, wait=True):
        with self._lock:
            if not self._closed:
                self._closed = True
                self._requests.put(None)
        if wait:
            self._worker.join(timeout=5.)
            if self._worker.is_alive():
                raise TimeoutError('Journal did not drain')
