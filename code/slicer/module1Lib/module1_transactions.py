"""Quantized commands and single-inflight legacy serial transactions.

The firmware's bare DONE has no transaction ID. Epoch/token checks reject
host-stale work; an on-wire delayed duplicate after a new write cannot be
identified. This protocol limit is reported rather than hidden.
"""
from dataclasses import dataclass, field
import math
import queue
import threading
import time
import uuid
import numpy as np


def _four(values):
    q = np.asarray(values, float).reshape(4)
    if not np.all(np.isfinite(q)):
        raise ValueError('Four-axis coordinates must be finite')
    return q


def _quantize(values):
    return tuple(float(format(float(x), '.4f')) for x in _four(values))


@dataclass(frozen=True)
class CommandPlan:
    command_id: str
    connection_epoch: int
    requested_target: tuple
    serialized_target: tuple
    previous_target: tuple
    increment: tuple
    ledger_quality: str
    nominal_target: tuple = None
    session_id: str = ''
    run_id: str = ''
    control_profile_digest: str = ''
    feature_version: str = ''
    prediction_record: object = None

    @property
    def no_motion(self):
        return all(abs(x) < 1e-12 for x in self.increment)

    @property
    def payload(self):
        return 'GOTO ' + ' '.join(f'{axis} {value:.4f}' for axis, value in
                                    zip(('X1', 'Y1', 'X2', 'Y2'), self.serialized_target))


class CommandLedger:
    def __init__(self, target=(0., 0., 0., 0.), quality='estimated', position_limit=20.):
        self.target, self.quality = _quantize(target), str(quality)
        self.position_limit = float(position_limit)

    def invalidate(self):
        self.quality = 'invalid'

    def home(self):
        self.target, self.quality = (0., 0., 0., 0.), 'homed'

    def plan(self, target, connection_epoch=0, nominal_target=None, session_id='', run_id='',
             control_profile_digest='', feature_version='', prediction_record=None,
             step_limit=None, relative_bound=None):
        if self.quality == 'invalid':
            raise ValueError('Command ledger invalid; physical HOME required')
        requested, previous = _four(target), _four(self.target)
        if np.max(np.abs(requested)) > self.position_limit + 1e-9:
            raise ValueError('Target outside configured +/-20 mm command envelope')
        quantized = np.asarray(_quantize(requested))
        if step_limit is not None:
            limit = float(step_limit)
            if not math.isfinite(limit) or limit <= 0:
                raise ValueError('Invalid step limit')
            # Choose a lattice point inside the component step box, even at a half tick.
            low = np.ceil((previous - limit - 1e-10) * 1e4) / 1e4
            high = np.floor((previous + limit + 1e-10) * 1e4) / 1e4
            quantized = np.clip(quantized, low, high)
        nominal = None if nominal_target is None else _quantize(nominal_target)
        if relative_bound is not None:
            rho = float(relative_bound)
            if nominal is None or not math.isfinite(rho) or rho < 0:
                raise ValueError('A finite relative bound requires a nominal target')
            nominal_q = _four(nominal)
            if np.max(np.abs(nominal_q)) > self.position_limit + 1e-9:
                raise ValueError('Nominal target outside travel envelope')
            if step_limit is not None and np.max(np.abs(nominal_q - previous)) > limit + 1e-9:
                raise ValueError('Nominal target violates serialized step bound')
            # Falling back to the feasible nominal lattice point is always valid.
            # No extra GP iteration or post-prediction hidden rounding is introduced.
            if np.linalg.norm(quantized - nominal_q) > rho * np.linalg.norm(nominal_q - previous) + 1e-12:
                quantized = nominal_q
        serialized = _quantize(quantized)
        increment = tuple(float(a - b) for a, b in zip(serialized, self.target))
        return CommandPlan(uuid.uuid4().hex, int(connection_epoch), tuple(requested),
                           serialized, self.target, increment, self.quality, nominal,
                           str(session_id), str(run_id), str(control_profile_digest),
                           str(feature_version), prediction_record)

    def complete(self, plan):
        if plan.previous_target != self.target or plan.ledger_quality != self.quality:
            raise ValueError('Completion refers to a stale command ledger')
        self.target = plan.serialized_target


@dataclass
class Transaction:
    command_id: str
    connection_epoch: int
    cancellation_token: int
    kind: str
    payload: str
    plan: object = None
    state: str = 'queued'
    queued_time: float = field(default_factory=time.monotonic)
    write_started_time: float = None
    written_time: float = None
    done_time: float = None
    context: dict = field(default_factory=dict)
    early_done_time: float = None


@dataclass(frozen=True)
class WriteResult:
    command_id: str
    connection_epoch: int
    state: str
    host_mono_time: float
    bytes_written: int = 0
    error: str = ''


class SerialTransport:
    def __init__(self, serial_factory=None):
        self.serial_factory = serial_factory
        self.connected, self.resync_required = False, True
        self.connection_epoch = self.cancellation_token = 0
        self.active_motion_id = self.last_submission_id = None
        self.transactions, self.read_error = {}, ''
        self._serial = None
        self._lock = threading.RLock()
        self._requests, self._results = queue.PriorityQueue(), queue.Queue()
        self._sequence, self._worker, self._closing = 0, None, False
        self.pending_stop_id = None

    def open(self, port, baud_rate):
        self.close()
        try:
            if self.serial_factory is None:
                import serial
                self.serial_factory = serial.Serial
            device = self.serial_factory(port, int(baud_rate), timeout=0, write_timeout=.5)
            for name in ('reset_input_buffer', 'reset_output_buffer'):
                if hasattr(device, name):
                    getattr(device, name)()
            with self._lock:
                self.connection_epoch += 1
                self.cancellation_token += 1
                self._serial, self.connected, self._closing = device, True, False
                self.resync_required, self.active_motion_id, self.read_error = True, None, ''
                self.pending_stop_id = None
                self._requests, self._results = queue.PriorityQueue(), queue.Queue()
                self._worker = threading.Thread(target=self._write_loop,
                    args=(self.connection_epoch, device, self._requests), daemon=True, name='module1-serial')
                self._worker.start()
            return True
        except Exception as error:
            self.read_error, self.connected = str(error), False
            return False

    def close(self):
        # Disconnect/shutdown only: best-effort bounded STOP drain before closing.
        drain_stop = self.pending_stop_id
        if self.connected and self.active_motion_id is not None:
            if self.send('STOP'):
                drain_stop=self.last_submission_id
        if self.connected and drain_stop in self.transactions:
            deadline=time.monotonic()+1.1
            while time.monotonic()<deadline:
                if self.transactions[drain_stop].state not in ('queued','writing'):break
                time.sleep(.002)
        with self._lock:
            self._closing, self.connected, self.resync_required = True, False, True
            self.cancellation_token += 1
            for txn in self.transactions.values():
                if txn.state in ('queued', 'writing', 'written', 'done'):
                    txn.state = 'cancelled'
            self.active_motion_id = None
            self._sequence += 1
            self._requests.put((-100, self._sequence, None))
            device, self._serial = self._serial, None
        if device is not None:
            try:
                device.close()
            except Exception:
                pass

    def send(self, command, plan=None):
        command = str(command).strip()
        kind = command.split()[0].upper() if command else ''
        if not command or '\n' in command or '\r' in command:
            return False
        with self._lock:
            if not self.connected:
                return False
            if kind == 'STOP':
                self.cancellation_token += 1
                self.resync_required = True
                if self.active_motion_id:
                    self.transactions[self.active_motion_id].state = 'cancelled'
                self.active_motion_id = None
                for item in self.transactions.values():
                    if item.state == 'queued':
                        item.state = 'cancelled'
            elif kind in ('GOTO', 'HOME'):
                if self.active_motion_id is not None or (kind == 'GOTO' and self.resync_required):
                    return False
                if kind == 'GOTO' and (not isinstance(plan, CommandPlan)
                        or plan.connection_epoch != self.connection_epoch or plan.no_motion
                        or plan.payload != command or plan.ledger_quality not in ('homed', 'valid')):
                    return False
            elif kind not in ('SPEED', 'ACCEL', 'STATUS', 'PING'):
                return False
            identifier = plan.command_id if plan is not None else uuid.uuid4().hex
            if identifier in self.transactions:
                return False
            txn = Transaction(identifier, self.connection_epoch, self.cancellation_token, kind, command, plan)
            self.transactions[identifier] = txn
            self.last_submission_id = identifier
            if kind == 'STOP':
                self.pending_stop_id = identifier
            if kind in ('GOTO', 'HOME'):
                self.active_motion_id = identifier
            self._sequence += 1
            self._requests.put((0 if kind == 'STOP' else 10, self._sequence, identifier))
            return True

    def _publish(self, txn, state, written=0, error=''):
        self._results.put(WriteResult(txn.command_id, txn.connection_epoch, state,
                                     time.monotonic(), written, str(error)))

    def _write_loop(self, epoch, device, requests):
        while True:
            _, _, identifier = requests.get()
            if identifier is None:
                return
            with self._lock:
                txn = self.transactions.get(identifier)
                if (txn is None or txn.state != 'queued' or epoch != self.connection_epoch
                        or txn.cancellation_token != self.cancellation_token):
                    continue
                txn.state, txn.write_started_time = 'writing', time.monotonic()
            written = 0
            try:
                payload = (txn.payload + '\n').encode('ascii')
                written = device.write(payload)
                if written != len(payload):
                    raise OSError('Partial serial write; execution outcome unknown')
                device.flush()
                with self._lock:
                    if (txn.cancellation_token != self.cancellation_token or epoch != self.connection_epoch
                            or txn.state != 'writing'):
                        continue
                    txn.state, txn.written_time = 'written', time.monotonic()
                    self._publish(txn, 'written', written)
                    if txn.early_done_time is not None:
                        txn.state, txn.done_time = 'done', txn.early_done_time
                        if txn.kind == 'HOME':
                            self.resync_required = False
                            self.active_motion_id = None
                        self._publish(txn, 'done', written)
            except Exception as error:
                with self._lock:
                    if txn.cancellation_token == self.cancellation_token and epoch == self.connection_epoch:
                        txn.state = 'unknown' if written else 'failed'
                        self.resync_required, self.active_motion_id = True, None
                        self._publish(txn, txn.state, written or 0, error)

    def note_done(self, kind, connection_epoch=None):
        with self._lock:
            if connection_epoch is not None and connection_epoch != self.connection_epoch:
                return None
            txn = self.transactions.get(self.active_motion_id)
            if (txn is None or txn.kind != kind or txn.cancellation_token != self.cancellation_token
                    or txn.connection_epoch != self.connection_epoch or txn.state not in ('writing', 'written')):
                # A repeat before the next accepted boundary is explicitly rejected.
                self.resync_required = True
                return None
            now = time.monotonic()
            if txn.state == 'writing':
                if txn.early_done_time is not None:
                    self.resync_required = True
                    txn.state='unknown'
                    self.active_motion_id=None
                    self._publish(txn,'unknown',error='duplicate_early_done')
                else:
                    txn.early_done_time = now
                return None
            txn.state, txn.done_time = 'done', now
            if kind == 'HOME':
                self.resync_required, self.active_motion_id = False, None
            return txn

    def deferred_done_pending(self,kind):
        with self._lock:
            txn=self.transactions.get(self.active_motion_id)
            return bool(txn is not None and txn.kind==kind and txn.state=='writing'
                        and txn.early_done_time is not None and txn.connection_epoch==self.connection_epoch)

    def note_stop_ack(self, connection_epoch=None):
        with self._lock:
            txn=self.transactions.get(self.pending_stop_id)
            if (txn is None or txn.kind!='STOP' or txn.state!='written'
                    or txn.connection_epoch!=self.connection_epoch
                    or (connection_epoch is not None and connection_epoch!=self.connection_epoch)):
                return None
            self.pending_stop_id=None
            return txn

    def accept_boundary(self, command_id):
        with self._lock:
            txn = self.transactions.get(command_id)
            if (txn is None or txn.state != 'done' or self.resync_required
                    or txn.cancellation_token != self.cancellation_token
                    or txn.connection_epoch != self.connection_epoch):
                raise ValueError('Boundary does not match a completed current transaction')
            txn.state = 'boundary_accepted'
            if self.active_motion_id == command_id:
                self.active_motion_id = None
            return True

    def timeout(self, command_id, reason='timeout'):
        with self._lock:
            txn = self.transactions.get(command_id)
            if txn is None or txn.state in ('done', 'boundary_accepted', 'failed', 'cancelled', 'unknown'):
                return False
            txn.state = 'unknown' if txn.write_started_time is not None else 'failed'
            self.resync_required, self.active_motion_id = True, None
            self._publish(txn, txn.state, error=reason)
            return True

    def poll_results(self):
        result = []
        while True:
            try:
                row = self._results.get_nowait()
                if row.connection_epoch == self.connection_epoch:
                    result.append(row)
            except queue.Empty:
                return result

    def read(self):
        if not self.connected or self._serial is None:
            return ''
        try:
            n = int(getattr(self._serial, 'in_waiting', 0))
            return self._serial.read(n).decode('utf-8', errors='replace') if n else ''
        except Exception as error:
            self.read_error = str(error)
            if self.active_motion_id is not None:
                self.timeout(self.active_motion_id, 'serial_read_error:' + str(error))
            self.resync_required = True
            return ''
