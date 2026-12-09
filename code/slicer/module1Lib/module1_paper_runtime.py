"""Paper experiment runtime adapters; importing this module never moves hardware.

Qt is imported only while building controls. The transport watchdog runs outside
the GUI frame callback and can enqueue STOP while tracker polling is stalled.
All new evidence is written to a new run directory, never over source records.
"""
import csv
import importlib
import hashlib
import json
import math
from pathlib import Path
import queue
import threading
import time
import uuid
import numpy as np


def _paper_module(name):
    """Support both Slicer's flat helper path and normal package imports."""
    return importlib.import_module('.'+name,__package__) if __package__ else importlib.import_module(name)


class DeadlineWatchdog:
    """One armed run; at most one nonblocking STOP callback per arm.

    A clock and ``check`` are injectable so expiry/freshness tests need no sleep.
    Callbacks run under the lock; cancel/new arm cannot race an old STOP callback.
    """
    def __init__(self, callback, clock=time.monotonic, threaded=True):
        self.callback, self.clock = callback, clock
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._closed = False
        self._armed = None
        self._thread = None
        if threaded:
            self._thread = threading.Thread(target=self._loop, daemon=True,
                                            name='module1-paper-watchdog')
            self._thread.start()

    def arm(self, run_id, deadline, last_frame, dropout_timeout=None, metadata=None):
        values = [deadline, last_frame]
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError('Watchdog requires finite deadline and initial frame time')
        if float(deadline) <= self.clock():
            raise ValueError('Run deadline already elapsed')
        if dropout_timeout is not None and (not math.isfinite(dropout_timeout) or dropout_timeout <= 0):
            raise ValueError('Dropout timeout must be finite and positive')
        with self._lock:
            if self._closed:
                raise RuntimeError('Watchdog is closed')
            self._armed = dict(run_id=str(run_id), deadline=float(deadline),
                               last_frame=float(last_frame), dropout_timeout=dropout_timeout,
                               metadata=dict(metadata or {}))
        self._wake.set()

    def heartbeat(self, received):
        received = float(received)
        if not math.isfinite(received) or received > self.clock()+1e-6:
            return
        with self._lock:
            if self._armed is not None:
                self._armed['last_frame'] = max(received, self._armed['last_frame'])

    def cancel(self, run_id=None):
        with self._lock:
            if self._armed is not None and (run_id is None or str(run_id) == self._armed['run_id']):
                self._armed = None
        self._wake.set()

    def check(self):
        with self._lock:
            item = self._armed
            if item is None:
                return None
            now = self.clock()
            reason = ('wall_timeout' if now >= item['deadline'] else
                      'tracking_lost' if item['dropout_timeout'] is not None
                      and now-item['last_frame'] >= item['dropout_timeout'] else None)
            if reason is None:
                return None
            self._armed = None
            event = dict(item, reason=reason, triggered_monotonic=now)
            self.callback(event)
            return event

    def _loop(self):
        while not self._closed:
            self._wake.wait(.02)
            self._wake.clear()
            if not self._closed:
                self.check()

    def close(self):
        with self._lock:
            self._closed = True
            self._armed = None
        self._wake.set()


class EventPlan:
    """Frozen absolute actuator targets with causal per-event settling durations."""
    FIELDS = ('EventIndex', 'X1', 'Y1', 'X2', 'Y2', 'PlannedSettleMs', 'Factor')

    def __init__(self, rows, step_limit=.5, travel_limit=10.):
        self.rows = []
        previous = np.zeros(4)
        for index, row in enumerate(rows, 1):
            q = np.asarray([row[k] for k in ('X1','Y1','X2','Y2')],float)
            settle = float(row['PlannedSettleMs'])
            if int(row['EventIndex']) != index:
                raise ValueError('EventIndex must be consecutive starting at 1')
            if not np.isfinite(q).all() or not math.isfinite(settle) or not 0 <= settle <= 60000:
                raise ValueError('Invalid event target or settling duration')
            if np.max(np.abs(q)) > travel_limit or np.max(np.abs(q-previous)) > step_limit+1e-8:
                raise ValueError('Event plan exceeds the frozen step/travel limits')
            serialized=np.rint(q*10000.)/10000.
            if np.array_equal(serialized,np.rint(previous*10000.)/10000.):
                raise ValueError('Zero lattice increment is not a completed motion event; put the dwell on the preceding PlannedSettleMs')
            self.rows.append(dict(EventIndex=index, target=q, PlannedSettleMs=settle,
                                  Factor=str(row.get('Factor',''))))
            previous = q
        if not self.rows:
            raise ValueError('Event plan has no commands')
        self.step_limit, self.travel_limit = float(step_limit),float(travel_limit)

    @classmethod
    def load(cls, path, **kwargs):
        source = Path(path).resolve()
        with source.open(encoding='utf-8-sig',newline='') as stream:
            result = cls(list(csv.DictReader(stream)), **kwargs)
        result.source_path = str(source)
        result.source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        return result


def calibration_partition(points, heldout_indices=(0,5), expected_count=9):
    """Preserve prescribed pose identity; a skipped pose never renumbers a split."""
    if len(points) != expected_count or not all(p.get('valid',False) for p in points):
        raise ValueError('All %d prescribed calibration poses must be valid; repeat failed acquisition'%expected_count)
    heldout = set(map(int,heldout_indices))
    if not heldout or min(heldout)<0 or max(heldout)>=expected_count or expected_count-len(heldout)<5:
        raise ValueError('Invalid predetermined calibration holdout')
    return ([p for i,p in enumerate(points) if i not in heldout],
            [p for i,p in enumerate(points) if i in heldout],heldout)


def validate_event_exposure_evidence(rows, source_path):
    """Recompute strict exposure timing from retained clock evidence, not flags."""
    ClockMapping=_paper_module('module1_metrology').ClockMapping
    cache = {}
    for row in rows:
        valid = int(row.get('MeasurementValid',0)) == 1
        required = int(row.get('ExposureTimeRequired',0) or 0) == 1
        claimed = int(row.get('ClockSyncValid',0) or 0) == 1
        if not valid or not (required or claimed):
            continue
        if not claimed:
            raise ValueError('Valid boundary requires independently supported exposure timing')
        evidence_path = str(row.get('ClockEvidencePath','')).strip()
        digest = str(row.get('ClockEvidenceSHA256','')).strip()
        if not evidence_path or not digest or not row.get('ClockFrameEvidenceJSON'):
            raise ValueError('Exposure validity flag lacks retained clock/frame evidence')
        path = (Path(source_path).resolve().parent/evidence_path).resolve()
        if str(path) not in cache:
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError('Exposure clock source digest differs')
            cache[str(path)] = (ClockMapping.from_document(str(path)),digest)
        mapping,stored = cache[str(path)]
        if digest != stored or row.get('ClockMappingDigest') != mapping.mapping_digest:
            raise ValueError('Clock identity changed within exposure evidence')
        frames = json.loads(row['ClockFrameEvidenceJSON'])
        expected = int(row.get('NdiAverageFrameCount',1) or 1)
        if not isinstance(frames,list) or len(frames)!=expected or not frames:
            raise ValueError('Exposure evidence does not cover every averaged raw frame')
        lower,upper,mid=[],[],[]
        minimum = float(row.get('SettleEndMonoTime','nan'))
        now = float(row['BoundaryRecordMonoTime'])
        for frame in frames:
            actual = mapping.map_exposure(device_time=frame.get('device_time'),
                receive_time=frame.get('receive_time'),now=now)
            if not actual['valid'] or (np.isfinite(minimum) and actual['lower_host_s']<minimum):
                raise ValueError('Raw exposure interval is not wholly after the completion/settling boundary')
            lower.append(actual['lower_host_s']);upper.append(actual['upper_host_s']);mid.append(actual['capture_host_s'])
        stated = np.asarray([row.get('NdiCaptureLowerMonoTime'),row.get('NdiCaptureUpperMonoTime'),row.get('NdiCaptureHostMonoTime')],float)
        recomputed = [min(lower),max(upper),float(np.mean(mid))]
        if not np.isfinite(stated).all() or not np.allclose(stated,recomputed,rtol=0,atol=1e-7):
            raise ValueError('Recorded exposure interval differs from independent clock replay')
    for path,(_mapping,digest) in cache.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise ValueError('Clock evidence changed during event replay')


class PaperRuntimeMixin:
    def _setup_paper_runtime_tools(self):
        import qt
        self._paper_clock_mapping = None
        self._paper_clock_fields = self._paper_invalid_clock('not_configured')
        self._paper_watchdog_events = queue.Queue()
        self._paper_watchdog = DeadlineWatchdog(self._paper_enqueue_stop)
        self._paper_event_plan = None
        self._paper_event_plan_armed = False
        self._paper_open_loop_continuing = False
        self._paper_open_loop_remaining = False
        self._paper_runtime_timer = qt.QTimer()
        self._paper_runtime_timer.setInterval(25)
        self._paper_runtime_timer.timeout.connect(self._paper_runtime_tick)
        self._paper_runtime_timer.start()
        group = qt.QGroupBox('小论文 E1–E6：数据、同步与复现实验')
        layout = qt.QVBoxLayout(group)
        self.paperRuntimeStatusLabel = qt.QLabel('尚未加载独立曝光同步证据；不会自动连接设备。')
        self.paperRuntimeStatusLabel.setWordWrap(True)
        layout.addWidget(self.paperRuntimeStatusLabel)
        self.paperRequireExposureCheck = qt.QCheckBox('采集与控制要求独立曝光区间；未启用时明确记录主机关联')
        self.paperRequireExposureCheck.setChecked(bool(getattr(self,'paper_require_exposure_sync',False)))
        self.paperRequireExposureCheck.connect('toggled(bool)',self._paper_exposure_gate_changed)
        layout.addWidget(self.paperRequireExposureCheck)
        for title, callback in (
            ('导出 E1–E6 输入模板（新目录）', self.onExportPaperTemplatesButton),
            ('从独立同步 CSV 与配置生成时钟映射', self.onBuildPaperClockMappingButton),
            ('加载独立曝光时钟 / 延迟测量映射', self.onLoadPaperClockMappingButton),
            ('导入 E6 停留 / 换向指令序列', self.onLoadPaperEventPlanButton),
            ('执行已导入 E6 序列', self.onStartPaperEventPlanButton),
            ('导出固定 TEST 的表面入点雅可比（E2 主指标）', self.onExportPaperEntryGeometryButton),
            ('离线论文实验套件 E3 / E5', self.onRunPaperSuiteButton),
            ('续算未完成的 E3 套件（保留已完成项）', self.onResumePaperSuiteButton),
            ('查看当前 E3 进度', self.onShowPaperSuiteProgressButton),
            ('独立计量及会话级分析 E1 / E2 / E4', self.onAnalyzePaperMetrologyButton),
            ('E6：独立故障与机械停机分析', self.onAnalyzePaperFaultStopButton),
        ):
            button = qt.QPushButton(title)
            button.connect('clicked(bool)',callback)
            layout.addWidget(button)
        self.layout.addWidget(group)
        self.paperRuntimeGroup = group

    def _paper_exposure_gate_changed(self, checked):
        if self._experiment_is_busy() or getattr(self,'_study_protocol',None) is not None:
            self.paperRequireExposureCheck.blockSignals(True)
            self.paperRequireExposureCheck.setChecked(bool(self.paper_require_exposure_sync))
            self.paperRequireExposureCheck.blockSignals(False)
            return
        self.paper_require_exposure_sync = bool(checked)

    @staticmethod
    def _paper_invalid_clock(reason):
        return dict(capture_host_s=None, lower_host_s=None, upper_host_s=None,
                    valid=False, reason=str(reason), mapping_digest='', clock_mode='unmapped')

    def _paper_clock_update(self, device_time, receive_time):
        mapping = getattr(self,'_paper_clock_mapping',None)
        if mapping is None:
            self._paper_clock_fields = self._paper_invalid_clock('not_configured')
        else:
            try:
                self._paper_clock_fields = mapping.map_exposure(
                    device_time=device_time,receive_time=receive_time,now=time.monotonic())
            except (ValueError,TypeError,KeyError) as error:
                self._paper_clock_fields = self._paper_invalid_clock(str(error))
        self._paper_clock_fields.update(device_time=float(device_time),receive_time=float(receive_time))
        watchdog = getattr(self,'_paper_watchdog',None)
        if watchdog is not None:
            watchdog.heartbeat(receive_time)

    def _paper_capture_is_eligible(self, minimum=None):
        # Ordinary legacy acquisition remains explicitly host-associated. Formal
        # exposure validation is opt-in through a frozen study protocol.
        protocol = getattr(self,'_study_protocol',None)
        require = bool(getattr(self,'paper_require_exposure_sync',False))
        if protocol is not None:
            raw = getattr(protocol,'data',{})
            if isinstance(raw,dict):
                require = bool(raw.get('require_exposure_sync',require))
        if not require:
            return True
        item = getattr(self,'_paper_clock_fields',{})
        lower = item.get('lower_host_s')
        return bool(item.get('valid') and lower is not None and
                    (minimum is None or lower >= float(minimum)))

    def _paper_boundary_clock_fields(self, average_info=None):
        item = getattr(self,'_paper_clock_fields',{})
        if average_info and 'capture_interval' in average_info:
            item = average_info['capture_interval']
        valid = bool(item.get('valid'))
        frames = (average_info or {}).get('capture_frame_evidence') or [getattr(self,'_paper_clock_fields',{})]
        return dict(NdiCaptureHostMonoTime=item.get('capture_host_s') if valid else np.nan,
                    NdiCaptureLowerMonoTime=item.get('lower_host_s') if valid else np.nan,
                    NdiCaptureUpperMonoTime=item.get('upper_host_s') if valid else np.nan,
                    ClockSyncValid=int(valid), ClockMappingDigest=item.get('mapping_digest',''),
                    ClockMappingMode=item.get('clock_mode','unmapped'),
                    ClockEvidencePath=getattr(self,'_paper_clock_mapping_path',''),
                    ClockEvidenceSHA256=getattr(self,'_paper_clock_mapping_source_sha256',''),
                    ClockFrameEvidenceJSON=json.dumps(frames,allow_nan=False) if valid else '',
                    ExposureTimeRequired=int(bool(getattr(self,'paper_require_exposure_sync',False))),
                    PaperEventFactor=getattr(self,'_paper_event_factor',''),
                    PaperEventPlanSHA256=getattr(getattr(self,'_paper_event_plan',None),'source_sha256',''))

    def _paper_enqueue_stop(self, event):
        # This method runs in the watchdog worker. SerialTransport.send is locked
        # and queued; no Qt, rendering or filesystem operation occurs here.
        controller = getattr(self,'serial_controller',None)
        event = dict(event)
        meta = event.get('metadata',{})
        armed_epoch = meta.get('connection_epoch')
        try:
            event['stop_enqueued'] = bool(controller is not None and controller.connected
                and id(controller) == meta.get('controller_identity')
                and controller.connection_epoch == armed_epoch and controller.send('STOP'))
        except Exception as error:
            event['stop_enqueued'] = False
            event['transport_error'] = str(error)
        self._paper_watchdog_events.put(event)

    def _paper_arm_watchdog(self):
        watchdog = getattr(self,'_paper_watchdog',None)
        context = getattr(self,'_audit_run_context',None) or {}
        if watchdog is None or not context.get('run_id'):
            return
        # Acquisition has its own command/time budgets; retain those instead of
        # treating a long acquisition session as one short static alignment.
        kind = getattr(self,'_audit_attempt_kind','')
        if kind not in ('feedback','sweep') and not (kind == 'motion' and getattr(self,'_study_protocol',None) is not None):
            return
        now = time.monotonic()
        dropout = float(getattr(self,'paper_dropout_stop_s',.5))
        duration = float(getattr(self,'control_max_duration_s',300.))
        if kind=='feedback' and getattr(self,'head_follow_active',False):
            duration=float(self._head_follow_config['duration_s'])+1.
        if kind == 'sweep':
            ordinary_legacy = (
                getattr(self, 'gpr_acquisition_strategy', '') == 'legacy'
                and getattr(self, 'p1_sampler', None) is None
                and not getattr(self, '_paper_event_plan_armed', False))
            if ordinary_legacy:
                # This path uses a frozen command table and a HOME-backed
                # ledger, not optical feedback. Missing labels are audited as
                # invalid; only the bounded wall/transport deadlines stop it.
                dropout = None
                count = max(1, int(getattr(self, 'gpr_sweep_event_count', 1)))
                frame_wait = max(
                    float(getattr(self, 'gpr_boundary_measurement_timeout_ms', 1000.)),
                    float(getattr(self, 'gpr_sweep_stale_frame_patience_ms', 5000.))) / 1000.
                average_wait = max(.1, float(getattr(
                    self, 'gpr_boundary_average_timeout_ms', 2000.)) / 1000.)
                per_command = (
                    float(getattr(self, 'gpr_command_timeout_s', 30.))
                    + float(getattr(self, 'gpr_sweep_settle_ms', 1000.)) / 1000.
                    + frame_wait + average_wait + 2.)
                duration = 30. + frame_wait + count * per_command
            elif getattr(self,'_paper_event_plan_armed',False):
                p2_move_duration=_paper_module('module1_learning').p2_move_duration
                plan=self._paper_event_plan;previous=np.zeros(4);duration=30.
                for row in plan.rows:
                    duration += 2*(p2_move_duration(row['target']-previous,
                        float(self.gpr_speed_setting),float(self.gpr_acceleration_setting))+
                        row['PlannedSettleMs']/1000.+.32)
                    previous=row['target']
            else:
                duration=float(getattr(self,'p1_time_budget_s',600.))+float(getattr(self,'gpr_command_timeout_s',30.))+30.
        watchdog.arm(context['run_id'],now+duration,
                     float(getattr(self,'latest_ndi_receive_monotonic',now)),dropout,
                     metadata=dict(connection_epoch=getattr(self.serial_controller,'connection_epoch',None),
                                   controller_identity=id(self.serial_controller),
                                   acquisition_continuation_policy=(
                                       'fixed_legacy_collect_then_filter_v1'
                                       if kind == 'sweep' and dropout is None
                                       else 'tracking_required')))

    def _paper_cancel_watchdog(self, run_id=None):
        watchdog = getattr(self,'_paper_watchdog',None)
        if watchdog is not None:
            watchdog.cancel(run_id)
        self._paper_open_loop_remaining = False

    def _paper_runtime_tick(self):
        while True:
            try:
                event = self._paper_watchdog_events.get_nowait()
            except queue.Empty:
                break
            context = getattr(self,'_audit_run_context',None) or {}
            journal=getattr(self,'attempt_journal',None)
            if journal is not None:
                # The queued STOP may invalidate the serial transaction before
                # this Qt tick. Keep its original run and trigger time even if
                # another callback has already finalized that run.
                journal.append('StopRequested',event['run_id'],
                    RequestMonoTime=event['triggered_monotonic'],Queued=event.get('stop_enqueued',False),
                    PhysicalStopConfirmed=None,Origin='independent_paper_watchdog')
            if context.get('run_id') != event['run_id']:
                if journal is not None:journal.append('PaperWatchdog',event['run_id'],Watchdog=event,Reason=event['reason'])
                continue
            if getattr(self,'_attempt_ended_run_id',None) == event['run_id']:
                self._audit_event('PaperWatchdog',Watchdog=event,Reason=event['reason'])
                continue
            self._paper_abort_run(event['reason'],event,send_stop=False)

    def _paper_abort_run(self, reason, event=None, send_stop=True):
        self.control_failure_status = 'timeout' if reason == 'wall_timeout' else 'tracking_lost'
        self.control_failure_reason = str(reason)
        controller = getattr(self,'serial_controller',None)
        if send_stop and controller is not None and controller.connected:
            controller.send('STOP')
        self._paper_cancel_watchdog()
        self._audit_start_action = None
        self._audit_event('PaperWatchdog',Watchdog=dict(event or {}),Reason=reason)
        if getattr(self,'sweep_active',False):
            # Retain a terminal request even when STOP prevents its DONE; its
            # cost remains visible and it never becomes a training window.
            rows=getattr(self,'sweep_boundary_audit_rows',[])
            boundary=int(getattr(self,'sweep_boundary_counter',0))
            if boundary>0 and (not rows or int(rows[-1].get('BoundaryIndex',-1))<boundary):
                self.record_gpr_data_point(sample_index=boundary,
                    command_send_time=self.sweep_command_send_time,
                    command_send_monotonic=self.sweep_command_send_monotonic,
                    command_done_time=self.sweep_command_done_time,
                    command_done_monotonic=self.sweep_command_done_monotonic,
                    settle_end_monotonic=self.sweep_settle_end_monotonic,
                    frame_id_at_done=self.sweep_frame_id_at_done,measurement_valid=False,
                    invalid_reason='watchdog_'+reason)
            self._record_gpr_session_manifest('aborted','watchdog_'+reason)
            self.sweep_active=False;self.sweep_waiting_for_done=False
        self._end_control_attempt(self.control_failure_status,reason)
        self.pending_final_result = None
        self.control_active = False
        self.control_waiting_for_done = False
        self.waiting_for_open_loop_done = False
        self._open_loop_final_pending = False
        self.is_motor_moving = False
        self.pending_command_state = None
        self._settling_transaction = None
        self.run_lifecycle.invalidate()
        for name in ('control_timer','goto_debounce_timer'):
            timer = getattr(self,name,None)
            if timer is not None:
                timer.stop()
        ledger = getattr(self,'command_ledger',None)
        if ledger is not None:
            ledger.invalidate()
        self._reset_physical_memory('paper_'+reason)
        self._set_run_phase('RESYNC_REQUIRED',reason)
        self._set_experiment_status('试次已记为失败并请求停止：'+str(reason)+'；需核验并重新 HOME。')
        self._update_experiment_button_text()

    def _paper_check_static_deadline(self):
        self._paper_runtime_tick()
        if not getattr(self,'control_active',False):
            return False
        if getattr(self,'head_follow_active',False):
            return True
        start = float(getattr(self,'control_start_monotonic',np.nan))
        if np.isfinite(start) and time.monotonic()-start >= float(self.control_max_duration_s):
            self._paper_abort_run('wall_timeout')
            return False
        return True

    def _paper_shutdown(self):
        timer = getattr(self,'_paper_runtime_timer',None)
        if timer is not None:
            timer.stop()
        watchdog = getattr(self,'_paper_watchdog',None)
        if watchdog is not None:
            watchdog.close()

    def onLoadPaperClockMappingButton(self):
        import qt,slicer
        ClockMapping=_paper_module('module1_metrology').ClockMapping
        if not self._guard_runtime_mutation('加载时钟映射'):
            return
        path = qt.QFileDialog.getOpenFileName(None,'选择含原始独立同步证据的 JSON',self.experiment_data_dir,'JSON (*.json)')
        if not path:
            return
        try:
            mapping = ClockMapping.from_document(str(path))
            self._paper_clock_mapping = mapping
            self._paper_clock_mapping_path = str(path)
            self._paper_clock_mapping_source_sha256 = hashlib.sha256(Path(str(path)).read_bytes()).hexdigest()
            self._paper_clock_update(float(getattr(self,'latest_ndi_timestamp',np.nan)),
                                     float(getattr(self,'latest_ndi_receive_monotonic',np.nan)))
            self.paperRuntimeStatusLabel.text = '同步证据已载入；每帧继续检查有效时间域与曝光区间。'
        except Exception as error:
            slicer.util.errorDisplay(str(error))

    def onBuildPaperClockMappingButton(self):
        import qt,slicer
        metrology=_paper_module('module1_metrology')
        build_clock_mapping_from_csv,atomic_new=metrology.build_clock_mapping_from_csv,metrology.atomic_new
        if not self._guard_runtime_mutation('生成独立时钟映射'):
            return
        source=qt.QFileDialog.getOpenFileName(None,'选择真实曝光配对或独立延迟测量 CSV',self.experiment_data_dir,'CSV (*.csv)')
        if not source:
            return
        config=qt.QFileDialog.getOpenFileName(None,'选择时钟单位、观测来源及不确定度配置 JSON',self.experiment_data_dir,'JSON (*.json)')
        if not config:
            return
        try:
            document=build_clock_mapping_from_csv(str(source),str(config))
            directory=self._paper_new_output('clock')
            path=directory/'clock_mapping.json'
            atomic_new(path,document)
            atomic_new(directory/'sources.json',dict(
                measurement_path=str(source),measurement_sha256=hashlib.sha256(Path(str(source)).read_bytes()).hexdigest(),
                config_path=str(config),config_sha256=hashlib.sha256(Path(str(config)).read_bytes()).hexdigest()))
            self._analysis_status('真实同步证据已拟合并保存；接着按加载映射按钮选择：'+str(path))
        except Exception as error:
            slicer.util.errorDisplay(str(error))

    def onLoadPaperEventPlanButton(self):
        import qt,slicer
        if not self._guard_runtime_mutation('导入 E6 序列'):
            return
        path = qt.QFileDialog.getOpenFileName(None,'选择 E6 绝对四轴目标和停稳时长',self.experiment_data_dir,'CSV (*.csv)')
        if not path:
            return
        try:
            self._paper_event_plan = EventPlan.load(str(path),step_limit=float(self.gpr_sweep_increment_limit_mm),
                                                   travel_limit=float(self.gpr_sweep_position_limit_mm))
            self.paperRuntimeStatusLabel.text = 'E6 已导入 %d 条指令，尚未运动。'%len(self._paper_event_plan.rows)
        except Exception as error:
            slicer.util.errorDisplay(str(error))

    def onStartPaperEventPlanButton(self):
        import slicer
        if not self._guard_runtime_mutation('执行 E6 序列'):
            return
        plan = getattr(self,'_paper_event_plan',None)
        if plan is None:
            slicer.util.errorDisplay('先导入 E6 序列')
            return
        if hashlib.sha256(Path(plan.source_path).read_bytes()).hexdigest() != plan.source_sha256:
            slicer.util.errorDisplay('序列源文件已改变，请重新导入')
            return
        self._paper_event_plan_armed = True
        self._paper_event_plan_cursor = 0
        self._paper_event_plan_previous_settle = self.gpr_sweep_settle_ms
        try:
            self.start_multisine_sweep()
        finally:
            if not getattr(self,'sweep_active',False):
                self._paper_finish_event_plan()

    def _paper_dispatch_event_plan(self):
        if not getattr(self,'_paper_event_plan_armed',False):
            return False
        plan = self._paper_event_plan
        index = self._paper_event_plan_cursor
        if index >= len(plan.rows):
            self._complete_gpr_sweep()
            return True
        row = plan.rows[index]
        current = np.asarray(self.current_axis_state,float)
        if np.max(np.abs(row['target']-current)) > plan.step_limit+1e-8:
            self._record_gpr_session_manifest('aborted','event_plan_command_state_discontinuity')
            self.sweep_active = False
            self._paper_event_plan_armed = False
            return True
        self.gpr_sweep_settle_ms = int(row['PlannedSettleMs'])
        self._paper_event_factor = row['Factor']
        self._paper_event_plan_cursor += 1
        self.sweep_trajectory_cursor = self._paper_event_plan_cursor
        self._send_gpr_sweep_command(row['target'],event_role='sweep',count_sweep_event=True,
                                     step_cap_mm=plan.step_limit)
        return True

    def _paper_prepare_event_plan(self, seed=None):
        plan=self._paper_event_plan
        self._paper_previous_sweep_design=dict(
            gpr_sweep_phase_candidate_count=self.gpr_sweep_phase_candidate_count,
            gpr_sweep_phase_generator=self.gpr_sweep_phase_generator)
        self.gpr_sweep_phase_generator='paper_event_plan_v1'
        self.gpr_sweep_phase_candidate_count=0
        self.gpr_sweep_selected_candidate=0
        self.gpr_sweep_seed=int(seed or 0)
        self.gpr_sweep_axis_rate_hz=np.zeros(4)
        self.gpr_sweep_carrier_phase=np.zeros(4)
        self.gpr_sweep_modulation_phase=np.zeros(4)
        self.gpr_sweep_command_table=np.asarray([row['target'] for row in plan.rows])
        self.gpr_sweep_coverage_commands=len(plan.rows)
        _score,metrics=self._score_gpr_sweep_design(np.zeros(4),np.zeros(4),len(plan.rows),self.gpr_sweep_command_table)
        mapping={'coverage_cells':'cells','coverage_total_cells':'cells_total',
            'coverage_fraction':'coverage_fraction','max_abs_correlation':'max_abs_axis_correlation',
            'combination_cells':'combination_cells','combination_total':'combination_total',
            'quadrant_cells':'quadrant_cells','quadrant_total':'quadrant_total',
            'command_cells':'command_cells','command_total':'command_total','command_bands':'command_bands',
            'step_max_mm':'step_max_mm','step_mean_mm':'step_mean_mm','reversal_counts':'reversal_counts'}
        for attr,key in mapping.items():
            setattr(self,'gpr_sweep_'+attr,metrics[key])

    def _paper_finish_event_plan(self):
        if not getattr(self,'_paper_event_plan_armed',False):
            return
        self._paper_event_plan_armed = False
        self.gpr_sweep_settle_ms = getattr(self,'_paper_event_plan_previous_settle',self.gpr_sweep_settle_ms)
        self._paper_event_factor = ''
        for key,value in getattr(self,'_paper_previous_sweep_design',{}).items():
            setattr(self,key,value)

    def _paper_write_event_design(self):
        if not getattr(self,'_paper_event_plan_armed',False):
            return False
        atomic_json=_paper_module('module1_experiments').atomic_json
        plan=self._paper_event_plan
        targets=np.asarray([row['target'] for row in plan.rows])
        atomic_json(self.gpr_sweep_design_file,dict(schema_version=1,
            generator='paper_event_plan_v1',source_path=plan.source_path,source_sha256=plan.source_sha256,
            planned_commands=len(plan.rows),step_limit_mm=plan.step_limit,travel_limit_mm=plan.travel_limit,
            targets_mm=targets.tolist(),planned_settle_ms=[r['PlannedSettleMs'] for r in plan.rows],
            factors=[r['Factor'] for r in plan.rows],coverage='evaluate actual recorded boundaries; no multisine search was executed',
            independent_exposure_required=bool(self.paper_require_exposure_sync)))
        return True

    def _paper_clip_open_loop_event(self, target, command_state):
        if getattr(self,'_study_protocol',None) is None:
            return np.asarray(target,float)
        target,current = np.asarray(target,float),np.asarray(command_state,float)
        travel = float(self.control_travel_limit_mm)
        if np.max(np.abs(target)) > travel:
            raise ValueError('Open-loop target exceeds frozen study travel limit')
        delta = target-current
        length = np.max(np.abs(delta))
        self._paper_open_loop_remaining = bool(length > float(self.control_max_step)+1e-8)
        if self._paper_open_loop_remaining:
            delta *= float(self.control_max_step)/length
        return current+delta

    def _paper_continue_open_loop_after_boundary(self):
        if not getattr(self,'_paper_open_loop_remaining',False) or getattr(self,'_study_protocol',None) is None:
            return False
        import qt
        context = getattr(self,'_audit_run_context',None) or {}
        run_id,token = context.get('run_id'),self.run_lifecycle.token
        use_gpr = bool(getattr(self,'pending_open_loop_uses_gpr',False))
        # Caller clears its pending flags before invoking this hook; obtain the
        # method from the frozen attempt as well, for the non-GP method.
        use_gpr = str(getattr(self,'control_mode','')).endswith('_gpr') or use_gpr
        def advance():
            active = getattr(self,'_audit_run_context',None) or {}
            if (active.get('run_id') != run_id or self.run_lifecycle.token != token
                    or getattr(self,'_attempt_ended_run_id',None) == run_id):
                return
            self._paper_open_loop_continuing = True
            try:
                self._dispatch_open_loop_target(use_gpr_compensation=use_gpr)
            finally:
                self._paper_open_loop_continuing = False
        qt.QTimer.singleShot(0,advance)
        return True

    def _paper_finish_no_motion_target(self):
        """A zero lattice increment is still a formal attempted target."""
        import qt
        release_sources=_paper_module('module1_study').release_sources
        context=getattr(self,'_audit_run_context',None) or {}
        active=bool(context.get('run_id') and getattr(self,'_attempt_ended_run_id',None)!=context['run_id'])
        def begin_sampling():
            self._paper_open_loop_remaining=False
            self._open_loop_final_pending=True
            self._set_run_phase('FINAL_SAMPLING')
            token=self.run_lifecycle.token
            qt.QTimer.singleShot(0,lambda:self._finish_open_loop_accuracy(token))
            return True
        if active:
            begin_sampling()
            return
        self._ensure_attempt_journal()
        self.run_lifecycle.invalidate()
        context=dict(self._experiment_context())
        context.update(FormalTargetAttempt=True,AttemptPurpose='target_execution')
        context['run_id']=context['experiment_session']+'_zero_motion_'+uuid.uuid4().hex
        self._audit_run_context=context
        self._attempt_ended_run_id=None
        self._audit_attempt_kind='motion'
        self._run_data_valid=True
        self._control_summary_written=False
        self.control_start_time=time.time()
        self._audit_start_action=begin_sampling
        self._set_run_phase('PREPARING')
        self._paper_arm_watchdog()
        self._audit_start_event_id=self._audit_event('attempt_start',Context=context,
            AttemptKind='motion',Group=self.control_mode,NoMotion=True,
            Target={k:np.asarray(v).tolist() for k,v in self.target_pose_world.items()},
            SourceFiles=release_sources(self.module_dir))
        if self._audit_start_event_id is None:
            self._paper_abort_run('zero_motion_audit_failed')

    def _paper_new_output(self, label, create=True):
        directory = Path(self.experiment_data_dir)/('paper_'+label+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
        if create:
            directory.mkdir(parents=True,exist_ok=False)
        return directory

    def onExportPaperEntryGeometryButton(self):
        import qt,slicer
        experiments=_paper_module('module1_paper_experiments')
        read_manifest,build_dataset=experiments.read_manifest,experiments.build_dataset
        atomic_new=_paper_module('module1_metrology').atomic_new
        from vtk.util.numpy_support import vtk_to_numpy
        if not self._guard_runtime_mutation('导出固定 TEST 表面入点几何'):
            return
        path=qt.QFileDialog.getOpenFileName(None,'选择含固定 TEST 会话的清单；当前标定与头模须对应这些会话',self.experiment_data_dir,'CSV (*.csv)')
        if not path:
            return
        try:
            entries=read_manifest(str(path));test=build_dataset(entries,'TEST')
            if not test['samples'] or not self.is_calibrated or not self.base_to_tip_is_calibrated:
                raise ValueError('需要有效 TEST 样本、工具标定与当前摆位配准')
            current=self._gpr_calibration_signature()
            if any(meta['calibration_version']!=current for meta in test['metadata']):
                raise ValueError('当前几何标定与 TEST 采集摆位不同；请恢复该摆位及标定后导出')
            head=slicer.mrmlScene.GetFirstNodeByName('Head')
            if head is None or head.GetPolyData() is None:
                raise ValueError('需要实际 Head 表面模型')
            poly=head.GetPolyData();geometry_hash=hashlib.sha256()
            for array in (poly.GetPoints().GetData(),poly.GetPolys().GetData()):
                geometry_hash.update(np.ascontiguousarray(vtk_to_numpy(array)).tobytes())
            records=[]
            for sample in test['samples']:
                q=np.asarray(sample['features'][:4],float)+np.asarray(sample['du_k'],float)
                jacobian=self.compute_surface_task_jacobian(q)
                if jacobian is None or not np.isfinite(jacobian).all():
                    raise ValueError('固定 TEST 某事件不能计算表面交点；不会只保留可计算子集')
                records.append(dict(session_id=sample['session_id'],sample_k=int(sample['sample_k']),
                                    nominal_axes_mm=q.tolist(),J_entry=np.asarray(jacobian[:3]).tolist()))
            output=self._paper_new_output('entry_geometry')/'surface_entry_geometry.json'
            atomic_new(output,dict(schema_version=1,quantity='surface_entry_jacobian_mm_per_mm',
                linearization='nominal_next_axes',coordinate='RAS',calibration_version=current,
                head_surface_sha256=geometry_hash.hexdigest(),finite_difference_mm=float(self.surface_fd_delta),
                world_to_base=self.vtk_to_numpy(self.world_to_base_matrix).tolist(),
                tool_transform=self.vtk_to_numpy(self.base_to_tip_calibration).tolist(),
                test_sources=[e for e in entries if e['role']=='TEST'],records=records))
            self._analysis_status('固定 TEST 表面入点雅可比已导出：'+str(output))
        except Exception as error:
            slicer.util.errorDisplay(str(error))

    def onRunPaperSuiteButton(self):
        import qt,slicer
        experiments=_paper_module('module1_paper_experiments')
        run_paper_suite,run_acquisition_comparison=experiments.run_paper_suite,experiments.run_acquisition_comparison
        if not self._guard_runtime_mutation('离线论文实验'):
            return
        manifest = qt.QFileDialog.getOpenFileName(None,'选择 REF/FIT/SEL/CAL/TEST 清单',self.experiment_data_dir,'CSV (*.csv)')
        if not manifest:
            return
        kind = qt.QInputDialog.getItem(None,'实验套件','选择实验',['E3/E5 残差与跨会话','E2 等时间前缀重训'],0,False)
        if isinstance(kind,tuple):
            kind = kind[0] if kind[1] else ''
        if not kind:
            return
        profile = qt.QInputDialog.getItem(None,'计算预算','paper：论文预算；fast：先检验流程', ['paper','fast'],0,False)
        if isinstance(profile,tuple):
            profile = profile[0] if profile[1] else ''
        if not profile:
            return
        if str(kind).startswith('E2'):
            budgets = qt.QInputDialog.getText(None,'E2 墙钟预算','以空格分隔秒数，例如 300 600 1200')
            if isinstance(budgets,tuple):
                budgets = budgets[0] if budgets[1] else ''
            if not budgets:
                return
            try:
                values = tuple(float(v) for v in str(budgets).split())
                if not values or any(not math.isfinite(v) or v<=0 for v in values):
                    raise ValueError('预算必须为有限正秒数')
            except ValueError as error:
                slicer.util.errorDisplay(str(error)); return
            opts = dict(maxfun=2,downstream_max_samples=20,bootstrap_replicates=100) if str(profile)=='fast' else {}
            selected=qt.QFileDialog.getOpenFileNames(None,'选择固定 TEST 的 surface_entry_geometry.json；fast 可取消',self.experiment_data_dir,'JSON (*.json)')
            geometry=self._normalize_qfiledialog_paths(selected)
            if not geometry and str(profile)=='paper':
                slicer.util.errorDisplay('正式 E2 需要先导出固定 TEST 的表面入点雅可比。');return
            work = lambda:run_acquisition_comparison(str(manifest),self.experiment_data_dir,
                wall_budgets=values,profile=str(profile),entry_geometry_paths=geometry,**opts)
        else:
            opts = dict(budgets=(20,),maxfun=2,seeds=(0,),bootstrap_replicates=100,include_ablations=False) if str(profile)=='fast' else {}
            work = lambda:run_paper_suite(str(manifest),self.experiment_data_dir,profile=str(profile),**opts)
        self._start_analysis_job('论文离线套件',work,
            lambda result:self._analysis_status('离线实验已写入新目录：'+str(result['run_directory'])))

    def onResumePaperSuiteButton(self):
        """Resume verified completed jobs into a new run; never rewrite old results."""
        import qt,slicer
        if not self._guard_runtime_mutation('续算未完成的 E3 套件'):
            return
        manifest=qt.QFileDialog.getOpenFileName(None,'选择原 E3 使用的 FIT / CAL / TEST 清单 CSV',
            self.experiment_data_dir,'CSV (*.csv)')
        if not manifest:
            return
        previous=qt.QFileDialog.getOpenFileName(None,'选择原 E3 输出目录中的 report.json',
            self.experiment_data_dir,'JSON (*.json)')
        if not previous:
            return
        try:
            with Path(str(previous)).open(encoding='utf-8-sig') as stream:
                report=json.load(stream)
            experiments=_paper_module('module1_paper_experiments')
            # Resolve the original frozen configuration in the numerical module,
            # including its explicitly supported legacy-report defaults.
            options=experiments.paper_suite_resume_options(report)
        except Exception as error:
            slicer.util.errorDisplay(str(error))
            return
        self._start_analysis_job('续算 E3 套件',
            lambda:experiments.run_paper_suite(str(manifest),self.experiment_data_dir,
                resume_from=str(previous),**options),
            lambda result:self._analysis_status(self._paper_suite_progress_text(result)))

    @staticmethod
    def _paper_suite_progress_text(report):
        """Compact read-only display; safe to call only on the GUI thread."""
        completed=len(report.get('results',[]))
        total=report.get('total_jobs')
        current=report.get('current_job')
        current=current.get('name') if isinstance(current,dict) else current
        parts=['E3 状态：'+str(report.get('status','未知')),
               '已完成 '+str(completed)+('/'+str(total) if total is not None else '')+' 项']
        phases=dict(replaying='回放数据',validating_resume='校验续算证据',fitting='训练',
                    comparisons='统计比较',complete='完成',failed='失败')
        phase=report.get('phase')
        if phase:
            parts.append('阶段：'+phases.get(phase,str(phase)))
        if current:
            parts.append('当前：'+str(current))
        resume=report.get('resume_source',{})
        if isinstance(resume,dict) and resume:
            parts.append('复用 '+str(len(resume.get('reused_jobs',[])))+' 项')
        if isinstance(total,int):
            parts.append('待算 '+str(max(0,total-completed-len(report.get('unavailable',[]))))+' 项')
        parts.append('目录：'+str(report.get('run_directory','')))
        return '；'.join(parts)

    def onShowPaperSuiteProgressButton(self):
        """Read the newest atomically written E3 report, even while fitting."""
        import slicer
        try:
            candidates=list(Path(self.experiment_data_dir).glob('paper_suite_*/report.json'))
            if not candidates:
                self._analysis_status('尚未找到 E3 套件报告；请先启动离线套件。')
                return
            newest=max(candidates,key=lambda path:path.stat().st_mtime_ns)
            with newest.open(encoding='utf-8-sig') as stream:
                report=json.load(stream)
            self._analysis_status(self._paper_suite_progress_text(report))
        except Exception as error:
            slicer.util.errorDisplay('读取 E3 进度失败：'+str(error))

    def onAnalyzePaperMetrologyButton(self):
        import qt,slicer
        metrology=_paper_module('module1_metrology')
        calibration_acceptance_report=metrology.calibration_acceptance_report
        endpoint_study_report=metrology.endpoint_study_report
        acquisition_session_report=metrology.acquisition_session_report
        if not self._guard_runtime_mutation('独立计量分析'):
            return
        kind = qt.QInputDialog.getItem(None,'分析类型','选择实验',['E1','E2','E4'],0,False)
        if isinstance(kind,tuple):
            kind = kind[0] if kind[1] else ''
        if not kind:
            return
        config = qt.QFileDialog.getOpenFileName(None,'选择预先冻结的分析配置 JSON',self.experiment_data_dir,'JSON (*.json)')
        if not config:
            return
        source = qt.QFileDialog.getOpenFileName(None,'选择独立计量 CSV（E2选择会话汇总 CSV）',self.experiment_data_dir,'CSV (*.csv)')
        if not source:
            return
        output=self._paper_new_output(str(kind),False)
        if kind == 'E4':
            plan = qt.QFileDialog.getOpenFileName(None,'选择冻结目标计划 CSV',self.experiment_data_dir,'CSV (*.csv)')
            journal = qt.QFileDialog.getOpenFileName(None,'选择全尝试台账 JSONL',self.experiment_data_dir,'JSONL (*.jsonl)')
            if not plan or not journal:
                return
            work = lambda:endpoint_study_report(str(plan),str(journal),str(source),str(config),str(output))
        elif kind == 'E1':
            work = lambda:calibration_acceptance_report(str(source),str(config),str(output))
        else:
            work = lambda:acquisition_session_report(str(source),str(config),str(output))
        self._start_analysis_job('独立参考 '+str(kind),work,lambda result:self._analysis_status('分析完成：'+str(output)))

    def onAnalyzePaperFaultStopButton(self):
        import qt
        if not self._guard_runtime_mutation('E6 故障及独立机械停机分析'):
            return
        config=qt.QFileDialog.getOpenFileName(None,'选择事先制定的故障与停机分析配置 JSON',self.experiment_data_dir,'JSON (*.json)')
        if not config:return
        measurement=qt.QFileDialog.getOpenFileName(None,'选择 physical_fault_stops.csv 独立故障/停机测量',self.experiment_data_dir,'CSV (*.csv)')
        if not measurement:return
        journal=qt.QFileDialog.getOpenFileName(None,'选择包含实际试次和 STOP 事件的 attempt_events_v2.jsonl',self.experiment_data_dir,'JSONL (*.jsonl)')
        if not journal:return
        output=self._paper_new_output('E6_fault_stop',False)
        fault_stop_report=_paper_module('module1_faults').fault_stop_report
        self._start_analysis_job('E6 独立停机分析',
            lambda:fault_stop_report(str(journal),str(measurement),str(config),str(output)),
            lambda result:self._analysis_status('独立故障和机械停机报告：'+str(output)))

    def onExportPaperTemplatesButton(self):
        import shutil
        atomic_json=_paper_module('module1_experiments').atomic_json
        StudyProtocol=_paper_module('module1_study').StudyProtocol
        metrology=_paper_module('module1_metrology')
        CALIBRATION_MEASUREMENT_FIELDS=metrology.CALIBRATION_MEASUREMENT_FIELDS
        ACQUISITION_SESSION_FIELDS=metrology.ACQUISITION_SESSION_FIELDS
        out = self._paper_new_output('templates')
        source_templates=Path(self.module_dir)/'templates'
        if source_templates.is_dir():
            shutil.copytree(str(source_templates),str(out/'input_templates'))
        with (out/'e6_event_plan.csv').open('x',encoding='utf-8-sig',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(EventPlan.FIELDS)
            # Balanced direction reversals and explicit short/long planned dwell.
            previous = np.zeros(4)
            for i in range(1,161):
                direction = 1 if ((i-1)//2)%2 == 0 else -1
                previous = previous + direction*np.array([.1,.08,.06,.04])
                dwell = (200,1000,2000,5000)[((i-1)//8)%4]
                factor = ('reversal' if i>1 and (i-1)%2==0 else 'nonreversal')+'_settle_'+str(dwell)
                writer.writerow([i]+previous.tolist()+[dwell,factor])
        atomic_json(out/'e4_protocol.json',StudyProtocol.template())
        fields_by_name = {'e1_independent_measurements.csv':CALIBRATION_MEASUREMENT_FIELDS+['SequenceId'],
            'e2_session_results.csv':ACQUISITION_SESSION_FIELDS,
            'session_manifest.csv':['role','path','session_id','acquisition_policy','date_block','placement_id','reference_cost_s','planning_cost_s'],
            'e4_independent_start.csv':['RunId','HostMonoTime','ReferenceFrame','ClockDomain','IndependentReference','ClockSyncValid','X1','Y1','X2','Y2','ReferenceSystem','CalibrationId','PositionUncertaintyMm','TimeUncertaintyS','ClockEvidencePath','ClockEvidenceSha256','DeviceExposureTime','HostReceiveMonoTime'],
            'clock_exposure_pairs.csv':['EvidenceId','DeviceExposureTime','HostExposureMonoTime','HostObservationUncertaintyS','TimestampSemantics'],
            'clock_receive_latency.csv':['EvidenceId','HostExposureMonoTime','HostReceiveMonoTime','TimeUncertaintyS']}
        fields_by_name['e6_independent_axes.csv']=fields_by_name['e4_independent_start.csv']
        for name,fields in fields_by_name.items():
            with (out/name).open('x',encoding='utf-8-sig',newline='') as stream:
                csv.writer(stream).writerow(fields)
        atomic_json(out/'clock_evidence_requirements.json',dict(
            instruction='Use independent exposure/host observations; valid flags alone are rejected.',
            affine=dict(required=['device_timestamps','host_observations_s','device_unit','timestamp_semantics=device_exposure','observation_kind=hardware_trigger or independent_exposure_observation']),
            latency=dict(required=['HostExposureMonoTime','HostReceiveMonoTime'],measurement='independent exposure observation; never infer latency from host receipts alone')))
        self._analysis_status('模板已另存；示例序列未执行：'+str(out))
