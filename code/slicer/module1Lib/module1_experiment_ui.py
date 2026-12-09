"""Slicer GUI adapters. Numerical work is delegated to the shared pure modules."""
from pathlib import Path
import csv
import importlib
import os
import queue
import threading
import time
import traceback
import numpy as np
if __package__:
    from .module1_experiments import (SessionRegistry, ExternalAxisReference, fit_bundle,
        calibrated_bundle, selected_bundle, evaluate_models, save_new_model, package_preflight, atomic_json,
        sha256_file, export_attempt_ledger, manual_axis_component_strength_bundle)
    from .module1_study import (export_budget_prefixes,run_model_scan,TaskReference,endpoint_report,
        dynamic_report,heldout_pose_report,write_csv,replay_memory,TASK_REFERENCE_FIELDS,export_cost_prefixes,
        StudyProtocol,fit_reference_bundle,generate_trial_plan)
else:
    from module1_experiments import (SessionRegistry, ExternalAxisReference, fit_bundle,
        calibrated_bundle, selected_bundle, evaluate_models, save_new_model, package_preflight, atomic_json,
        sha256_file, export_attempt_ledger, manual_axis_component_strength_bundle)
    from module1_study import (export_budget_prefixes,run_model_scan,TaskReference,endpoint_report,
        dynamic_report,heldout_pose_report,write_csv,replay_memory,TASK_REFERENCE_FIELDS,export_cost_prefixes,
        StudyProtocol,fit_reference_bundle,generate_trial_plan)


def _ui_module(name):
    return importlib.import_module('.'+name,__package__) if __package__ else importlib.import_module(name)


class ExperimentToolsMixin:
    def _setup_experiment_tools(self):
        import qt
        self._analysis_busy = False
        self._analysis_cancelled = False
        self._analysis_results = queue.Queue()
        self._session_registry = None
        if hasattr(self.ui, 'loadSessionRolesButton'):
            self.ui.loadSessionRolesButton.text = '导入 FIT / DEV / SEL / CAL / TEST 会话清单'
        self._comparison_model_paths = []
        self._target_plan, self._target_plan_cursor, self._active_plan_entry = [], 0, None
        self._external_reference_path = None
        self._external_reference = None
        self._external_reference_signature = None
        self._external_reference_used = set()
        self._task_reference_path=None
        self._physical_stop_path=None
        self._heldout_poses=[]
        self._study_protocol=None
        self._paper_start_evidence=None
        self._target_plan_path=None
        self._target_plan_sha256=None
        self.gpr_gate_enabled = False
        if hasattr(self.ui, 'gateCompensationCheckBox'):
            self.ui.gateCompensationCheckBox.setChecked(False)
            self.ui.gateCompensationCheckBox.connect('stateChanged(int)', self._on_gate_changed)
        bindings = {
            'experimentPreflightButton': self.onExperimentPreflightButton,
            'loadSessionRolesButton': self.onLoadSessionRolesButton,
            'clearSessionRolesButton': self.onClearSessionRolesButton,
            'calibrateGprButton': self.onCalibrateGprModelButton,
            'selectGprModelButton': self.onSelectGprModelButton,
            'selectCompareModelsButton': self.onSelectCompareModelsButton,
            'cancelAnalysisJobButton': self.onCancelAnalysisJobButton,
            'applyLearningPresetButton': self.onApplyLearningPresetButton,
            'applySweepSeedButton': self.onApplySweepSeedButton,
            'returnPairStartButton': self.onReturnPairStartButton,
            'exportExperimentAuditButton': self.onExportExperimentAuditButton,
            'loadExternalReferenceButton': self.onLoadExternalReferenceButton,
            'loadTargetPlanButton': self.onLoadTargetPlanButton,
            'nextPlannedTargetButton': self.onNextPlannedTargetButton,
            'runPlannedTargetButton': self.onRunPlannedTargetButton,
            'applyNominalGeometryButton': self.onApplyNominalGeometryButton,
            'exportBudgetPrefixesButton':self.onExportBudgetPrefixesButton,
            'exportCostPrefixesButton':self.onExportCostPrefixesButton,
            'replayMemoryButton':self.onReplayMemoryButton,
            'runP2ScanButton':self.onRunP2ScanButton,
            'exportStudyTemplatesButton':self.onExportStudyTemplatesButton,
            'loadTaskReferenceButton':self.onLoadTaskReferenceButton,
            'analyzeEndpointsButton':self.onAnalyzeEndpointsButton,
            'analyzeHeadFollowButton':self.onAnalyzeHeadFollowButton,
            'loadPhysicalStopButton':self.onLoadPhysicalStopButton,
            'recordHeldoutPoseButton':self.onRecordHeldoutPoseButton,
            'exportHeldoutPoseButton':self.onExportHeldoutPoseButton,
            'clearHeldoutPoseButton':self.onClearHeldoutPoseButton,
            'toolReuseCheckButton':self.onToolReuseCheckButton,
            'hysteresisReportButton':self.onHysteresisReportButton,
        }
        for name, callback in bindings.items():
            if not hasattr(self.ui, name):
                raise RuntimeError('Required experiment UI control missing: ' + name)
            getattr(self.ui, name).connect('clicked(bool)', callback)
        self._analysis_timer = qt.QTimer()
        self._analysis_timer.setInterval(50)
        self._analysis_timer.timeout.connect(self._poll_analysis_job)
        self.ui.p2FullTransitionCheck.setChecked(bool(self.gpr_use_full_transition))
        module1_calibration=_ui_module('module1_calibration')
        self.ui.geometryDzSpin.setValue(float(getattr(self.ukf,'dz_val',module1_calibration.GeometryConfig().dz_mm)))
        panel=qt.QGroupBox('论文实验：REF 与冻结的 E4 配对协议')
        form=qt.QVBoxLayout(panel)
        self._paper_protocol_status=qt.QLabel('先导入互斥会话清单；E4 计划须绑定协议及独立实测起点。')
        self._paper_protocol_status.setWordWrap(True)
        form.addWidget(self._paper_protocol_status)
        for text,callback in (('仅 REF 训练并冻结 P1 参考 GP（最多 800 点）',self.onTrainReferenceModelButton),
                              ('加载冻结 StudyProtocol JSON',self.onLoadStudyProtocolButton),
                              ('生成 E4 五方法随机配对计划（3 个会话 × 3 次重复）',self.onGeneratePaperTrialPlanButton),
                              ('核验当前计划的独立实测共同起点',self.onVerifyPaperStartButton),
                              ('结束当前 E4 协议并清除已应用目标',self.onClearStudyProtocolButton)):
            button=qt.QPushButton(text);button.connect('clicked(bool)',callback);form.addWidget(button)
        self.layout.addWidget(panel)
        if hasattr(self,'_setup_paper_runtime_tools'):self._setup_paper_runtime_tools()
        self._setup_axis_component_strength_controls()

    def _setup_axis_component_strength_controls(self):
        """Edit a draft only; a saved, validated artifact changes prediction."""
        import qt
        panel = qt.QGroupBox('每轴物理项 / GP 强度（手动另存）')
        layout = qt.QVBoxLayout(panel)
        note = qt.QLabel('预测残差 = α × 原始物理项 + β × 原始GP项。每轴分别设置，范围0至1；修改控件后须另存并加载才生效。')
        note.setWordWrap(True)
        layout.addWidget(note)
        grid = qt.QGridLayout()
        for column, text in enumerate(('轴', '物理项 α', 'GP项 β')):
            grid.addWidget(qt.QLabel(text), 0, column)
        self.axisStrengthPhysicalSpins, self.axisStrengthGpSpins = {}, {}
        for row, axis in enumerate(('X1', 'Y1', 'X2', 'Y2'), 1):
            grid.addWidget(qt.QLabel(axis), row, 0)
            for column, controls, suffix in ((1, self.axisStrengthPhysicalSpins, 'Physical'),
                                               (2, self.axisStrengthGpSpins, 'Gp')):
                spin = qt.QDoubleSpinBox()
                spin.setObjectName('axisStrength' + axis + suffix + 'Spin')
                spin.setRange(0., 1.)
                spin.setDecimals(12)
                spin.setSingleStep(.05)
                spin.setValue(1.)
                spin.setToolTip('相对于原始模型组件的绝对权重；反复另存不会叠乘。')
                controls[axis] = spin
                grid.addWidget(spin, row, column)
        layout.addLayout(grid)
        self.axisStrengthReadButton = qt.QPushButton('读取当前模型参数')
        self.axisStrengthReadButton.connect('clicked(bool)', self.onReadAxisComponentStrengthButton)
        self.axisStrengthResetButton = qt.QPushButton('控件恢复全1')
        self.axisStrengthResetButton.connect('clicked(bool)', self.onResetAxisComponentStrengthButton)
        self.axisStrengthSaveButton = qt.QPushButton('另存轴别强度模型并加载')
        self.axisStrengthSaveButton.connect('clicked(bool)', self.onSaveAxisComponentStrengthButton)
        self.axisStrengthAutoButton = qt.QPushButton('独立 DEV：自动拟合每轴 α/β 并另存')
        self.axisStrengthAutoButton.connect('clicked(bool)', self.onAutoFitAxisComponentStrengthButton)
        for button in (self.axisStrengthReadButton, self.axisStrengthResetButton,
                       self.axisStrengthSaveButton, self.axisStrengthAutoButton):
            layout.addWidget(button)
        self.axisStrengthStatusLabel = qt.QLabel('先加载60维物理记忆模型；自动拟合仅使用清单中的独立DEV，TEST不参与。')
        self.axisStrengthStatusLabel.setWordWrap(True)
        layout.addWidget(self.axisStrengthStatusLabel)
        self.axisStrengthPanel = panel
        target = self.ui.tabP1P2Content.layout() if hasattr(self.ui, 'tabP1P2Content') else self.layout
        position = target.indexOf(self.ui.loadResidualModelButton) if hasattr(self.ui, 'loadResidualModelButton') else -1
        if position >= 0:
            target.insertWidget(position + 1, panel)
        else:
            target.addWidget(panel)
        self._sync_axis_component_strength_controls()

    def _sync_axis_component_strength_controls(self):
        if not hasattr(self, 'axisStrengthPhysicalSpins'):
            return
        normalizer = _ui_module('module1_learning').normalize_axis_component_strength
        config = normalizer(getattr(self, 'gpr_axis_component_strength', None))
        supported = bool(getattr(self, 'is_gpr_trained', False)
                         and int(getattr(self, 'gpr_model_format_version', -1)) == 10
                         and getattr(self, 'gpr_model_family', '') in ('physical_memory_gpr', 'memory_gpr'))
        for i, axis in enumerate(('X1', 'Y1', 'X2', 'Y2')):
            self.axisStrengthPhysicalSpins[axis].setValue(config['physical'][i])
            self.axisStrengthGpSpins[axis].setValue(config['gp'][i])
            self.axisStrengthPhysicalSpins[axis].setEnabled(supported)
            self.axisStrengthGpSpins[axis].setEnabled(supported)
        self.axisStrengthReadButton.setEnabled(supported)
        self.axisStrengthResetButton.setEnabled(supported)
        self.axisStrengthSaveButton.setEnabled(supported)
        if hasattr(self, 'axisStrengthAutoButton'):
            self.axisStrengthAutoButton.setEnabled(supported)
        self._axis_strength_force_draft_values = False
        self._axis_strength_display_snapshot = {
            key: [float(controls[axis].value) for axis in ('X1', 'Y1', 'X2', 'Y2')]
            for key, controls in (('physical', self.axisStrengthPhysicalSpins), ('gp', self.axisStrengthGpSpins))}
        if not supported:
            self.axisStrengthStatusLabel.text = '先加载60维物理记忆模型；自动拟合仅使用清单中的独立DEV，TEST不参与。'
        else:
            status = ('均值已修改，须独立CAL；当前仅用于离线点预测。'
                      if getattr(self, 'gpr_axis_strength_requires_calibration', False)
                      else '当前模型参数已回填。修改控件不立即改变当前预测。')
            self.axisStrengthStatusLabel.text = 'α=' + str(config['physical']) + '；β=' + str(config['gp']) + '。' + status

    def onReadAxisComponentStrengthButton(self):
        if not self._guard_runtime_mutation('读取轴别强度参数'):
            return
        self._sync_axis_component_strength_controls()

    def onResetAxisComponentStrengthButton(self):
        if not self._guard_runtime_mutation('恢复轴别强度控件'):
            return
        for controls in (self.axisStrengthPhysicalSpins, self.axisStrengthGpSpins):
            for spin in controls.values():
                spin.setValue(1.)
        self._axis_strength_force_draft_values = True
        self.axisStrengthStatusLabel.text = '八个控件已恢复全1；当前模型未改变，另存并加载后才生效。'

    def _axis_component_strength_draft(self):
        """Preserve the exact saved coefficients when a rounded field was not edited."""
        normalizer = _ui_module('module1_learning').normalize_axis_component_strength
        saved = normalizer(getattr(self, 'gpr_axis_component_strength', None))
        snapshot = getattr(self, '_axis_strength_display_snapshot', {})
        force = getattr(self, '_axis_strength_force_draft_values', False)
        result = dict(saved)
        for key, controls in (('physical', self.axisStrengthPhysicalSpins), ('gp', self.axisStrengthGpSpins)):
            observed = [float(controls[axis].value) for axis in ('X1', 'Y1', 'X2', 'Y2')]
            result[key] = [saved[key][i] if not force and key in snapshot and value == snapshot[key][i]
                           else value for i, value in enumerate(observed)]
        return normalizer(result)

    def onSaveAxisComponentStrengthButton(self):
        import qt, slicer
        if not self._guard_runtime_mutation('另存轴别强度模型'):
            return
        try:
            if (not getattr(self, 'is_gpr_trained', False)
                    or int(getattr(self, 'gpr_model_format_version', -1)) != 10
                    or getattr(self, 'gpr_model_family', '') not in ('physical_memory_gpr', 'memory_gpr')):
                raise ValueError('先加载完整的60维物理记忆模型')
            source = os.path.realpath(self.gpr_model_file)
            expected_hash = getattr(self, '_loaded_model_sha256', '')
            if (source != getattr(self, '_loaded_model_path', None)
                    or not expected_hash or sha256_file(source) != expected_hash):
                raise ValueError('源模型文件已变化，请重新加载后再另存参数')
            config = ExperimentToolsMixin._axis_component_strength_draft(self)
            physical, gp = config['physical'], config['gp']
            proposed = str(Path(source).with_name(Path(source).stem + '_AXIS_MANUAL_' + str(time.time_ns()) + '.pkl'))
            output = qt.QFileDialog.getSaveFileName(None, '另存轴别强度模型（保留原件）', proposed, 'Models (*.pkl)')
            if not output:
                return
            output = os.path.realpath(str(output))
            if output == source or os.path.exists(output) or os.path.exists(output + '.axis_strength.json'):
                raise ValueError('轴别强度必须另存新文件；原模型保留')
            request = dict(kind='MANUAL_AXIS_STRENGTH', source=source, source_sha256=expected_hash,
                           output=output, config=config, selection_sources=[], TEST_used=False, training_changed=False)
            def worker():
                if sha256_file(source) != expected_hash:
                    raise ValueError('源模型在任务开始前发生变化')
                bundle = manual_axis_component_strength_bundle(source, physical, gp)
                if bundle['axis_strength_manual_provenance']['parent_model_sha256'] != expected_hash:
                    raise ValueError('源模型摘要与已加载模型不一致')
                return bundle
            def finished(bundle):
                if sha256_file(source) != expected_hash:
                    raise ValueError('源模型在任务期间发生变化，未采用候选')
                save_new_model(output, bundle)
                atomic_json(output + '.axis_strength.json', dict(request,
                    output_sha256=sha256_file(output),
                    requires_independent_CAL=bool(bundle.get('axis_strength_requires_calibration', False))))
                self._adopt_saved_model(output)
                self._sync_axis_component_strength_controls()
                self._analysis_status('轴别强度已另存并加载：' + output + '；未训练、未使用TEST选参数。')
            self._start_analysis_job('轴别强度另存', worker, finished, request=request)
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))

    def onAutoFitAxisComponentStrengthButton(self):
        import json, qt, slicer
        if not self._guard_runtime_mutation('独立 DEV 自动拟合轴别强度'):
            return
        try:
            if (not getattr(self, 'is_gpr_trained', False)
                    or int(getattr(self, 'gpr_model_format_version', -1)) != 10
                    or getattr(self, 'gpr_model_family', '') not in ('physical_memory_gpr', 'memory_gpr')):
                raise ValueError('先加载完整的60维物理记忆模型')
            registry = getattr(self, '_session_registry', None)
            if registry is None:
                raise ValueError('先在③会话模型导入含独立 DEV 和保留 TEST 的会话清单')
            registry.verify_unchanged()
            development = tuple(registry.paths('DEV'))
            protected = tuple(registry.paths('TEST'))
            if not development or not protected:
                raise ValueError('会话清单必须同时包含 DEV 与保留 TEST；不会回退使用FIT、CAL或TEST选参')
            source = os.path.realpath(self.gpr_model_file)
            expected_hash = getattr(self, '_loaded_model_sha256', '')
            if (source != getattr(self, '_loaded_model_path', None)
                    or not expected_hash or sha256_file(source) != expected_hash):
                raise ValueError('源模型文件已变化，请重新加载后再选参')
            protection_file = Path(__file__).resolve().parent.parent / 'Resources' / 'axis_strength_protected_tests.json'
            protection = json.loads(protection_file.read_text(encoding='utf-8'))
            if protection.get('schema_version') != 1 or not protection.get('sources'):
                raise ValueError('保留TEST身份清单无效，请恢复安装文件')
            protected_sources = tuple(dict(item) for item in protection['sources'])
            proposed = str(Path(source).with_name(Path(source).stem + '_AXIS_DEV_' + str(time.time_ns()) + '.pkl'))
            output = qt.QFileDialog.getSaveFileName(None, '另存独立DEV拟合的轴别强度模型', proposed, 'Models (*.pkl)')
            if not output:
                return
            output = os.path.realpath(str(output))
            sidecars = (output + '.axis_strength.json', output + '.axis_strength_report.json')
            if output == source or any(os.path.exists(path) for path in (output,) + sidecars):
                raise ValueError('自动拟合必须另存新工件，模型及报告文件名均不能已存在')
            override = self._fixed_tool_compatibility_override() if hasattr(self, '_fixed_tool_compatibility_override') else None
            request = dict(kind='DEV_AXIS_STRENGTH', source=source, source_sha256=expected_hash,
                           output=output, development_paths=list(development), protected_test_paths=list(protected),
                           DEV_used=True, TEST_used=False, strength_parameters_fitted=True,
                           GP_refit=False, physical_coefficients_refit=False)
            def worker():
                registry.verify_unchanged()
                if sha256_file(source) != expected_hash:
                    raise ValueError('源模型在任务开始前发生变化')
                fit = _ui_module('module1_axis_strength').auto_axis_component_strength_bundle
                bundle = fit(source, development, protected_test_paths=protected,
                             protected_test_sources=protected_sources, calibration_override=override)
                if bundle['axis_strength_auto_provenance']['parent_model_sha256'] != expected_hash:
                    raise ValueError('自动拟合父模型与当前加载摘要不一致')
                return bundle
            def finished(bundle):
                registry.verify_unchanged()
                if sha256_file(source) != expected_hash:
                    raise ValueError('源模型在任务期间发生变化，未采用候选')
                if any(os.path.exists(path) for path in (output,) + sidecars):
                    raise ValueError('输出文件名已被占用，未采用候选')
                save_new_model(output, bundle)
                atomic_new = _ui_module('module1_metrology').atomic_new
                atomic_new(sidecars[1], bundle['axis_strength_auto_report'])
                atomic_new(sidecars[0], dict(request, output_sha256=sha256_file(output),
                    config=bundle['axis_component_strength'], report_path=sidecars[1],
                    requires_independent_CAL=bool(bundle.get('axis_strength_requires_calibration', False))))
                self._adopt_saved_model(output)
                self._sync_axis_component_strength_controls()
                self._analysis_status('DEV轴别强度拟合完成，已另存并加载：' + output
                    + '；8个强度已拟合，原GP和物理系数未重训，保留TEST未参与选参。')
            self._start_analysis_job('独立 DEV 轴别强度拟合', worker, finished, request=request)
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))

    def onTrainReferenceModelButton(self):
        import qt,slicer
        if not self._guard_runtime_mutation('REF 参考 GP 训练'):return
        try:
            if self._session_registry is None:raise ValueError('先加载包含独立 REF 会话的角色清单')
            self._read_p1p2_options()
            budget=int(self.gpr_training_max_samples)
            if not 5<=budget<=800:raise ValueError('P1 精确 GP 参考预算必须为 5 至 800；请先修改训练预算')
            output=qt.QFileDialog.getSaveFileName(None,'另存 REF 冻结参考模型',
                os.path.join(self.calibration_save_dir,'model_REF_'+str(time.time_ns())+'.pkl'),'Models (*.pkl)')
            if not output:return
            output=str(output)
            if os.path.exists(output):raise ValueError('REF 模型必须另存为新文件')
            if os.path.exists(output+'.reference.json'):raise ValueError('REF 来源旁文件已存在；请选择新工件名')
            options=dict(p2_play_radii_mm=[float(self.ui.p2RadiusSmallSpin.value),float(self.ui.p2RadiusLargeSpin.value)],
                p2_relaxation_s=float(self.ui.p2TauSpin.value),p2_ablation='none',
                gpr_training_seed=int(self.ui.gprTrainingSeedSpin.value))
            registry=self._session_registry;family=str(self.gpr_training_family);restarts=int(self.ui.gprRestartsSpin.value)
            def finished(bundle):
                atomic_new=_ui_module('module1_metrology').atomic_new
                save_new_model(output,bundle)
                atomic_new(output+'.reference.json',dict(schema_version=1,reference_role='REF',model_path=output,
                    model_sha256=sha256_file(output),reference_sources=bundle['reference_sources'],
                    reference_collection_cost_evidence=bundle['reference_collection_cost_evidence'],
                    reference_collection_boundary_span_s=bundle['reference_collection_boundary_span_s'],
                    reference_fit_wall_s=bundle['reference_fit_wall_s'],
                    reference_shared_observed_cost_s=bundle['reference_shared_observed_cost_s']))
                self._adopt_saved_model(output)
                self._analysis_status('REF 已独立训练、冻结并加载；正式 FIT/SEL/CAL/TEST 未使用：'+output)
            self._start_analysis_job('REF 参考 GP',
                lambda:fit_reference_bundle(registry,family,budget,n_restarts=restarts,options=options),finished)
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onLoadStudyProtocolButton(self):
        import qt,slicer
        if not self._guard_runtime_mutation('加载冻结研究协议'):return
        path=qt.QFileDialog.getOpenFileName(None,'选择预先冻结的 StudyProtocol JSON',self.experiment_data_dir,'JSON (*.json)')
        if not path:return
        try:
            self._study_protocol=StudyProtocol.load(str(path));self._paper_start_evidence=None
            self._paper_protocol_status.text='已加载协议 '+self._study_protocol.digest[:20]+'；启动时重新核验实际配置与独立共同起点。'
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onGeneratePaperTrialPlanButton(self):
        import qt,slicer
        if not self._guard_runtime_mutation('生成冻结 E4 目标计划'):return
        try:
            protocol=getattr(self,'_study_protocol',None)
            if protocol is None or not protocol.path:raise ValueError('先加载预先冻结的 StudyProtocol JSON')
            target=qt.QFileDialog.getOpenFileName(None,'选择真实 World 目标坐标 CSV（TargetId,PX,PY,PZ,DX,DY,DZ）',self.experiment_data_dir,'CSV (*.csv)')
            if not target:return
            model32=qt.QFileDialog.getOpenFileName(None,'选择冻结的 32 维 GP 模型',self.calibration_save_dir,'Models (*.pkl)')
            if not model32:return
            modelp2=qt.QFileDialog.getOpenFileName(None,'选择冻结的 60 维 PM-GP 模型',self.calibration_save_dir,'Models (*.pkl)')
            if not modelp2:return
            output=os.path.join(self.experiment_data_dir,'E4_plan_'+str(time.time_ns()))
            report=generate_trial_plan(str(target),str(model32),str(modelp2),output,protocol_path=protocol.path)
            self._analysis_status('E4 计划已冻结；统一导入跨会话主计划，统计使用相同文件：'+report['canonical_plan_path'])
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onClearStudyProtocolButton(self):
        if not self._guard_runtime_mutation('结束当前 E4 协议'):return
        self._study_protocol=None;self._paper_start_evidence=None
        self._active_plan_entry=None;self._paper_actual_profile=None
        self._paper_protocol_status.text='当前 E4 协议与目标已解除；已保存的计划、模型和实验日志保留。'

    def _paper_set_measurement_policy_controls(self,policy):
        if hasattr(self.ui,'measurementPolicyCombo'):
            self.ui.measurementPolicyCombo.setCurrentIndex(0 if policy=='raw_single_v1' else 1)
        self._read_measurement_policy()

    def _paper_protocol_for_active_plan(self):
        row=getattr(self,'_active_plan_entry',None)
        protocol=getattr(self,'_study_protocol',None)
        if row and row.get('ProtocolPath'):
            if protocol is None or protocol.path!=str(Path(row['ProtocolPath']).resolve()):
                protocol=StudyProtocol.load(row['ProtocolPath']);self._study_protocol=protocol
            if protocol.file_sha256!=row.get('ProtocolSha256'):raise ValueError('计划绑定的协议 SHA256 不匹配')
        if row and row.get('StudyVariant') in StudyProtocol.METHODS and protocol is None:
            raise ValueError('E4 配对计划必须绑定冻结 StudyProtocol')
        return protocol

    def _paper_verify_current_start(self,protocol):
        row=getattr(self,'_active_plan_entry',None)
        if row is None:raise ValueError('研究协议启动必须先应用冻结目标计划的一行')
        if not row.get('StartReferenceRunId'):raise ValueError('计划缺少 StartReferenceRunId 独立起点测量身份')
        evidence=protocol.capture_start(self,getattr(self,'_external_reference_path',None),row['StartReferenceRunId'])
        self._paper_start_evidence=evidence
        return evidence

    def onVerifyPaperStartButton(self):
        import slicer
        if not self._guard_runtime_mutation('独立实测共同起点'):return
        try:
            protocol=self._paper_protocol_for_active_plan()
            if protocol is None:raise ValueError('先加载冻结协议和目标计划')
            evidence=self._paper_verify_current_start(protocol)
            self._paper_protocol_status.text='独立实测起点已核验；启动时必须再次核验新鲜测量：'+str(evidence['independent_q_mm'])
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def _paper_preflight_guidance(self,method):
        """Called by every main guidance entry before any physical write."""
        protocol=self._paper_protocol_for_active_plan()
        if protocol is None:return True
        row=getattr(self,'_active_plan_entry',None)
        if row is None:raise ValueError('协议已冻结；请先应用一行已绑定协议的研究计划')
        if not row.get('ProtocolPath') or row.get('ProtocolSha256')!=protocol.file_sha256:
            raise ValueError('目标计划没有绑定当前冻结协议')
        if self._target_plan_path and sha256_file(self._target_plan_path)!=self._target_plan_sha256:
            raise ValueError('应用后目标计划文件发生改变；请重新导入')
        if row['Method']!=method:raise ValueError('启动方法与当前计划不一致')
        # Apply the same registered numerical settings to every method before
        # the main entry freezes its actual ControlProfile.
        protocol.apply(self)
        self.control_mode='ukf' if method=='ukf_gpr' else method
        self.control_use_gpr=method=='ukf_gpr'
        for name,checkbox in self.learningChannelChecks.items():
            checkbox.setChecked(self.control_use_gpr and name!='feedback_gain_schedule')
        if method=='ukf_gpr':
            if (not row.get('ModelPath') or not row.get('ModelSha256') or
                    os.path.realpath(self.gpr_model_file)!=os.path.realpath(row['ModelPath']) or
                    sha256_file(self.gpr_model_file)!=row['ModelSha256']):
                raise ValueError('当前模型与计划冻结的路径/SHA256 不一致')
        actual_pos=np.asarray(self.parse_vector(self.ui.vector1Edit.text.strip()),float)
        actual_dir=np.asarray(self.parse_vector(self.ui.vector2Edit.text.strip()),float)
        if (actual_pos.shape!=(3,) or actual_dir.shape!=(3,) or not np.isfinite([actual_pos,actual_dir]).all() or
                np.linalg.norm(actual_dir)<1e-9 or not np.allclose(actual_pos,row['_pos'],rtol=0,atol=1e-7) or
                not np.allclose(actual_dir/np.linalg.norm(actual_dir),row['_dir'],rtol=0,atol=1e-7)):
            raise ValueError('应用计划后目标被修改；请重新应用该目标')
        self._paper_actual_profile=protocol.validate_widget(self,method,row.get('StudyVariant'))
        self._paper_verify_current_start(protocol)
        return True

    def _paper_initialize_runtime_memory(self):
        protocol=getattr(self,'_study_protocol',None)
        if protocol is not None and protocol.data['memory_policy']!='reset':
            raise ValueError('只有已预注册的统一冷启动 reset 在本版本中受支持')
        self._reset_physical_memory('paper_protocol_cold_reset' if protocol else 'feedback_run_start')
        self.gpr_prev_q_m=None;self.gpr_prev_prev_q_m=None
        self.prev_delta_q_cmd=np.zeros(4);self.prev_prev_delta_q_cmd=np.zeros(4)
        return True

    def _paper_context_fields(self):
        protocol=getattr(self,'_study_protocol',None)
        if protocol is None:return {}
        row=getattr(self,'_active_plan_entry',None) or {}
        return dict(ProtocolDigest=protocol.digest,ProtocolPath=protocol.path,ProtocolSha256=protocol.file_sha256,
            StudyId=protocol.data['study_id'],MemoryPolicy=protocol.data['memory_policy'],
            require_exposure_sync=protocol.data['require_exposure_sync'],dropout_stop_s=protocol.data['dropout_stop_s'],
            statistics_plan_path=protocol.statistics_plan_path,statistics_plan_sha256=protocol.statistics_plan_digest,
            statistics_plan_file_sha256=protocol.data['statistics_plan_sha256'],
            statistics_plan_frozen_wall_time=protocol.loaded_wall_time,
            statistics_plan_frozen_monotonic=protocol.loaded_monotonic,
            inference_scope='confirmatory_plan_bound' if protocol.statistics_plan_path else 'exploratory_no_frozen_statistics_plan',
            PairStartReference=getattr(self,'_paper_start_evidence',None),
            FrozenRuntime=dict(protocol.data['runtime']),ActualControlProfile=getattr(self,'_paper_actual_profile',None),
            FrozenCondition=list(protocol.data['condition_signature']),
            TargetPlanSha256=getattr(self,'_target_plan_sha256',None),StartReferenceRunId=row.get('StartReferenceRunId'),
            planned_method=row.get('Method'),planned_trial_index=row.get('TrialIndex'))

    def _analysis_status(self, text):
        self.ui.analysisJobStatusLabel.text = str(text)
        if hasattr(self.ui, 'logTextEdit'): self.ui.logTextEdit.append(str(text))

    def _start_analysis_job(self, label, worker, done, request=None):
        if not self._guard_runtime_mutation(label): return False
        self._analysis_busy, self._analysis_cancelled = True, False
        self._analysis_status(label + '：后台运行中；运动入口暂时锁定。')
        self._analysis_done = done
        self._analysis_label = label
        self._analysis_request = request
        def run():
            try: result = (True, worker())
            except Exception as exc: result = (False, str(exc) + '\n' + traceback.format_exc())
            self._analysis_results.put(result)
        self._analysis_thread = threading.Thread(target=run,daemon=True,name='module1-analysis')
        self._analysis_thread.start(); self._analysis_timer.start()
        return True

    def _poll_analysis_job(self):
        import slicer
        try: ok, value = self._analysis_results.get_nowait()
        except queue.Empty: return
        self._analysis_timer.stop(); self._analysis_busy = False
        if self._analysis_cancelled:
            self._analysis_status('后台任务已结束；已取消结果采用，当前模型未更改。'); return
        if not ok:
            failure=os.path.join(self.experiment_data_dir,'analysis_failure_'+str(time.time_ns())+'.json')
            atomic_json(failure,dict(label=getattr(self,'_analysis_label',''),reason=value,wall_time=time.time(),request=getattr(self,'_analysis_request',None)))
            self._analysis_status('后台任务失败：' + value.split('\n')[0])
            slicer.util.errorDisplay(value); return
        try: self._analysis_done(value)
        except Exception as exc:
            self._analysis_status('结果保存 / 采用失败：' + str(exc)); slicer.util.errorDisplay(str(exc))

    def onCancelAnalysisJobButton(self):
        if getattr(self,'_analysis_busy',False):
            self._analysis_cancelled = True
            self._analysis_status('已取消结果采用；等待数值线程结束后释放运动入口。')

    def _choose_csvs(self,title):
        import qt
        return self._normalize_qfiledialog_paths(qt.QFileDialog.getOpenFileNames(
            None,title,self.gpr_session_data_dir,'CSV (*.csv)'))

    def _role_paths(self, role, fallback):
        registry = getattr(self,'_session_registry',None)
        if registry is not None:
            registry.verify_unchanged()
            paths = registry.paths(role)
            if not paths: raise ValueError('会话清单没有 ' + role + ' 文件')
            return paths
        return list(fallback)

    def onLoadSessionRolesButton(self):
        import qt, slicer
        if not self._guard_runtime_mutation('导入会话清单'): return
        path=qt.QFileDialog.getOpenFileName(None,'选择 role,path 会话清单',self.experiment_data_dir,'CSV (*.csv)')
        if not path:return
        try:
            registry=SessionRegistry.load(str(path))
            self._session_registry=registry
            self.gpr_selected_training_files=registry.paths('FIT')
            self.gpr_uncertainty_calibration_files=registry.paths('CAL')
            self.ui.sessionRolesLabel.text='；'.join(f'{r}: {len(registry.paths(r))} 会话' for r in registry.ROLES)
            self._update_gpr_selection_label()
            self._analysis_status('会话清单通过身份、哈希及角色互斥检查。')
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onClearSessionRolesButton(self):
        if not self._guard_runtime_mutation('清除角色清单'):return
        self._session_registry=None
        self.ui.sessionRolesLabel.text='已清除角色清单；恢复手动选择会话。'

    def _adopt_saved_model(self,path):
        if not self.load_gpr_model(model_path=str(path)):
            raise ValueError('候选工件未通过结构校验；原模型、路径和物理记忆保留')

    def onTrainGPRButton(self):
        import qt, slicer
        if not self._guard_runtime_mutation('训练模型'):return
        try:
            self._read_p1p2_options()
            paths=self._role_paths('FIT',self.gpr_selected_training_files)
            if not paths:paths=self._choose_csvs('选择仅用于 FIT 的完整会话')
            if not paths:return
            family=str(self.gpr_training_family); budget=int(self.gpr_training_max_samples)
            output=qt.QFileDialog.getSaveFileName(None,'另存 FIT 模型（选择新文件名）',
                os.path.join(self.calibration_save_dir,'model_FIT_'+str(time.time_ns())+'.pkl'),'Models (*.pkl)')
            if not output:return
            output=str(output)
            if os.path.exists(output):raise ValueError('训练输出必须为新文件；原模型保留。')
            options=dict(p2_play_radii_mm=[float(self.ui.p2RadiusSmallSpin.value),float(self.ui.p2RadiusLargeSpin.value)],
                p2_relaxation_s=float(self.ui.p2TauSpin.value),
                p2_ablation=('none','no_stop','no_dwell')[int(self.ui.p2AblationCombo.currentIndex)],
                gpr_training_seed=int(self.ui.gprTrainingSeedSpin.value))
            restarts=int(self.ui.gprRestartsSpin.value)
            if family in ('gpr','axiswise_hybrid_v1') and options['p2_ablation']!='none':
                raise ValueError('32维方法须选择完整记忆选项 机制消融仅用于60维模型')
            self._analysis_request=dict(kind='FIT',output=output,family=family,max_samples=budget,restarts=restarts,options=options,
                sources=[dict(path=str(p),sha256=sha256_file(p)) for p in paths])
            if os.path.exists(output+'.request.json'):raise ValueError('该训练请求已存在 请选择新的工件名')
            atomic_json(output+'.request.json',self._analysis_request)
            def finished(bundle):
                save_new_model(output,bundle)
                self._adopt_saved_model(output)
                self._analysis_status('FIT 训练完成，已另存并加载：'+output)
            self._start_analysis_job('FIT 训练',lambda:fit_bundle(paths,family,budget,n_restarts=restarts,options=options),finished,request=self._analysis_request)
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onCalibrateGprModelButton(self):
        import qt, slicer
        if not self._guard_runtime_mutation('独立 CAL'):return
        try:
            if not self.is_gpr_trained or not os.path.isfile(self.gpr_model_file):raise ValueError('先加载 FIT 模型')
            paths=self._role_paths('CAL',self.gpr_uncertainty_calibration_files)
            if not paths:paths=self._choose_csvs('选择独立 CAL 会话')
            if not paths:return
            source=str(self.gpr_model_file)
            output=qt.QFileDialog.getSaveFileName(None,'另存 CAL 模型（保留 FIT 原件）',
                str(Path(source).with_name(Path(source).stem+'_CAL_'+str(time.time_ns())+'.pkl')),'Models (*.pkl)')
            if not output:return
            output=str(output)
            if os.path.exists(output) or os.path.realpath(output)==os.path.realpath(source):raise ValueError('CAL 必须另存新工件')
            def finished(bundle):
                save_new_model(output,bundle)
                self._adopt_saved_model(output)
                self._analysis_status('CAL 完成；源工件哈希未变化，已加载新工件：'+output)
            override=self._fixed_tool_compatibility_override() if hasattr(self,'_fixed_tool_compatibility_override') else None
            self._start_analysis_job('独立 CAL',lambda:calibrated_bundle(source,paths,calibration_override=override),finished)
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onSelectGprModelButton(self):
        import qt,slicer
        if not self._guard_runtime_mutation('独立 SEL'):return
        try:
            paths=self._role_paths('SEL',[])
            if not paths:paths=self._choose_csvs('选择只用于模型选择的 SEL 会话')
            if not paths:return
            models=list(self._comparison_model_paths or [self.gpr_model_file])
            output=qt.QFileDialog.getSaveFileName(None,'另存 SEL 冻结工件',
                os.path.join(self.calibration_save_dir,'model_SEL_'+str(time.time_ns())+'.pkl'),'Models (*.pkl)')
            if not output:return
            output=str(output)
            if os.path.exists(output):raise ValueError('SEL 输出必须是新文件')
            def finished(bundle):
                save_new_model(output,bundle);self._adopt_saved_model(output)
                self._analysis_status('SEL 选择完成，模型和选择会话已冻结：'+output)
            self._start_analysis_job('独立 SEL',lambda:selected_bundle(models,paths),finished)
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onSelectCompareModelsButton(self):
        import qt
        if not self._guard_runtime_mutation('选择模型对照'):return
        paths=self._normalize_qfiledialog_paths(qt.QFileDialog.getOpenFileNames(
            None,'选择使用共同 TEST 的模型',self.calibration_save_dir,'Models (*.pkl)'))
        if paths:
            self._comparison_model_paths=paths
            self.ui.modelComparisonLabel.text='共同 TEST 比较：'+'，'.join(os.path.basename(p) for p in paths)

    def onEvaluateGprUncertaintyButton(self):
        import slicer
        if not self._guard_runtime_mutation('只读 TEST'):return
        try:
            paths=self._role_paths('TEST',[])
            if not paths:paths=self._choose_csvs('选择只读 TEST 会话（不用于 CAL）')
            if not paths:return
            models=list(self._comparison_model_paths or [self.gpr_model_file])
            output=os.path.join(self.experiment_data_dir,'test_'+str(time.time_ns()))
            def finished(report):
                self.last_uncertainty_summary=report
                self._analysis_status(f"只读 TEST 完成：共同事件 {report['common_sample_count']}，模型文件未改写；结果：{output}")
            cal_paths=self._session_registry.paths('CAL') if self._session_registry else None
            override=self._fixed_tool_compatibility_override() if hasattr(self,'_fixed_tool_compatibility_override') else None
            self._start_analysis_job('只读 TEST',lambda:evaluate_models(models,paths,output,cal_paths,calibration_override=override),finished)
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onApplyLearningPresetButton(self):
        if not self._guard_runtime_mutation('消融配置'):return
        index=int(self.ui.learningPresetCombo.currentIndex)
        names=list(self.learningChannelChecks)
        for key,checkbox in self.learningChannelChecks.items():checkbox.setChecked(True)
        if 1<=index<=5:
            self.learningChannelChecks[names[index-1]].setChecked(False)
            if index==3:self.learningChannelChecks['feedforward_confidence'].setChecked(False)
        elif index==6:
            for checkbox in self.learningChannelChecks.values():checkbox.setChecked(False)
        elif index==7:
            self.learningChannelChecks['feedback_gain_schedule'].setChecked(False)
            self.learningChannelChecks['feedforward_confidence'].setChecked(False)
        elif index==8:self.learningChannelChecks['feedback_gain_schedule'].setChecked(False)
        self._analysis_status('消融控件已更新；每次开始时冻结配置和摘要。')

    def onApplySweepSeedButton(self):
        if not self._guard_runtime_mutation('设置采集种子'):return
        self.set_next_gpr_sweep_seed(int(self.ui.sweepSeedSpin.value))
        self._analysis_status('下一采集会话种子已设置：'+str(int(self.ui.sweepSeedSpin.value)))

    def onReturnPairStartButton(self):
        import slicer
        if not self._guard_runtime_mutation('返回配对起点'):return
        state=getattr(self,'_sequence_pair_initial_state',None)
        if state is None:
            slicer.util.warningDisplay('当前试次尚未记录路径共同起点。');return
        try:
            plan=self._plan_goto_command(np.asarray(state,float))
            if plan.no_motion:
                self._analysis_status('当前已在序列化共同起点。');return
            if self.send_goto_command(plan):
                self._clear_pending_open_loop(clear_event_history=True);self.is_motor_moving=True
        except ValueError as exc:slicer.util.warningDisplay(str(exc))

    def _experiment_preflight(self):
        import slicer
        report=package_preflight(self.module_dir)
        head=slicer.mrmlScene.GetFirstNodeByName('Head')
        controller=getattr(self,'serial_controller',None)
        report['runtime']=dict(lifecycle=self.run_lifecycle.phase,serial_connected=bool(controller and controller.connected),
            hardware_home=bool(self.home_pressed and controller and not controller.resync_required),
            fresh_probe=bool(self._latest_ndi_frame_is_fresh()),head_model=bool(head and head.GetPolyData() and head.GetPolyData().GetNumberOfCells()>0),
            idle=not self._experiment_is_busy(),
            X_calibrated=bool(self.base_to_tip_is_calibrated),Y_calibrated=bool(self.is_calibrated),
            calibration_status=str(self.calibration_validation_status),
            head_bound=bool(self.head_tracking_registered),head_visible=bool(self.head_tracking_visible))
        report['resources']={n:os.path.isfile(os.path.join(self.module_dir,n)) for n in
                             ('ProbeA.rom','head.rom','TipToTool.h5','ReferenceToRas.h5')}
        if hasattr(self,'_read_measurement_policy'):
            self._read_measurement_policy()
        report['control_profile']=self._build_control_profile(read_controls=True).snapshot
        report['fixed_tool_reference']=(self._fixed_tool_state_snapshot()
            if hasattr(self,'_fixed_tool_state_snapshot') else {'active':False})
        if report['fixed_tool_reference']['active']:
            report['runtime']['Y_calibrated']=bool(report['runtime']['Y_calibrated']
                and report['fixed_tool_reference']['base_frame_calibrated_this_start'])
        required=('idle','serial_connected','hardware_home','fresh_probe','head_model','X_calibrated','Y_calibrated')
        report['blocking_items']=[k for k in required if not report['runtime'][k]]
        report['blocking_items']+=['missing:'+name for name in report['missing_files']]
        report['motion_ready']=not report['blocking_items']
        report['scope']='Basic static alignment prerequisites; method-specific checks still run at start'
        report['head_follow_binding_ready']=bool(report['motion_ready'] and report['runtime']['head_bound']
                                         and report['runtime']['head_visible'])
        return report

    def onExperimentPreflightButton(self):
        import slicer
        try:
            report=self._experiment_preflight()
            path=os.path.join(self.experiment_data_dir,'preflight_'+str(time.time_ns())+'.json')
            atomic_json(path,report)
            missing=report['blocking_items']
            self._analysis_status(('基本静态对准前置项已通过；各方法启动时仍会检查模型和目标。' if report['motion_ready'] else '尚未就绪：'+','.join(missing))+' 报告：'+path)
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onExportExperimentAuditButton(self):
        import slicer
        if not self._guard_runtime_mutation('导出实验审计'):return
        try:
            report=self._experiment_preflight()
            report['context']=self._experiment_context()
            report['session_roles']=None if self._session_registry is None else self._session_registry.entries
            journal=os.path.join(self.experiment_data_dir,'attempt_events_v2.jsonl')
            if os.path.exists(journal):
                report['all_attempts']=export_attempt_ledger(journal,os.path.join(self.experiment_data_dir,'all_attempt_ledger.csv'))
                report['feedback_attempts']=export_attempt_ledger(journal,os.path.join(self.experiment_data_dir,'feedback_attempt_ledger.csv'),'feedback')
            path=os.path.join(self.experiment_data_dir,'experiment_audit_'+str(time.time_ns())+'.json')
            atomic_json(path,report)
            self._analysis_status('配置、文件摘要和未完成尝试审计已导出：'+path)
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onLoadExternalReferenceButton(self):
        import qt,slicer
        if not self._guard_runtime_mutation('选择独立参考'):return
        path=qt.QFileDialog.getOpenFileName(None,'选择同一主机时钟域的独立四轴参考 CSV',self.experiment_data_dir,'CSV (*.csv)')
        if not path:return
        try:
            reference=ExternalAxisReference.load(str(path),float(self.ui.externalReferenceToleranceSpin.value))
            self._external_reference_path=str(path); self._external_reference=reference
            self._external_reference_signature=None; self._external_reference_used=set()
            self.ui.ukfReferenceSourceComboBox.setCurrentIndex(2)
            self.ui.externalReferenceStatusLabel.text=f'已选择 {path}；独立比较还需逐帧曝光证据重放和合并时间误差检查。'
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def _synced_axis_reference(self):
        path=getattr(self,'_external_reference_path',None)
        if not path:return None
        try:
            stat=os.stat(path);signature=(stat.st_size,stat.st_mtime_ns)
            if signature!=self._external_reference_signature:
                reference=ExternalAxisReference.load(path,float(self.ui.externalReferenceToleranceSpin.value))
                reference.used=set(self._external_reference_used)
                source_sha256=sha256_file(path)
                after=os.stat(path)
                if signature!=(after.st_size,after.st_mtime_ns):return None
                self._external_reference=reference;self._external_reference_signature=signature
                self._external_reference_source_sha256=source_sha256
            context=getattr(self,'_audit_run_context',None) or {}
            snapshot=getattr(self,'_control_frame_snapshot',None) or {}
            clock=snapshot.get('clock_fields') or {}
            tolerance=float(self.ui.externalReferenceToleranceSpin.value)
            if not clock.get('valid') or not clock.get('mapping_digest'):return None
            ClockMapping=_ui_module('module1_metrology').ClockMapping
            ndi_path=snapshot.get('clock_evidence_path')
            ndi_sha=snapshot.get('clock_evidence_sha256')
            if not ndi_path or not ndi_sha or sha256_file(ndi_path)!=ndi_sha:return None
            ndi_mapping=ClockMapping.from_document(ndi_path)
            ndi=ndi_mapping.map_exposure(device_time=snapshot.get('device_time'),
                receive_time=snapshot.get('receive_monotonic'),now=time.monotonic())
            if (not ndi['valid'] or ndi_mapping.mapping_digest!=clock['mapping_digest'] or
                abs(float(clock['capture_host_s'])-ndi['capture_host_s'])>1e-7):return None
            value=self._external_reference.match(context.get('run_id',''),ndi['capture_host_s'])
            self._external_reference_used=set(self._external_reference.used)
            if value is None:return None
            rows=[r for r in self._external_reference.rows if r['RunId']==context.get('run_id','')
                  and float(r['HostMonoTime'])==value['reference_time']]
            if len(rows)!=1:return None
            row=rows[0]
            if not str(row.get('ReferenceSystem','')).strip() or not str(row.get('CalibrationId','')).strip():return None
            reference_clock_path=(Path(path).resolve().parent/row['ClockEvidencePath']).resolve()
            if sha256_file(reference_clock_path)!=row['ClockEvidenceSha256']:return None
            mapping=ClockMapping.from_document(str(reference_clock_path))
            mapped=mapping.map_exposure(device_time=row.get('DeviceExposureTime') or None,
                receive_time=row['HostReceiveMonoTime'],now=time.monotonic())
            uncertainty=float(row['TimeUncertaintyS']);position_uncertainty=float(row['PositionUncertaintyMm'])
            if (not mapped['valid'] or not np.isfinite([uncertainty,position_uncertainty]).all()
                or min(uncertainty,position_uncertainty)<0 or uncertainty+1e-12<mapped['uncertainty_s']
                or not mapped['lower_host_s']-1e-12<=value['reference_time']<=mapped['upper_host_s']+1e-12
                or value['time_error_s']+uncertainty+ndi['uncertainty_s']>tolerance):return None
            after=os.stat(path)
            if signature!=(after.st_size,after.st_mtime_ns):return None
            self._last_reference_time_error_s=value['time_error_s']
            self._last_reference_evidence=dict(reference_time=value['reference_time'],time_error_s=value['time_error_s'],
                time_uncertainty_s=uncertainty,position_uncertainty_mm=position_uncertainty,
                clock_mapping_digest=mapping.mapping_digest,clock_evidence_sha256=row['ClockEvidenceSha256'],
                reference_source_sha256=self._external_reference_source_sha256)
            return value
        except (OSError,ValueError,KeyError,TypeError):return None

    def onLoadTargetPlanButton(self):
        import qt,slicer
        if not self._guard_runtime_mutation('导入目标计划'):return
        path=qt.QFileDialog.getOpenFileName(None,'选择 World 坐标实验计划',self.experiment_data_dir,'CSV (*.csv)')
        if not path:return
        try:
            with open(str(path),encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
            if not rows:raise ValueError('计划没有目标行')
            allowed={'dls','ukf','ukf_gpr','lqr','lqr_gpr','open_loop','open_loop_gpr','head_follow'}
            for row in rows:
                if row['Method'] not in allowed or row.get('Coordinate','World')!='World':raise ValueError('不支持的方法或坐标约定')
                p=np.asarray([row[k] for k in ('PX','PY','PZ')],float)
                d=np.asarray([row[k] for k in ('DX','DY','DZ')],float)
                if not np.isfinite([p,d]).all() or np.linalg.norm(d)<1e-9:raise ValueError('目标或方向无效')
                row['_pos'],row['_dir']=p,d/np.linalg.norm(d)
                if row.get('FeedbackStateSource','posterior') not in ('posterior','measured'):raise ValueError('反馈状态来源无效')
                if row.get('ModelPath'):
                    model=(Path(str(path)).parent/row['ModelPath']).resolve()
                    if not model.is_file():raise ValueError('计划模型不存在 '+str(model))
                    row['ModelPath']=str(model)
                    if row.get('ModelSha256') and sha256_file(model)!=row['ModelSha256']:
                        raise ValueError('计划模型 SHA256 不匹配')
                if row.get('ProtocolPath'):
                    protocol_path=(Path(str(path)).parent/row['ProtocolPath']).resolve()
                    protocol=StudyProtocol.load(protocol_path)
                    if not row.get('ProtocolSha256') or protocol.file_sha256!=row['ProtocolSha256']:
                        raise ValueError('计划协议 SHA256 缺失或不匹配')
                    row['ProtocolPath']=str(protocol_path)
                    if not row.get('StartReferenceRunId'):raise ValueError('E4 计划缺少独立实测起点 RunId')
                    if row['Method']=='ukf_gpr' and not row.get('ModelSha256'):
                        raise ValueError('E4 学习方法必须冻结模型 SHA256')
                    if (row.get('StudyVariant') not in StudyProtocol.METHODS or
                            StudyProtocol.METHODS[row['StudyVariant']]!=row['Method'] or
                            row.get('FeedbackStateSource','posterior')!=protocol.data['control_profile']['feedback_state_source'] or
                            row.get('FullTransition','1')!='1' or row.get('LearningPreset','8')!='8'):
                        raise ValueError('E4 计划的方法、反馈源或学习配置与冻结协议不一致')
                elif row.get('StudyVariant') in StudyProtocol.METHODS:
                    raise ValueError('E4 五方法计划必须包含 ProtocolPath、ProtocolSha256 和独立实测起点身份')
                if row.get('LearningPreset') and not 0<=int(row['LearningPreset'])<=8:raise ValueError('消融预设索引无效')
                if int(row['TrialIndex'])<1:raise ValueError('TrialIndex 必须为正整数')
            self._target_plan,self._target_plan_cursor,self._active_plan_entry=rows,0,None
            self._target_plan_path=str(Path(str(path)).resolve());self._target_plan_sha256=sha256_file(path)
            self._paper_start_evidence=None
            self.ui.targetPlanStatusLabel.text=f'已导入 {len(rows)} 行。点击应用下一目标，检查后单独执行。'
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onNextPlannedTargetButton(self):
        import slicer
        if not self._guard_runtime_mutation('应用计划目标'):return
        if self._target_plan_cursor>=len(self._target_plan):
            self.ui.targetPlanStatusLabel.text='计划已全部应用。';return
        row=self._target_plan[self._target_plan_cursor]
        try:
            if self._target_plan_path and sha256_file(self._target_plan_path)!=self._target_plan_sha256:
                raise ValueError('冻结目标计划文件发生改变；请重新导入')
            protocol=StudyProtocol.load(row['ProtocolPath']) if row.get('ProtocolPath') else None
            if protocol is not None and protocol.file_sha256!=row.get('ProtocolSha256'):
                raise ValueError('冻结目标协议文件发生改变')
            if row.get('ModelSha256') and sha256_file(row['ModelPath'])!=row['ModelSha256']:
                raise ValueError('冻结目标模型发生改变')
        except Exception as exc:
            slicer.util.errorDisplay(str(exc));return
        if row.get('ModelPath') and not self.load_gpr_model(model_path=row['ModelPath']):return
        self._target_plan_cursor+=1
        if row.get('StudyVariant'):self.ui.studyVariantEdit.setText(row['StudyVariant'])
        if row.get('SessionId'):self.ui.experimentSessionEdit.setText(row['SessionId'])
        self.ui.feedbackStateSourceCombo.setCurrentIndex(1 if row.get('FeedbackStateSource')=='measured' else 0)
        if row.get('LearningPreset'):
            self.ui.learningPresetCombo.setCurrentIndex(int(row['LearningPreset']));self.onApplyLearningPresetButton()
        if row.get('FullTransition'):self.ui.p2FullTransitionCheck.setChecked(row['FullTransition']=='1')
        self.ui.experimentTrialSpinBox.setValue(int(row['TrialIndex']))
        self.ui.vector1Edit.setText(' '.join(f'{x:.9g}' for x in row['_pos']))
        self.ui.vector2Edit.setText(' '.join(f'{x:.9g}' for x in row['_dir']))
        # The main feedback entry otherwise prefers a stale target line over
        # these newly applied, frozen plan coordinates.
        self.target_pose_world=None
        self._active_plan_entry=row
        self._paper_start_evidence=None
        if row.get('ProtocolPath'):
            self._study_protocol=protocol
            self._study_protocol.apply(self)
        self.ui.targetPlanStatusLabel.text=f"目标 {row['TargetId']}，方法 {row['Method']}，试次 {row['TrialIndex']}；尚未启动。"

    def onRunPlannedTargetButton(self):
        if not self._guard_runtime_mutation('执行计划目标'):return
        row=self._active_plan_entry
        if row is None:return
        callbacks={'dls':self.onToggleFeedbackControl,'ukf':self.onUkfFeedbackButton,
            'ukf_gpr':self.onUkfGprFeedbackButton,'lqr':self.onLqrFeedbackButton,
            'lqr_gpr':self.onLqrGprFeedbackButton,'open_loop':self.onSendVectorsButton,
            'open_loop_gpr':self.onSendVectorsGprButton,'head_follow':self.onContinuousHeadFollowButton}
        callbacks[row['Method']]()

    def _head_follow_evaluation_pose(self):
        import vtk
        matrix=vtk.vtkMatrix4x4();self.head_motion_transform_node.GetMatrixTransformToWorld(matrix)
        motion=self.vtk_to_numpy(matrix)
        world=[np.asarray(self.convert_point_ras_to_world((motion@np.r_[p,1.])[:3]),float)
               for p in self._head_follow_plan['local_points']]
        direction=world[1]-world[0];direction/=np.linalg.norm(direction)
        return dict(pos=world[0],dir=direction)

    def _head_follow_measured_geometry(self):
        transform=self.calculate_latest_raw_world_to_tip_transform()
        if transform is None:return {}
        pose=self.vtk_to_numpy(transform)@np.linalg.inv(self.vtk_to_numpy(self.base_to_tip_calibration))
        origin=pose[:3,3];direction=-pose[:3,2];direction/=np.linalg.norm(direction)
        hit,_=self._intersect_skull(origin,direction)
        entry=np.asarray(self.convert_point_ras_to_world(hit),float) if hit is not None else np.full(3,np.nan)
        return dict(entry=entry,origin=origin,direction=direction)

    def onExportBudgetPrefixesButton(self):
        import slicer
        if not self._guard_runtime_mutation('导出真实采集前缀'):return
        paths=self._choose_csvs('选择已结束的完整采集会话 导出有效窗口200 400 600前缀')
        if not paths:return
        output=os.path.join(self.experiment_data_dir,'prefixes_'+str(time.time_ns()))
        def done(report):
            self._analysis_status(f"前缀导出完成 {len(report['prefixes'])} 份 不足预算 {len(report['unavailable'])} 项：{output}。各预算使用独立角色清单。")
        self._start_analysis_job('导出真实采集前缀',lambda:export_budget_prefixes(paths,output),done)

    def onReplayMemoryButton(self):
        if not self._guard_runtime_mutation('核验完整60维记忆回放'):return
        paths=self._choose_csvs('选择待核验的原始事件会话')
        if not paths:return
        output=os.path.join(self.experiment_data_dir,'memory_replay_'+str(time.time_ns())+'.json')
        def done(report):
            atomic_json(output,report)
            self._analysis_status(f"完整60维回放 {'通过' if report['passed'] else '未通过'} 最大差 {report['max_abs_error']:.3g}：{output}")
        self._start_analysis_job('核验完整60维记忆回放',lambda:replay_memory(paths),done)

    def onRunP2ScanButton(self):
        import qt,slicer
        if not self._guard_runtime_mutation('P2机制及尺度批量FIT'):return
        try:
            paths=self._role_paths('FIT',self.gpr_selected_training_files)
            if not paths:paths=self._choose_csvs('选择仅用于 FIT 的会话')
            if not paths:return
            plan=qt.QFileDialog.getOpenFileName(None,'选择已冻结的P2扫描计划CSV',os.path.join(self.module_dir,'templates'),'CSV (*.csv)')
            if not plan:return
            output=os.path.join(self.experiment_data_dir,'p2_scan_'+str(time.time_ns()))
            self._start_analysis_job('P2机制及尺度批量FIT',lambda:run_model_scan(paths,str(plan),output),
                lambda report:self._analysis_status(f"批量 FIT 完成 {len(report['completed'])} 个模型：{output}。按同一模型族单独执行 SEL 再 CAL 和 TEST。当前在线模型未切换。"))
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onExportStudyTemplatesButton(self):
        import qt,slicer,shutil
        if not self._guard_runtime_mutation('导出实验模板'):return
        destination=qt.QFileDialog.getExistingDirectory(None,'选择模板输出目录',self.experiment_data_dir)
        if not destination:return
        try:
            # The packaged module used to ship without a templates directory, so the
            # button reported success while copying nothing.  Fail loudly instead.
            source_dir=Path(self.module_dir)/'templates'
            sources=[item for item in source_dir.glob('*') if item.is_file()] if source_dir.is_dir() else []
            if not sources:
                raise RuntimeError('模板目录为空或不存在：'+str(source_dir)+
                    '。请把 templates/ 放在 module1.py 所在目录，或使用工作区 output/v11_offline/templates/。')
            out=Path(str(destination))/('study_templates_'+str(time.time_ns()));out.mkdir()
            for source in sources:shutil.copyfile(source,out/source.name)
            self._analysis_status(f'实验模板已导出（{len(sources)} 个文件）：'+str(out))
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onLoadTaskReferenceButton(self):
        import qt,slicer
        if not self._guard_runtime_mutation('导入独立入点与方向测量'):return
        path=qt.QFileDialog.getOpenFileName(None,'独立World入点与导向轴测量CSV',self.experiment_data_dir,'CSV (*.csv)')
        if not path:return
        try:
            reference=TaskReference(str(path),float(self.ui.externalReferenceToleranceSpin.value))
            self._task_reference_path=str(path)
            self.ui.taskReferenceStatusLabel.text=f'已选独立任务参考 共{len(reference.rows)}行 {path}'
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onAnalyzeEndpointsButton(self):
        import slicer
        if not self._guard_runtime_mutation('合并独立终点测量'):return
        if not self._task_reference_path:
            slicer.util.warningDisplay('先点击导入独立入点与方向测量 选择实际测量CSV');return
        journal=os.path.join(self.experiment_data_dir,'attempt_events_v2.jsonl')
        output=os.path.join(self.experiment_data_dir,'independent_endpoints_'+str(time.time_ns()))
        tolerance=float(self.ui.externalReferenceToleranceSpin.value)
        pos,angle=float(self.control_tolerance_pos),float(self.control_tolerance_ang)
        self._start_analysis_job('合并独立终点测量',lambda:endpoint_report(journal,self._task_reference_path,output,pos,angle,tolerance),
            lambda report:self._analysis_status('全部目标尝试及独立测量已合并 失败和缺测保留：'+output))

    def onLoadPhysicalStopButton(self):
        import qt,slicer
        validate_physical_stops=_ui_module('module1_study').validate_physical_stops
        if not self._guard_runtime_mutation('导入独立停机测量'):return
        path=qt.QFileDialog.getOpenFileName(None,'选择独立测得的故障与实际停机时刻CSV',self.experiment_data_dir,'CSV (*.csv)')
        if not path:return
        try:
            validate_physical_stops(str(path));self._physical_stop_path=str(path)
            self._analysis_status('独立停机测量已选择：'+str(path))
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onAnalyzeHeadFollowButton(self):
        if not self._guard_runtime_mutation('统计动态跟随'):return
        paths=self._choose_csvs('选择head_follow_samples CSV 可多选')
        if not paths:return
        output=os.path.join(self.experiment_data_dir,'dynamic_'+str(time.time_ns()))
        reference=self._task_reference_path
        physical=self._physical_stop_path
        journal=os.path.join(self.experiment_data_dir,'attempt_events_v2.jsonl')
        if not os.path.isfile(journal):journal=None
        self._start_analysis_job('统计动态跟随',lambda:dynamic_report(paths,output,reference,journal_path=journal,physical_stop_path=physical),
            lambda report:self._analysis_status(f"动态跟随统计完成 {len(report['runs'])} 个运行：{output}。"+('已采用独立任务参考。' if reference else '当前仅有NDI闭环诊断数值。')))

    def onRecordHeldoutPoseButton(self):
        import slicer
        if not self._guard_runtime_mutation('采集独立验证位姿'):return
        if not self.base_to_tip_is_calibrated or not self.is_calibrated or not self._latest_ndi_frame_is_fresh():
            slicer.util.warningDisplay('需完成X和Y标定并有新鲜工具位姿');return
        q=np.asarray(self.current_axis_state,float).copy();signature=self._gpr_calibration_signature()
        fitted=[r.get('state_cmd',[]) for r in self.calibration_metadata.get('sample_source',[]) if r.get('role')=='fit']
        if any(np.asarray(f).shape==(4,) and np.linalg.norm(q-np.asarray(f,float))<1e-6 for f in fitted):
            slicer.util.warningDisplay('当前四轴状态已用于拟合 请移动到不同的验证位姿');return
        def finished(matrix):
            if matrix is None:
                self._analysis_status('验证位姿采集失败 有效新鲜帧不足');return
            if signature!=self._gpr_calibration_signature():
                self._analysis_status('采集期间标定发生变化 本次不采用');return
            self._heldout_poses.append(dict(state_cmd=q.tolist(),A=self.vtk_to_numpy(matrix).tolist(),
                capture_end_mono=time.monotonic(),calibration_version=signature,role='heldout_only'))
            self._analysis_status('已记录独立验证位姿 共'+str(len(self._heldout_poses))+'个 未加入拟合')
        self._collect_pose_async(finished,samples=20,interval_ms=20)



    def _on_gate_changed(self, state):
        self.gpr_gate_enabled = bool(state)
        self._analysis_status('门控补偿：' + ('开启' if self.gpr_gate_enabled else '关闭'))

    def onToolReuseCheckButton(self):
        if getattr(self,'_fixed_tool_reference',None):
            self.ui.toolReuseStatusLabel.text='用户固定旧 X，跳过工具复用检查'
            return
        if not self._guard_runtime_mutation('核验工具标定复用'):return
        try:
            import os
            import numpy as np
            module1_experiments=_ui_module('module1_experiments')
            current = getattr(self, 'base_to_tip_calibration', None)
            if current is None:
                self.ui.toolReuseStatusLabel.text = 'no calibration'
                return
            if hasattr(current, 'GetElement'):
                current = np.asarray([[current.GetElement(r, c) for c in range(4)] for r in range(4)], dtype=float)
            model_path = getattr(self, 'gpr_model_file', None)
            if not model_path or not os.path.isfile(model_path):
                raise ValueError('先加载实际使用的模型工件，才能核验其工具标定记录')
            dz_value=float(getattr(getattr(self,'ukf',None),'dz_val',float('nan')))
            if not np.isfinite(dz_value) or dz_value<=0:raise ValueError('当前已标定 dz 无效')
            result = module1_experiments.check_tool_reuse(current, str(model_path) + '.tool_calibration.json', dz_mm=dz_value)
            self.ui.toolReuseStatusLabel.text = result['summary']
        except Exception as exc:
            self.ui.toolReuseStatusLabel.text = 'ERR ' + str(exc)

    def onHysteresisReportButton(self):
        if not self._guard_runtime_mutation('迟滞辨识报告'):
            return
        paths = self._choose_csvs('选择含换向事件的原始事件会话')
        if not paths:
            return
        output = os.path.join(self.experiment_data_dir, 'hysteresis_report_' + str(time.time_ns()) + '.json')

        def done(report):
            lines = []
            for ax, entry in report['axes'].items():
                if entry['play_mm'] is None:
                    lines.append(f"{ax}: 无换向事件")
                else:
                    lines.append(f"{ax}: {entry['play_mm']:.4f} mm [{entry['ci_low']:.4f}, {entry['ci_high']:.4f}] n={entry['n']}")
            self.ui.hysteresisStatusLabel.text = '；'.join(lines)
            self._analysis_status('迟滞辨识完成 -> ' + output)

        module1_experiments=_ui_module('module1_experiments')
        self._start_analysis_job('迟滞辨识报告',
                                 lambda: module1_experiments.hysteresis_report(paths[0], output),
                                 done)

    def onExportHeldoutPoseButton(self):
        import slicer
        if not self._guard_runtime_mutation('评价独立验证位姿'):return
        try:
            X=self.vtk_to_numpy(self.base_to_tip_calibration);Y=self.vtk_to_numpy(self.world_to_base_matrix)
            fitted=[r['state_cmd'] for r in self.calibration_metadata.get('sample_source',[]) if r.get('role')=='fit']
            report=heldout_pose_report(self._heldout_poses,X,Y,float(self.ukf.dz_val),fitted)
            report['evaluated_calibration_version']=self._gpr_calibration_signature()
            output=os.path.join(self.experiment_data_dir,'heldout_pose_'+str(time.time_ns())+'.json')
            atomic_json(output,report)
            self._analysis_status('验证集平移与旋转闭合误差已导出：'+output)
        except Exception as exc:slicer.util.errorDisplay(str(exc))

    def onClearHeldoutPoseButton(self):
        if not self._guard_runtime_mutation('清空内存验证位姿'):return
        self._heldout_poses=[];self._analysis_status('内存验证位姿已清空 已导出的文件保留')

    def onExportCostPrefixesButton(self):
        import qt
        if not self._guard_runtime_mutation('导出等命令等时间预算'):return
        paths=self._choose_csvs('选择已结束的完整采集会话')
        if not paths:return
        plan=qt.QFileDialog.getOpenFileName(None,'选择预先冻结的commands wall_s预算计划',os.path.join(self.module_dir,'templates'),'CSV (*.csv)')
        if not plan:return
        output=os.path.join(self.experiment_data_dir,'cost_prefixes_'+str(time.time_ns()))
        self._start_analysis_job('导出等命令等时间预算',lambda:export_cost_prefixes(paths,str(plan),output),
            lambda report:self._analysis_status('等命令等时间预算已导出 在途命令计入成本 不足与不适合FIT的会话保留：'+output))
