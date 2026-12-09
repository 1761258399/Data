"""Reproducible study tools. No Slicer imports, device access or invented measurements."""
import csv
import importlib
import json
import math
from pathlib import Path
import re
import time
import numpy as np
if __package__:
    from .module1_learning import EventLearning, PhysicalEventMemory, p2_causal_features
    from .module1_experiments import atomic_json, sha256_file, fit_bundle, save_new_model, condition_key
else:
    from module1_learning import EventLearning, PhysicalEventMemory, p2_causal_features
    from module1_experiments import atomic_json, sha256_file, fit_bundle, save_new_model, condition_key


def _study_module(name):
    return importlib.import_module('.'+name,__package__) if __package__ else importlib.import_module(name)


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as stream:
        reader=csv.DictReader(stream)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path, rows, fields=None):
    path=Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    rows=list(rows)
    if fields is None: fields=list(rows[0]) if rows else []
    with path.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader();writer.writerows(rows)
    return str(path)


def release_sources(directory):
    root=Path(directory)
    files=(sorted(root.glob('module1*.py'))
           +sorted((root/'module1Lib').glob('*.py'))
           +sorted((root/'Resources'/'UI').glob('*.ui')))
    return {str(p.relative_to(root)):sha256_file(p) for p in files}


def _model_calibration_matches(widget):
    """Bind a model to the tool transform only; world placement may change."""
    if getattr(widget, '_fixed_tool_reference', None):
        override = widget._fixed_tool_compatibility_override()
        return bool(override and widget.is_calibrated
                    and getattr(widget, '_base_frame_calibrated_this_start', False))
    tool_version = str(getattr(widget, 'gpr_training_tool_calibration_version', '') or '')
    if tool_version:
        return tool_version == widget._gpr_tool_signature()
    return widget.gpr_training_calibration_version == widget._gpr_calibration_signature()


def validate_reference_model(widget, require_ref=False):
    """Same compatibility gates for P1 and control, without GUI side effects."""
    if not widget.is_gpr_trained or widget.gpr_model is None or widget.gpr_scaler is None:
        raise ValueError('需要已加载的兼容残差模型')
    if getattr(widget, 'gpr_axis_strength_requires_calibration', False):
        raise ValueError('轴别强度改变后需独立CAL；当前模型仅用于离线点预测，暂不用于在线补偿或主动采集')
    import os
    if (os.path.realpath(widget.gpr_model_file)!=getattr(widget,'_loaded_model_path',None)
            or sha256_file(widget.gpr_model_file)!=getattr(widget,'_loaded_model_sha256',None)):
        raise ValueError('模型文件已变化或不可读，请重新加载')
    width={8:16,9:32,10:60}.get(int(widget.gpr_model_format_version),-1)
    if int(getattr(widget.gpr_scaler,'n_features_in_',-1))!=width:
        raise ValueError('残差模型特征维度不匹配')
    if (not widget.base_to_tip_is_calibrated or
            not _model_calibration_matches(widget)):
        raise ValueError('模型与当前标定不匹配')
    live=(widget.gpr_speed_setting,widget.gpr_acceleration_setting,widget.gpr_load_condition)
    if condition_key(widget.gpr_training_condition_signature)!=condition_key(live):
        raise ValueError('模型与当前速度 加速度或负载不匹配')
    if widget.gpr_model_measurement_policy!=widget.gpr_measurement_policy:
        raise ValueError('模型与当前测量口径不匹配')
    result = dict(sha256=widget._loaded_model_sha256, feature_version=int(widget.gpr_model_format_version),
                condition_signature=list(live),measurement_policy=widget.gpr_measurement_policy,
                calibration_version=widget._gpr_calibration_signature())
    if getattr(widget, '_fixed_tool_reference', None):
        result['calibration_override'] = dict(widget._fixed_tool_compatibility_override(),
            acceptance='operator_override_not_compatibility_validation',
            model_calibration_version=str(widget.gpr_training_calibration_version),
            model_tool_calibration_version=str(getattr(widget,'gpr_training_tool_calibration_version','') or ''))
    if require_ref:
        import joblib
        digest=widget._loaded_model_sha256
        cached=getattr(widget,'_paper_ref_provenance_cache',None)
        if cached is None or cached[0]!=digest:
            bundle=joblib.load(widget.gpr_model_file)
            cached=(digest,bundle)
            widget._paper_ref_provenance_cache=cached
        validate_reference_provenance(cached[1],getattr(widget,'_session_registry',None))
        result['reference_role']='REF'
        result['reference_sessions']=list(cached[1]['reference_sessions'])
        result['reference_shared_observed_cost_s']=float(cached[1]['reference_shared_observed_cost_s'])
        result['reference_collection_boundary_span_s']=float(cached[1]['reference_collection_boundary_span_s'])
        result['reference_fit_wall_s']=float(cached[1]['reference_fit_wall_s'])
        result['model_path']=str(Path(widget.gpr_model_file).resolve())
        result['reference_sources']=[dict(source) for source in cached[1]['reference_sources']]
    return result


def validate_reference_provenance(bundle, registry):
    """A P1 query model is a frozen REF artifact, separate from every formal role."""
    if registry is None:
        raise ValueError('P1 requires a REF/FIT/SEL/CAL/TEST session manifest')
    registry.verify_unchanged()
    if bundle.get('reference_role')!='REF' or bundle.get('reference_frozen') is not True:
        raise ValueError('P1 requires a separately trained and frozen REF model')
    references=[e for e in registry.entries if e['role']=='REF']
    formal=[e for e in registry.entries if e['role']!='REF']
    sources=bundle.get('reference_sources') or []
    sessions=set(map(str,bundle.get('reference_sessions',[])))
    if (not references or not sources or not sessions or
            sessions!=set(map(str,bundle.get('source_sessions',[])))):
        raise ValueError('REF source identities are missing or inconsistent')
    allowed={(e['session_id'],e['sha256']) for e in references}
    actual={(str(e.get('session_id','')),str(e.get('sha256',''))) for e in sources}
    if not actual.issubset(allowed) or sessions!={s[0] for s in actual}:
        raise ValueError('REF artifact does not belong to the loaded session manifest')
    training_hashes={str(e.get('sha256','')) for e in bundle.get('training_sources',[])}
    if training_hashes!={e['sha256'] for e in sources}:
        raise ValueError('REF metadata and actual training source hashes differ')
    if (sessions.intersection(str(e['session_id']) for e in formal) or
            {e['sha256'] for e in sources}.intersection(e['sha256'] for e in formal)):
        raise ValueError('REF sources overlap formal FIT/SEL/CAL/TEST sources')
    for field in ('std_calibration_sessions','selection_sessions'):
        if bundle.get(field):raise ValueError('REF artifact must not use formal CAL or SEL sessions')
    costs=np.asarray([bundle.get(k,float('nan')) for k in ('reference_collection_boundary_span_s',
        'reference_fit_wall_s','reference_shared_observed_cost_s')],float)
    if (not np.isfinite(costs).all() or np.any(costs<0) or abs(costs[0]+costs[1]-costs[2])>1e-6):
        raise ValueError('REF artifact must retain measured collection and fit costs')
    estimators=getattr(bundle.get('model'),'estimators_',[])
    if (len(estimators)!=4 or any(not hasattr(e,'X_train_') for e in estimators) or
            any(len(e.X_train_)>800 for e in estimators)):
        raise ValueError('P1 requires four exact GP estimators with at most 800 REF samples per axis')
    return dict(role='REF',sessions=sorted(sessions),sources=sources)


def fit_reference_bundle(registry, family='gpr', max_samples=500, optimize=True, n_restarts=0, options=None):
    if registry is None:raise ValueError('Load a session manifest containing REF sources first')
    registry.verify_unchanged()
    if not 5<=int(max_samples)<=800:raise ValueError('REF exact GP budget must be between 5 and 800')
    if family not in ('gpr','physical_memory_gpr','memory_gpr'):
        raise ValueError('REF acquisition requires an exact GP predictive variance')
    paths=registry.paths('REF')
    if not paths:raise ValueError('The session manifest has no REF sources')
    bundle=fit_bundle(paths,family,max_samples,optimize,n_restarts,options)
    sources=[dict(e) for e in registry.entries if e['role']=='REF']
    collection=[]
    for path in paths:
        rows,_=read_csv(path)
        stamps=np.asarray([r.get('BoundaryRecordMonoTime','nan') for r in rows],float)
        if not len(stamps) or not np.isfinite(stamps).all() or np.any(np.diff(stamps)<0):
            raise ValueError('REF collection costs require actual monotonic boundary timestamps')
        collection.append(dict(path=str(Path(path).resolve()),sha256=sha256_file(path),
            first_boundary_mono=float(stamps[0]),last_boundary_mono=float(stamps[-1]),
            observed_collection_wall_s=float(stamps[-1]-stamps[0]),recorded_boundaries=len(rows)))
    collection_s=sum(r['observed_collection_wall_s'] for r in collection)
    fit_s=float((bundle.get('training_environment') or {}).get('fit_wall_seconds',float('nan')))
    if not np.isfinite(fit_s) or fit_s<0:raise ValueError('REF artifact must retain measured fit wall time')
    bundle.update(reference_role='REF',reference_frozen=True,reference_sources=sources,
        reference_sessions=list(bundle['source_sessions']),
        reference_collection_cost_evidence=collection,reference_collection_boundary_span_s=collection_s,
        reference_fit_wall_s=fit_s,reference_shared_observed_cost_s=collection_s+fit_s,
        reference_cost_accounting='all_REF_collection_and_fitting_are_shared_acquisition_cost',
        reference_frozen_wall_time=time.time())
    validate_reference_provenance(bundle,registry)
    return bundle


def export_budget_prefixes(paths, output_directory, budgets=(200,400,600)):
    """Earliest actual CSV prefix with exactly N FIT windows, including all prior costs.

    Future invalid rows can remove guard-neighbour windows. Compute the full
    prefix count curve, rather than select N rows from the completed trajectory.
    """
    out=Path(output_directory);out.mkdir(parents=True,exist_ok=True)
    report=dict(schema_version=1, definition='earliest_chronological_prefix_with_N_eligible_FIT_windows',
                prefixes=[],unavailable=[])
    for path in paths:
        source_hash=sha256_file(path);rows,fields=read_csv(path)
        api=EventLearning(10);_,meta=api._build_gpr_samples_from_csvs([path])
        flow=meta['sample_flow'][0];n=len(rows)
        invalid=np.asarray(flow['invalid_boundary_indices'],int)
        changes=np.zeros(n+2,int);g=api.gpr_ndi_edge_guard_boundaries
        for k in flow['intrinsic_fit_indices']:
            lower,upper=k-2-g,k+1+g
            bad=invalid[(invalid>=lower)&(invalid<=upper)]
            first_bad=int(bad.min()) if len(bad) else n+1
            start=k+2;stop=first_bad+1
            if stop>start:
                changes[start]+=1
                if stop<=n:changes[stop]-=1
        counts=np.cumsum(changes)[:n+1]
        for budget in sorted(set(map(int,budgets))):
            if budget<1:raise ValueError('Budget must be positive')
            choices=np.flatnonzero(counts==budget)
            if not len(choices):
                report['unavailable'].append(dict(source=str(path),budget=budget,max_prefix_count=int(counts.max())))
                continue
            cut=int(choices[0]);target=out/f'budget_{budget}'/Path(path).name
            write_csv(target,rows[:cut],fields)
            check,cm=api._build_gpr_samples_from_csvs([target])
            if len(check)!=budget:raise AssertionError('Prefix replay count disagrees with count curve')
            start=float(rows[0]['BoundaryRecordMonoTime']);end=float(rows[cut-1]['BoundaryRecordMonoTime'])
            item=dict(source=str(Path(path).resolve()),source_sha256=source_hash,
                path=str(target.resolve()),sha256=sha256_file(target),session_id=meta['session_ids'][0],
                budget=budget,eligible_fit_windows=len(check),boundaries=cut,commands_recorded=cut-1,
                wall_budget_s=end-start,last_boundary=cut-1,
                invalid_boundaries=sum(int(r['MeasurementValid'])==0 for r in rows[:cut]),
                memory_version='replayed_v2',sample_flow=cm['sample_flow'])
            atomic_json(str(target)+'.prefix.json',item);report['prefixes'].append(item)
        if sha256_file(path)!=source_hash:raise ValueError('Source changed during prefix export')
    atomic_json(out/'prefix_report.json',report)
    return report


def replay_memory(paths):
    """Rebuild a second online-style state machine and compare all 60 entries."""
    report=dict(schema_version=1, sessions=[], max_abs_error=0.,hardware_tested=False)
    for path in paths:
        rows,_=read_csv(path)
        samples,meta=EventLearning(10)._build_gpr_samples_from_csvs([path],purpose='evaluation')
        expected={s['sample_k']:np.asarray(s['features']) for s in samples}
        memory=PhysicalEventMemory();history=[];commands=[];worst=0.;checked=0
        segment=None;previous=None
        for k,row in enumerate(rows):
            now=float(row['BoundaryRecordMonoTime']);q=np.asarray([row[f'Act_q{a}'] for a in range(1,5)],float)
            qc=np.asarray([row[a] for a in ('X1','Y1','X2','Y2')],float)
            seg=int(row.get('SegmentId',0) or 0)
            valid=int(row['MeasurementValid'])==1 and np.isfinite(q).all() and np.isfinite(qc).all() and row.get('EventRole','sweep')=='sweep'
            continuous=bool(valid and previous is not None and segment==seg and np.isfinite(previous['qc']).all() and previous['role']=='sweep')
            if continuous:
                u=qc-previous['qc'];memory.commit(u,float(row['CommandSendMonoTime']),float(row['CommandDoneMonoTime']),now)
                commands.insert(0,u)
            else:
                memory.reset(now);history=[];commands=[]
            if not valid:history=[];commands=[]
            if valid:history.insert(0,q)
            if k in expected:
                nxt=rows[k+1];nqc=np.asarray([nxt[a] for a in ('X1','Y1','X2','Y2')],float)
                query=float(nxt.get('P2FeatureQueryMonoTime') or nxt['CommandSendMonoTime'])
                x=p2_causal_features(history[:3],commands[:2],qc,nqc-qc,memory,query,
                    float(nxt.get('PlannedSettleMs') or 1000)/1000.,float(row['SpeedSetting']),float(row['AccelerationSetting']))
                worst=max(worst,float(np.max(np.abs(x-expected[k]))));checked+=1
            segment=seg;previous=dict(qc=qc,valid=valid,role=row.get('EventRole','sweep'))
        report['max_abs_error']=max(report['max_abs_error'],worst)
        report['sessions'].append(dict(path=str(path),checked=checked,max_abs_error=worst))
    report['passed']=all(s['checked']>0 for s in report['sessions']) and report['max_abs_error']<=1e-10
    return report


def export_cost_prefixes(paths,plan_path,output_directory):
    """Frozen recorded-command or wall-time budgets, retaining an unfinished cost.

    The CSV contains only actual boundaries observed by the cutoff. A command
    sent before a wall cutoff but ending later is charged and is not relabelled
    as a completed learning event.
    """
    plan,fields=read_csv(plan_path)
    if not plan or not {'Kind','Value'}.issubset(fields):raise ValueError('Budget plan requires Kind,Value')
    for r in plan:
        if r['Kind'] not in ('commands','wall_s') or not np.isfinite(float(r['Value'])) or float(r['Value'])<=0:
            raise ValueError('Budget must be positive commands or wall_s')
        if r['Kind']=='commands' and not float(r['Value']).is_integer():raise ValueError('Command budget must be an integer')
    out=Path(output_directory);out.mkdir(parents=True,exist_ok=False)
    report=dict(plan=plan,plan_sha256=sha256_file(plan_path),prefixes=[],
        cost_semantics='recorded_command_requests_not_independently_verified_physical_writes')
    for path in paths:
        rows,headers=read_csv(path);digest=sha256_file(path)
        _,meta=EventLearning(10)._build_gpr_samples_from_csvs([path])
        t0=float(rows[0]['BoundaryRecordMonoTime'])
        for spec in plan:
            kind,value=spec['Kind'],float(spec['Value'])
            if kind=='commands':
                cut=min(len(rows),int(value)+1);charged=min(len(rows)-1,int(value));inflight=0
                available=len(rows)-1>=int(value);wall=float(rows[cut-1]['BoundaryRecordMonoTime'])-t0
            else:
                cutoff=t0+value
                cut=sum(float(r['BoundaryRecordMonoTime'])<=cutoff for r in rows)
                charged=sum(np.isfinite(float(r['CommandSendMonoTime'])) and float(r['CommandSendMonoTime'])<=cutoff for r in rows[1:])
                inflight=max(charged-(cut-1),0);available=float(rows[-1]['BoundaryRecordMonoTime'])>=cutoff;wall=value
            target=out/(kind+'_'+format(value,'g'))/Path(path).name
            write_csv(target,rows[:cut],headers)
            if cut>=4:
                samples,flow=EventLearning(10)._build_gpr_samples_from_csvs([target])
                features=np.asarray([s['features'] for s in samples]);reversal=(np.sum(features[:,28:32]>.5,axis=0).astype(int).tolist() if len(features) else [0]*4)
            else:samples=[];flow={};reversal=[0]*4
            item=dict(source=str(path),source_sha256=digest,path=str(target),session_id=meta['session_ids'][0],
                kind=kind,assigned_budget=value,covered_assigned_budget=available,recorded_boundaries=cut,
                command_requests_charged=charged,inflight_at_wall_cutoff=inflight,wall_budget_charged_s=wall,
                eligible_fit_windows=len(samples),reversals=reversal,
                fit_coverage_ready=bool(len(samples)>=5 and min(reversal)>=5),sample_flow=flow.get('sample_flow',[]))
            atomic_json(str(target)+'.cost.json',item);report['prefixes'].append(item)
        if sha256_file(path)!=digest:raise ValueError('Cost source changed during export')
    atomic_json(out/'cost_budget_report.json',report);return report


def run_model_scan(fit_paths, plan_path, output_directory):
    """FIT only. A frozen CSV plan owns all masks, radii, time constants and seeds."""
    rows,fields=read_csv(plan_path)
    required={'Name','Family','Ablation','RadiusSmallMm','RadiusLargeMm','RelaxationS',
              'MaxSamples','Restarts','Seed','Optimize'}
    if not rows or not required.issubset(fields):raise ValueError('Scan plan columns are incomplete')
    out=Path(output_directory);out.mkdir(parents=True,exist_ok=False)
    names=[r['Name'] for r in rows]
    if len(set(names))!=len(names) or any(not re.fullmatch(r'[A-Za-z0-9_-]+',n) for n in names):
        raise ValueError('Scan model names must be unique ASCII letters numbers underscores or hyphens')
    report=dict(plan_sha256=sha256_file(plan_path),fit_sources={str(p):sha256_file(p) for p in fit_paths},
                plan=rows,completed=[],status='running')
    atomic_json(out/'scan_report.json',report)
    for row in rows:
        options=dict(p2_ablation=row['Ablation'],p2_play_radii_mm=[float(row['RadiusSmallMm']),float(row['RadiusLargeMm'])],
                     p2_relaxation_s=float(row['RelaxationS']),gpr_training_seed=int(row['Seed']))
        if min(options['p2_play_radii_mm'])<=0 or options['p2_relaxation_s']<=0:raise ValueError('Invalid scan scales')
        if row['Optimize'] not in ('0','1'):raise ValueError('Optimize must be 0 or 1')
        try:
            bundle=fit_bundle(fit_paths,row['Family'],int(row['MaxSamples']),row['Optimize']=='1',int(row['Restarts']),options)
            bundle['frozen_scan_plan_sha256']=report['plan_sha256'];bundle['study_variant']=row['Name']
            target=out/(row['Name']+'.pkl');save_new_model(target,bundle)
            report['completed'].append(dict(name=row['Name'],path=str(target),sha256=sha256_file(target)))
            atomic_json(out/'scan_report.json',report)
        except Exception as exc:
            report.update(status='failed',failed_name=row['Name'],reason=str(exc));atomic_json(out/'scan_report.json',report)
            raise
    if sha256_file(plan_path)!=report['plan_sha256'] or any(sha256_file(p)!=h for p,h in report['fit_sources'].items()):
        raise ValueError('Scan plan or FIT sources changed during batch')
    report['status']='complete';atomic_json(out/'scan_report.json',report)
    return report


TASK_REFERENCE_FIELDS=['RunId','HostMonoTime','Endpoint','EntryX','EntryY','EntryZ','DirX','DirY','DirZ',
    'ReferenceSystem','ReferenceFrame','PositionUncertaintyMm','AngleUncertaintyDeg',
    'IndependentReference','ClockDomain','ClockSyncValid']


class TaskReference:
    def __init__(self,path,tolerance_s=.02):
        self.rows,fields=read_csv(path);self.used=set();self.tolerance=float(tolerance_s)
        if not set(TASK_REFERENCE_FIELDS).issubset(fields) or not 0<self.tolerance<=1:
            raise ValueError('独立入点和方向参考字段或同步容差无效')
        seen=set()
        for r in self.rows:
            if (r['IndependentReference']!='1' or r['ClockSyncValid']!='1' or
                    r['ClockDomain']!='host_monotonic' or r['ReferenceFrame']!='World' or not r['ReferenceSystem'].strip()):
                raise ValueError('独立测量必须声明 World 坐标 独立来源和有效主机时钟同步')
            values=np.asarray([r[k] for k in ('HostMonoTime','EntryX','EntryY','EntryZ','DirX','DirY','DirZ',
                                            'PositionUncertaintyMm','AngleUncertaintyDeg')],float)
            key=(r['RunId'],float(r['HostMonoTime']))
            if not r['RunId'] or key in seen or not np.isfinite(values).all() or min(values[-2:])<0 or np.linalg.norm(values[4:7])<1e-9:
                raise ValueError('独立测量需有限数值 非零方向 唯一 RunId 时间及非负测量不确定度')
            if r['Endpoint'] not in ('0','1'):raise ValueError('Endpoint must be 0 or 1')
            seen.add(key)
        self.path=str(path)

    def match(self,run,when,endpoint=False):
        if not np.isfinite(when):return None
        options=[(abs(float(r['HostMonoTime'])-when),i,r) for i,r in enumerate(self.rows)
                 if i not in self.used and r['RunId']==run and (not endpoint or r['Endpoint']=='1')]
        if not options:return None
        dt,i,r=min(options,key=lambda x:(x[0],x[1]))
        if dt>self.tolerance:return None
        self.used.add(i)
        return dict(entry=np.asarray([r[k] for k in ('EntryX','EntryY','EntryZ')],float),
            direction=np.asarray([r[k] for k in ('DirX','DirY','DirZ')],float),dt=dt,
            position_uncertainty_mm=float(r['PositionUncertaintyMm']),angle_uncertainty_deg=float(r['AngleUncertaintyDeg']),
            reference_system=r['ReferenceSystem'])


def task_errors(entry,direction,target,target_direction):
    a,b=np.asarray(direction,float),np.asarray(target_direction,float)
    angle=math.degrees(math.acos(np.clip(abs(float(np.dot(a,b)))/(np.linalg.norm(a)*np.linalg.norm(b)),0.,1.)))
    return float(np.linalg.norm(np.asarray(entry,float)-np.asarray(target,float))),angle


def read_journal(path):
    rows=[];malformed=[]
    with open(path,encoding='utf-8') as stream:
        for n,line in enumerate(stream,1):
            try:rows.append(json.loads(line))
            except ValueError:malformed.append(n)
    return rows,malformed


def endpoint_report(journal_path,reference_path,output_directory,position_tolerance=1.,angle_tolerance=1.,sync_tolerance=.02):
    """Use every target attempt as denominator. Never convert missing truth to zero."""
    journal,malformed=read_journal(journal_path);starts={};ends={};windows={};counts={};written={};completed_commands={}
    for r in journal:
        run=r.get('RunId','')
        if r.get('Event')=='attempt_start':
            if run in starts:raise ValueError('Duplicate attempt_start')
            starts[run]=r
        elif r.get('Event')=='attempt_end':ends[run]=r
        elif r.get('Event')=='FinalMeasurement':windows[run]=r
        elif r.get('Event')=='Command' and str(r.get('payload','')).upper().startswith('GOTO '):
            counts.setdefault(run,set()).add(r['command_id'])
        elif r.get('Event')=='WriteResult' and r.get('state')=='written':
            written.setdefault(run,set()).add(r['command_id'])
        elif r.get('Event')=='Done' and r.get('accepted',True):
            completed_commands.setdefault(run,set()).add(r.get('command_id'))
    reference=TaskReference(reference_path,sync_tolerance);records=[];groups={}
    for run,start in starts.items():
        target=start.get('Target')
        if not target or start.get('AttemptKind') not in ('feedback','motion'):continue
        if start.get('ControlTask')=='continuous_head_follow':continue
        context=start.get('Context') or {};end=ends.get(run,{})
        final=windows.get(run) or end
        when=final.get('FinalSamplingEndMonoTime') or final.get('HostMonoTime',float('nan'))
        match=reference.match(run,float(when),endpoint=True)
        group=str(context.get('study_variant') or start.get('Group','unknown'))
        position=angle=None
        if match:position,angle=task_errors(match['entry'],match['direction'],target['pos'],target['dir'])
        valid=bool(end.get('DataValidity',False))
        completed=end.get('CompletionStatus') in ('complete','success','brake','braked','converged')
        success=bool(valid and completed and match and position<=position_tolerance and angle<=angle_tolerance)
        row=dict(RunId=run,Group=group,TargetId=context.get('target_id','manual'),Session=context.get('experiment_session',''),
            Trial=context.get('trial_index',''),Attempted=1,CompletionStatus=end.get('CompletionStatus','missing_end'),
            DataValidity=int(valid),IndependentMatched=int(match is not None),IndependentSuccess=int(success),
            PositionError_mm=position,AxisAngleError_deg=angle,
            SyncError_s=match['dt'] if match else None,
            PositionUncertainty_mm=match['position_uncertainty_mm'] if match else None,
            AngleUncertainty_deg=match['angle_uncertainty_deg'] if match else None,
            Duration_s=max(0.,float(end['HostMonoTime'])-float(start['HostMonoTime'])) if end else None,
            AcceptedControlCommands=len(counts.get(run,set())),
            WrittenControlCommands=len(counts.get(run,set()) & written.get(run,set())),
            CompletedControlCommands=len(counts.get(run,set()) & completed_commands.get(run,set())),
            FailureReason=end.get('FailureReason','missing_end' if not end else ''))
        records.append(row);groups.setdefault(group,[]).append(row)
    report=dict(schema_version=1,groups={},malformed_journal_lines=malformed,unmatched_reference_rows=len(reference.rows)-len(reference.used),
        position_tolerance_mm=position_tolerance,axis_tolerance_deg=angle_tolerance,sync_tolerance_s=sync_tolerance,
        source_hashes={str(journal_path):sha256_file(journal_path),str(reference_path):sha256_file(reference_path)})
    for name,rows in groups.items():
        measured=[r for r in rows if r['IndependentMatched']];errors=np.asarray([r['PositionError_mm'] for r in measured])
        angles=np.asarray([r['AxisAngleError_deg'] for r in measured])
        report['groups'][name]=dict(attempts=len(rows),independent_matched=len(measured),missing_independent=len(rows)-len(measured),
            successes=sum(r['IndependentSuccess'] for r in rows),success_ratio=sum(r['IndependentSuccess'] for r in rows)/len(rows),
            position_rmse_mm=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
            position_mean_mm=float(np.mean(errors)) if len(errors) else None,
            position_p95_mm=float(np.quantile(errors,.95)) if len(errors) else None,
            axis_rmse_deg=float(np.sqrt(np.mean(angles**2))) if len(angles) else None,
            axis_mean_deg=float(np.mean(angles)) if len(angles) else None,
            axis_p95_deg=float(np.quantile(angles,.95)) if len(angles) else None,
            mean_end_to_end_duration_s=float(np.mean([r['Duration_s'] for r in rows if r['Duration_s'] is not None])) if any(r['Duration_s'] is not None for r in rows) else None,
            mean_accepted_commands=float(np.mean([r['AcceptedControlCommands'] for r in rows])),
            missing_terminal_records=sum(r['CompletionStatus']=='missing_end' for r in rows),
            metric_population='matched_independent_endpoints_including_failed_attempts',
            valid_completed_endpoints=sum(r['IndependentMatched'] and r['DataValidity'] and r['CompletionStatus'] in ('complete','success','brake','braked','converged') for r in rows))
    out=Path(output_directory);out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'independent_endpoints.csv',records, list(records[0]) if records else ['RunId','Attempted','IndependentMatched'])
    atomic_json(out/'endpoint_summary.json',report);return report


def lag_estimate(times,actual,target,valid,max_gap=.3,max_lag=2.):
    """Nonnegative lag minimizing time-weighted task squared discrepancy.

    Caller supplies [entry, L*sign-aligned unit direction]. Interpolation
    never crosses an invalid sensing interval. Positive lag means actual(t)
    follows target(t-lag). This is a descriptive temporal alignment estimate.
    """
    t=np.asarray(times,float);a=np.asarray(actual,float);b=np.asarray(target,float);valid=np.asarray(valid,bool)
    if len(t)<8 or np.count_nonzero(valid)<8:return dict(lag_s=None,reason='insufficient_valid_samples')
    if np.max(np.std(b[valid],axis=0))<.05:return dict(lag_s=None,reason='target_excitation_below_0.05_mm')
    if max_lag<=0 or max_gap<=0:raise ValueError('Lag range and maximum gap must be positive')
    candidates=[];dt=np.diff(np.r_[t,t[-1]])
    for lag in np.arange(0.,max_lag+1e-9,.05):
        squared=[];weights=[]
        for i,when in enumerate(t-lag):
            if not valid[i] or dt[i]<=0 or dt[i]>max_gap:continue
            j=int(np.searchsorted(t,when,side='right'))
            if j==0 or j>=len(t) or not(valid[j-1] and valid[j]) or t[j]-t[j-1]>max_gap:continue
            f=(when-t[j-1])/(t[j]-t[j-1]);desired=b[j-1]*(1-f)+b[j]*f
            squared.append(float(np.sum((a[i]-desired)**2)));weights.append(float(dt[i]))
        if len(squared)<max(8,int(.5*np.count_nonzero(valid))):continue
        candidates.append((float(np.average(squared,weights=weights)),float(lag),len(squared)))
    if not candidates:return dict(lag_s=None,reason='insufficient_contiguous_overlap')
    discrepancy,lag,n=min(candidates,key=lambda v:(v[0],v[1]))
    return dict(lag_s=lag,task_squared_discrepancy_mm2=discrepancy,overlap_samples=n,
                upper_boundary_optimum=bool(abs(lag-max_lag)<.025),
                sign='actual(t) compared with target(t-lag)',grid_step_s=.05,range_s=[0.,max_lag],
                objective='time_weighted_squared_task_discrepancy_no_demeaning')


PHYSICAL_STOP_FIELDS=['RunId','FaultMonoTime','MechanicalStopMonoTime','IndependentReference',
    'ClockDomain','ClockSyncValid','ReferenceSystem','StopCriterion','TimeUncertaintyS']


def validate_physical_stops(path):
    rows,fields=read_csv(path)
    if not set(PHYSICAL_STOP_FIELDS).issubset(fields):raise ValueError('独立停机测量CSV字段不足')
    seen=set()
    for r in rows:
        fault,stop,uncertainty=[float(r[k]) for k in ('FaultMonoTime','MechanicalStopMonoTime','TimeUncertaintyS')]
        if (not np.isfinite([fault,stop,uncertainty]).all() or stop<fault or uncertainty<0 or
                r['IndependentReference']!='1' or r['ClockSyncValid']!='1' or r['ClockDomain']!='host_monotonic' or
                not r['ReferenceSystem'].strip() or not r['StopCriterion'].strip() or not r['RunId']):
            raise ValueError('停机测量需要真实独立来源 有效同步 明确停稳判据和非负时延')
        key=(r['RunId'],fault)
        if key in seen:raise ValueError('重复故障时刻')
        seen.add(key)
    return rows


def dynamic_report(sample_paths,output_directory,reference_path=None,max_gap=None,journal_path=None,physical_stop_path=None):
    ref=TaskReference(reference_path,.02) if reference_path else None
    summaries=[];source_hashes={str(p):sha256_file(p) for p in sample_paths}
    journal=[]
    if journal_path:journal,_=read_journal(journal_path)
    physical=validate_physical_stops(physical_stop_path) if physical_stop_path else []
    for path in sample_paths:
        rows,_=read_csv(path)
        if not rows:raise ValueError('Empty following telemetry')
        runs={r['RunId'] for r in rows}
        if len(runs)!=1:raise ValueError('One follow telemetry file must contain one RunId')
        run=next(iter(runs))
        gap_limit=float(max_gap if max_gap is not None else (rows[0].get('IntegrationMaxGapS') or .3))
        lag_length=float(rows[0].get('LagLengthMm') or 100.)
        lag_max=float(rows[0].get('LagMaxS') or 2.)
        recovery_dwell=float(rows[0].get('RecoveryDwellS') or .3)
        if min(gap_limit,lag_length,lag_max,recovery_dwell)<=0:raise ValueError('Dynamic protocol values must be positive')
        t=np.asarray([float(r['HostMonoTime']) for r in rows])
        if np.any(np.diff(t)<=0):raise ValueError('Following sample times must strictly increase')
        end=next((r for r in reversed(journal) if r.get('RunId')==run and r.get('Event')=='HeadFollowSummary'),{})
        scheduled=float(rows[0].get('PlannedDuration_s') or 0.)
        actual=float(end.get('Duration_s',t[-1]-t[0]))
        start=t[0]-float(rows[0].get('Elapsed_s') or 0.)
        span=max(scheduled,actual,t[-1]-start)
        interval=np.diff(np.r_[t,start+span]);gap=(interval>0)&(interval<=gap_limit)
        valid=np.asarray([r.get('MeasurementValid')=='1' and r.get('TargetValid')=='1' for r in rows])
        weights=np.where(gap,interval,0.);weights*=valid
        if ref:
            errors=[];angles=[];matched=[];entries=[];directions=[]
            for row,when in zip(rows,t):
                m=ref.match(run,when);matched.append(m is not None)
                if m:
                    e,a=task_errors(m['entry'],m['direction'],[float(row['TargetWorld'+a]) for a in 'XYZ'],[float(row['DirectionWorld'+a]) for a in 'XYZ']) if row.get('TargetValid')=='1' else (None,None)
                else:e=a=None
                errors.append(e if e is not None else np.nan);angles.append(a if a is not None else np.nan)
                entries.append(m['entry'] if m else [np.nan]*3)
                directions.append(m['direction'] if m else [np.nan]*3)
            valid &=np.asarray(matched)&np.isfinite(errors)&np.isfinite(angles)
            weights*=valid;population='independent_task_reference'
        else:
            errors=[float(r['SurfaceErrorNDI_mm']) if r.get('SurfaceErrorNDI_mm') else np.nan for r in rows]
            angles=[float(r['AxisAngleNDI_deg']) if r.get('AxisAngleNDI_deg') else np.nan for r in rows]
            entries=[[float(r.get('EntryWorld'+a) or 'nan') for a in 'XYZ'] for r in rows]
            directions=[[float(r.get('GuideDirectionWorld'+a) or 'nan') for a in 'XYZ'] for r in rows]
            population='NDI_closed_loop_diagnostic_not_independent_truth'
        errors=np.asarray(errors,float);angles=np.asarray(angles,float)
        valid &=np.isfinite(errors)&np.isfinite(angles)
        # An interval is valid only when both ends are valid; never bridge an outage.
        pair_valid=valid & np.r_[valid[1:],False]
        weights*=pair_valid;duration=float(weights.sum())
        within=np.asarray([e<=float(r.get('PositionTolerance_mm') or 1.) and a<=float(r.get('AngleTolerance_deg') or 1.) for r,e,a in zip(rows,errors,angles)])
        holding=np.asarray([r['State']=='HOLDING' and r.get('OutstandingMotion','1')=='0' for r in rows])
        target=np.asarray([[float(r.get('TargetWorld'+a) or 'nan') for a in 'XYZ'] for r in rows])
        transitions=[];outages=[];lost_at=None;restored_at=None;dwell_start=None
        for i,r in enumerate(rows):
            fresh=bool(r.get('MeasurementValid')=='1' and r.get('TargetValid')=='1')
            if not fresh:
                if lost_at is None:lost_at=t[i]
                restored_at=None;dwell_start=None
            elif lost_at is not None:
                if restored_at is None:restored_at=t[i]
                contiguous=i>0 and t[i]-t[i-1]<=gap_limit and valid[i-1]
                if valid[i] and within[i] and holding[i]:
                    if dwell_start is None or not contiguous:dwell_start=t[i]
                    if t[i]-dwell_start>=recovery_dwell-1e-9:
                        transitions.append(float(t[i]-restored_at));outages.append(float(restored_at-lost_at))
                        lost_at=restored_at=dwell_start=None
                else:dwell_start=None
        directions=np.asarray(directions,float)
        desired_directions=np.asarray([[float(r.get('DirectionWorld'+a) or 'nan') for a in 'XYZ'] for r in rows])
        norms=np.linalg.norm(directions,axis=1);dnorms=np.linalg.norm(desired_directions,axis=1)
        good=(norms>1e-9)&(dnorms>1e-9)&np.isfinite(norms)&np.isfinite(dnorms)
        directions=directions/np.where(good,norms,1.)[:,None]
        desired_directions=desired_directions/np.where(good,dnorms,1.)[:,None]
        sign=np.where(np.sum(directions*desired_directions,axis=1)<0,-1.,1.)
        task_actual=np.c_[np.asarray(entries),lag_length*directions*sign[:,None]]
        task_desired=np.c_[target,lag_length*desired_directions]
        sw=[r for r in journal if r.get('RunId')==run and r.get('Event') in ('StopRequested','StopAcknowledged')]
        metric=dict(RunId=run,SourceFile=str(path),MetricPopulation=population,PlannedDuration_s=scheduled,
            StudyVariant=rows[0].get('StudyVariant',''),TargetFrameMode=rows[0].get('TargetFrameMode',''),
            FollowBehavior=rows[0].get('FollowBehavior',''),
            ActualRecordedDuration_s=actual,ScheduledDenominator_s=span,ValidDuration_s=duration,
            ValidDurationRatio=duration/span if span>0 else None,
            WithinToleranceDurationRatio=float(np.sum(weights*within)/span) if span>0 else None,
            WithinValidDurationRatio=float(np.sum(weights*within)/duration) if duration>0 else None,
            HoldWithoutMotionOccupancy=float(np.sum(weights*holding)/span) if span>0 else None,
            PositionTimeWeightedMean_mm=float(np.sum(weights[valid]*errors[valid])/duration) if duration>0 else None,
            AngleTimeWeightedMean_deg=float(np.sum(weights[valid]*angles[valid])/duration) if duration>0 else None,
            PositionRMSE_mm=float(np.sqrt(np.sum(weights[valid]*errors[valid]**2)/duration)) if duration>0 else None,
            AngleRMSE_deg=float(np.sqrt(np.sum(weights[valid]*angles[valid]**2)/duration)) if duration>0 else None,
            MaxPositionError_mm=float(np.max(errors[valid])) if np.any(valid) else None,
            MaxAngleError_deg=float(np.max(angles[valid])) if np.any(valid) else None,
            RecoveryTimes_s=transitions,OutageDurations_s=outages,RecoveryDwell_s=recovery_dwell,
            UnrecoveredOutage=int(lost_at is not None),UnrecoveredOutageDuration_s=(start+span-lost_at) if lost_at is not None else None,
            Lag=lag_estimate(t,task_actual,task_desired,valid & good & np.isfinite(task_actual).all(axis=1),gap_limit,lag_max),
            LagLength_mm=lag_length,
            SoftwareStopEvents=sw,PhysicalStopConfirmed=None,
            physical_stop_note='Import independently measured stop events separately; a STOP reply is not mechanical stop evidence',
            integration='left-endpoint error over adjacent valid intervals only; no extrapolation across gaps',MaxGap_s=gap_limit)
        stop_metrics=[]
        for r in physical:
            if r['RunId']!=run:continue
            fault=float(r['FaultMonoTime']);stopped=float(r['MechanicalStopMonoTime'])
            requested=[float(s.get('RequestMonoTime',s['HostMonoTime'])) for s in sw if s['Event']=='StopRequested' and float(s.get('RequestMonoTime',s['HostMonoTime']))>=fault]
            acknowledged=[float(s.get('AckMonoTime',s['HostMonoTime'])) for s in sw if s['Event']=='StopAcknowledged' and float(s.get('AckMonoTime',s['HostMonoTime']))>=fault]
            stop_metrics.append(dict(fault_mono=fault,mechanical_stop_mono=stopped,physical_stop_latency_s=stopped-fault,
                software_request_latency_s=min(requested)-fault if requested else None,
                software_ack_latency_s=min(acknowledged)-fault if acknowledged else None,
                time_uncertainty_s=float(r['TimeUncertaintyS']),criterion=r['StopCriterion'],reference_system=r['ReferenceSystem']))
        metric['IndependentStopMeasurements']=stop_metrics
        if stop_metrics:metric['PhysicalStopConfirmed']=True
        summaries.append(metric)
    report=dict(schema_version=1,runs=summaries,source_hashes=source_hashes,
                independent_reference_sha256=sha256_file(reference_path) if reference_path else None,
                physical_stop_sha256=sha256_file(physical_stop_path) if physical_stop_path else None)
    out=Path(output_directory);out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'dynamic_summary.json',report)
    flat=[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in summaries]
    write_csv(out/'dynamic_metrics.csv',flat)
    return report


def heldout_pose_report(records,X,Y,dz,fit_states=()):
    calibration=_study_module('module1_calibration')
    platform_pose,GeometryConfig=calibration.platform_pose,calibration.GeometryConfig
    closure_metrics,validate_rigid=calibration.closure_metrics,calibration.validate_rigid
    if not records:raise ValueError('先采集至少一个独立验证位姿')
    A=[];B=[]
    for r in records:
        q=np.asarray(r['state_cmd'],float)
        if any(np.linalg.norm(q-np.asarray(f,float))<1e-6 for f in fit_states):
            raise ValueError('验证四轴状态与拟合状态重复 请采集不同位姿')
        A.append(validate_rigid(r['A']));B.append(platform_pose(q,GeometryConfig(float(dz))))
    return dict(convention='A=Y@B@X',reference='heldout_NDI_closure_not_independent_task_metrology',
                heldout=closure_metrics(A,B,X,Y),records=records,
                X=np.asarray(X).tolist(),Y=np.asarray(Y).tolist(),dz_mm=float(dz))


class StudyProtocol:
    """Frozen E4 controls and a measured common start. This class never moves a device.

    All trial variants share one runtime envelope and one numerical control
    profile. Only the method and the model's learning channels differ. A plain
    coordinate command or a checkbox is never evidence of the starting pose.
    """
    RUNTIME_DEFAULTS=dict(control_max_step=.5,control_travel_limit_mm=10.,
        control_tolerance_pos=.2,control_tolerance_ang=.8,control_max_duration_s=300.,
        max_control_iterations=1000,success_threshold=3,brake_success_threshold=5,
        brake_pos_margin=.05,brake_ang_margin=.05,control_command_timeout_s=10.,
        open_loop_command_timeout_s=30.,gpr_event_settle_ms=200,damping_factor=.01,
        surface_fd_delta=.05,surface_pos_damping=.02,surface_ang_damping=.02,
        surface_ang_weight_far=2.,surface_ang_weight_near=5.,surface_angle_priority_distance=2.)
    PROFILE_DEFAULTS=dict(fixed_feedforward_weight=1.,fixed_feedback_gain=1.,
        control_gain=.3,raw_blend=.65,gain_floor=1.,gain_scale=1.25,
        residual_clip_mm=.5,max_relative_authority=.5,uncertainty_ref=.25,
        training_increment_limit=.5,zero_bias=True,prevent_axis_reversal=True,
        lqr_ff_max=.08,lqr_residual_clip_mm=.35,propagation_mode='full_residual',
        measurement_policy='raw_single_v1',feedback_state_source='posterior')
    PROFILE_ATTRIBUTES=dict(control_gain='control_gain',raw_blend='ukf_raw_blend',
        gain_floor='ukf_gain_floor',gain_scale='ukf_gain_scale',
        residual_clip_mm='ukf_gpr_residual_clip_mm',max_relative_authority='ukf_gpr_max_relative_authority',
        uncertainty_ref='gpr_ff_uncertainty_ref',training_increment_limit='gpr_training_max_increment',
        zero_bias='ukf_gpr_zero_bias_enabled',prevent_axis_reversal='ukf_gpr_prevent_axis_reversal',
        lqr_ff_max='lqr_ff_max',lqr_residual_clip_mm='lqr_disturbance_clip',measurement_policy='gpr_measurement_policy')
    METHODS={'open_loop':'open_loop','dls':'dls','ukf':'ukf','32GP_UKF':'ukf_gpr','P1P2_UKF':'ukf_gpr'}
    CHANNELS=('state_mean','process_covariance','feedforward','feedforward_confidence','feedback_gain_schedule')

    def __init__(self,data,path=None):
        import hashlib
        from copy import deepcopy
        self.data=deepcopy(data);self.path=None if path is None else str(Path(path).resolve())
        expected={'schema_version','study_id','runtime','control_profile','start','memory_policy',
                  'require_exposure_sync','dropout_stop_s','statistics_plan_path','statistics_plan_sha256','condition_signature'}
        if set(data)!=expected:raise ValueError('Protocol must explicitly freeze every schema_version 1 field: '+', '.join(sorted(expected)))
        if data['schema_version']!=1 or not str(data['study_id']).strip():raise ValueError('Invalid study protocol identity')
        condition_key(data['condition_signature'])
        if data['memory_policy']!='reset':
            raise ValueError('This release supports the same explicit cold reset for all methods; warmup requires a recorded physical-event protocol')
        if not isinstance(data['require_exposure_sync'],bool):raise ValueError('require_exposure_sync must be a boolean')
        if isinstance(data['dropout_stop_s'],bool) or not 0<float(data['dropout_stop_s'])<=60:
            raise ValueError('dropout_stop_s must be finite and inside (0, 60]')
        self.statistics_plan_path=None
        self.statistics_plan_digest=None
        stats_path=str(data['statistics_plan_path'] or '').strip();stats_hash=str(data['statistics_plan_sha256'] or '').strip()
        if bool(stats_path)!=bool(stats_hash):raise ValueError('Statistics plan requires both path and SHA256; empty means exploratory only')
        if stats_path:
            base=Path(self.path).parent if self.path else Path.cwd()
            self.statistics_plan_path=str((base/stats_path).resolve())
            if sha256_file(self.statistics_plan_path)!=stats_hash:raise ValueError('Frozen statistics plan digest differs')
            with open(self.statistics_plan_path,encoding='utf-8-sig') as stream:stats=json.load(stream)
            if not isinstance(stats,dict):raise ValueError('Statistics plan must be a JSON object')
            document_digest=_study_module('module1_metrology').document_digest
            self.statistics_plan_digest=document_digest(stats)
        self.loaded_wall_time=time.time();self.loaded_monotonic=time.monotonic()
        if set(data['runtime'])!=set(self.RUNTIME_DEFAULTS):raise ValueError('Freeze every runtime limit and stopping rule')
        if set(data['control_profile'])!=set(self.PROFILE_DEFAULTS):raise ValueError('Freeze every numerical control-profile field')
        for name,value in data['runtime'].items():
            if isinstance(value,bool) or not np.isfinite(float(value)) or float(value)<=0:raise ValueError('Invalid runtime field '+name)
            if name in ('max_control_iterations','success_threshold','brake_success_threshold','gpr_event_settle_ms') and int(value)!=value:
                raise ValueError('Runtime count must be an integer: '+name)
        ControlProfile=_study_module('module1_control').ControlProfile
        ControlProfile(**data['control_profile'])
        if data['control_profile']['propagation_mode']!='full_residual':raise ValueError('E4 requires the full residual transition')
        start=data['start']
        if set(start)!={'q_mm','tolerance_mm','sync_tolerance_s','max_age_s','reference_system'}:
            raise ValueError('Freeze expected measured start, tolerances, freshness and independent reference system')
        q=np.asarray(start['q_mm'],float)
        if q.shape!=(4,) or not np.isfinite(q).all() or np.max(np.abs(q))>data['runtime']['control_travel_limit_mm']:
            raise ValueError('Common-start axes must be finite and inside frozen travel')
        if (not 0<float(start['tolerance_mm'])<=1 or not 0<float(start['sync_tolerance_s'])<=1 or
                not 0<float(start['max_age_s'])<=1 or not str(start['reference_system']).strip()):
            raise ValueError('Invalid independent start-reference tolerances or identity')
        raw=json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode('utf-8')
        self.digest=hashlib.sha256(raw).hexdigest()
        self.file_sha256=sha256_file(self.path) if self.path else None

    @classmethod
    def load(cls,path):
        with open(path,encoding='utf-8-sig') as stream:return cls(json.load(stream),path)

    @classmethod
    def template(cls,study_id='E4',q_mm=(0.,0.,0.,0.)):
        return dict(schema_version=1,study_id=study_id,runtime=dict(cls.RUNTIME_DEFAULTS),
            control_profile=dict(cls.PROFILE_DEFAULTS),memory_policy='reset',require_exposure_sync=True,
            dropout_stop_s=.5,statistics_plan_path='',statistics_plan_sha256='',
            condition_signature=[5.,5.,'head_phantom'],
            start=dict(q_mm=list(q_mm),tolerance_mm=.2,sync_tolerance_s=.02,max_age_s=.25,
                       reference_system='REPLACE_WITH_ACTUAL_INDEPENDENT_REFERENCE_SYSTEM'))

    def verify_unchanged(self):
        if self.path and sha256_file(self.path)!=self.file_sha256:raise ValueError('Frozen study protocol file changed')
        if StudyProtocol(self.data,self.path).digest!=self.digest:raise ValueError('In-memory frozen study protocol changed')
        if self.statistics_plan_path and sha256_file(self.statistics_plan_path)!=self.data['statistics_plan_sha256']:
            raise ValueError('Frozen statistics analysis plan changed')

    def apply(self,widget):
        self.verify_unchanged()
        widget.paper_require_exposure_sync=self.data['require_exposure_sync']
        widget.paper_dropout_stop_s=float(self.data['dropout_stop_s'])
        if hasattr(widget,'paperRequireExposureCheck'):
            check=widget.paperRequireExposureCheck
            check.blockSignals(True);check.setChecked(widget.paper_require_exposure_sync);check.blockSignals(False)
        for name,value in self.data['runtime'].items():setattr(widget,name,value)
        profile=self.data['control_profile']
        for name,attribute in self.PROFILE_ATTRIBUTES.items():setattr(widget,attribute,profile[name])
        widget.gpr_use_full_transition=True
        for target,name,value in ((widget,'learningFixedWeightSpin',profile['fixed_feedforward_weight']),
                                  (widget,'learningFixedGainSpin',profile['fixed_feedback_gain'])):
            if not hasattr(target,name):raise ValueError('Required live profile control missing: '+name)
            getattr(target,name).setValue(value)
        widget.p2FullTransitionCheck.setChecked(True)
        if hasattr(widget.ui,'p2FullTransitionCheck'):widget.ui.p2FullTransitionCheck.setChecked(True)
        widget.ui.feedbackStateSourceCombo.setCurrentIndex(0 if profile['feedback_state_source']=='posterior' else 1)
        # Reading the measurement policy at start must not silently restore a
        # different UI choice. Match its known semantic value where available.
        if hasattr(widget,'_paper_set_measurement_policy_controls'):
            widget._paper_set_measurement_policy_controls(profile['measurement_policy'])

    def validate_widget(self,widget,method,variant=None):
        self.verify_unchanged()
        if (getattr(widget,'paper_require_exposure_sync',None)!=self.data['require_exposure_sync'] or
                getattr(widget,'paper_dropout_stop_s',None)!=float(self.data['dropout_stop_s'])):
            raise ValueError('Exposure synchronization/dropout stop settings differ from frozen protocol')
        live_condition=(widget.gpr_speed_setting,widget.gpr_acceleration_setting,widget.gpr_load_condition)
        if condition_key(live_condition)!=condition_key(self.data['condition_signature']):
            raise ValueError('Live hardware speed/acceleration/load differ from frozen study condition')
        variant=variant or method
        if variant not in self.METHODS or self.METHODS[variant]!=method:
            raise ValueError('Method does not match the frozen E4 variant')
        for name,value in self.data['runtime'].items():
            if getattr(widget,name,None)!=value:raise ValueError('Runtime setting differs from frozen protocol: '+name)
        actual=widget._build_control_profile(read_controls=True).snapshot
        for name,value in self.data['control_profile'].items():
            if actual.get(name)!=value:raise ValueError('Control profile differs from frozen protocol: '+name)
        predicted=method=='ukf_gpr'
        expected={name:(predicted and name!='feedback_gain_schedule') for name in self.CHANNELS}
        for name,value in expected.items():
            if actual.get(name)!=value:raise ValueError('Learning channel differs from frozen method: '+name)
        if actual.get('mode')!=('ukf' if method=='ukf_gpr' else method):
            raise ValueError('Live control mode differs from planned method')
        if predicted:
            version=int(widget.gpr_model_format_version)
            if (variant=='32GP_UKF' and version!=9) or (variant=='P1P2_UKF' and version!=10):
                raise ValueError('Loaded feature/model version differs from planned E4 method')
            family=str(getattr(widget,'gpr_model_family',''))
            if variant=='32GP_UKF' and family!='gpr':raise ValueError('32GP_UKF requires the 32-feature exact GP family')
            if variant=='P1P2_UKF':
                coefficients=np.asarray(getattr(widget.gpr_model,'physical_mean_coefficients_',[]),float)
                if family!='physical_memory_gpr' or coefficients.shape!=(4,5) or not np.isfinite(coefficients).all():
                    raise ValueError('P1P2_UKF requires the frozen physical-mean PM-GP, not a memory-only or hybrid model')
        return actual

    def capture_start(self,widget,reference_path,reference_run_id,now=None):
        """Compare raw NDI IK and an independent synchronized axis measurement."""
        ExternalAxisReference=_study_module('module1_experiments').ExternalAxisReference
        now=time.monotonic() if now is None else float(now)
        self.verify_unchanged()
        if not reference_path or not reference_run_id:raise ValueError('Independent start CSV and planned StartReferenceRunId are required')
        if (not widget._latest_ndi_frame_is_fresh() or getattr(widget,'p2_pending_motion',None) is not None or
                getattr(widget,'is_motor_moving',False)):
            raise ValueError('Common-start verification requires an idle device and fresh raw NDI pose')
        receive=float(getattr(widget,'latest_ndi_receive_monotonic',float('nan')))
        frame=int(getattr(widget,'latest_ndi_frame_id',-1))
        if frame<0 or not np.isfinite(receive) or not 0<=now-receive<=float(self.data['start']['max_age_s']):
            raise ValueError('Common-start NDI pose is stale or lacks frame identity')
        ndi_clock=getattr(widget,'_paper_clock_fields',{}) or {}
        match_time=receive
        if self.data['require_exposure_sync']:
            interval=np.asarray([ndi_clock.get(k,float('nan')) for k in
                ('lower_host_s','capture_host_s','upper_host_s')],float)
            if (not ndi_clock.get('valid') or not ndi_clock.get('mapping_digest') or
                    not np.isfinite(interval).all() or not interval[0]<=interval[1]<=interval[2]<=now or
                    now-interval[0]>float(self.data['start']['max_age_s'])):
                raise ValueError('Formal paired start requires independently mapped, fresh NDI exposure evidence')
            match_time=float(interval[1])
        transform=widget.calculate_latest_raw_world_to_tip_transform()
        if transform is None:raise ValueError('No raw NDI transform for actual common start')
        measured=np.asarray(widget._axis_state_from_world_to_tip(transform),float)
        reference_digest=sha256_file(reference_path)
        reference=ExternalAxisReference.load(reference_path,self.data['start']['sync_tolerance_s'])
        match=reference.match(reference_run_id,match_time)
        if match is None:raise ValueError('No synchronized independent start measurement for this planned trial')
        rows,_=read_csv(reference_path)
        selected=[r for r in rows if r['RunId']==reference_run_id and float(r['HostMonoTime'])==match['reference_time']]
        if (len(selected)!=1 or selected[0].get('ReferenceSystem','').strip()!=self.data['start']['reference_system'] or
                self.data['start']['reference_system'].startswith('REPLACE_')):
            raise ValueError('Independent start reference system does not match the frozen protocol')
        # Refit retained clock evidence; the two legacy boolean CSV flags do
        # not establish an exposure timestamp or an independent error bound.
        ClockMapping=_study_module('module1_metrology').ClockMapping
        source=selected[0]
        required=('CalibrationId','PositionUncertaintyMm','TimeUncertaintyS','ClockEvidencePath','ClockEvidenceSha256','HostReceiveMonoTime')
        if any(not str(source.get(k,'')).strip() for k in required):
            raise ValueError('Independent start requires calibration, uncertainty and retained clock evidence, not only validity flags')
        uncertainty=np.asarray([source['PositionUncertaintyMm'],source['TimeUncertaintyS']],float)
        if (not np.isfinite(uncertainty).all() or np.any(uncertainty<0) or
                uncertainty[0]>float(self.data['start']['tolerance_mm']) or uncertainty[1]>float(self.data['start']['sync_tolerance_s'])):
            raise ValueError('Independent start uncertainty exceeds the frozen acceptance limits')
        clock_path=(Path(reference_path).resolve().parent/source['ClockEvidencePath']).resolve()
        if sha256_file(clock_path)!=source['ClockEvidenceSha256']:raise ValueError('Independent start clock evidence digest differs')
        with clock_path.open(encoding='utf-8-sig') as stream:clock=ClockMapping.from_document(json.load(stream))
        if sha256_file(clock_path)!=source['ClockEvidenceSha256']:raise ValueError('Clock evidence changed during start verification')
        mapped=clock.map_exposure(device_time=source.get('DeviceExposureTime') or None,
                                  receive_time=source['HostReceiveMonoTime'],now=now)
        if (not mapped['valid'] or mapped['uncertainty_s']>float(source['TimeUncertaintyS'])+1e-9 or
                not mapped['lower_host_s']-1e-9<=match['reference_time']<=mapped['upper_host_s']+1e-9 or
                not 0<=now-mapped['lower_host_s']<=float(self.data['start']['max_age_s'])):
            raise ValueError('Independent start clock evidence does not support its declared host exposure time')
        ndi_uncertainty=((interval[2]-interval[0])/2. if self.data['require_exposure_sync'] else 0.)
        combined_sync_bound=float(match['time_error_s'])+float(source['TimeUncertaintyS'])+ndi_uncertainty
        if combined_sync_bound>float(self.data['start']['sync_tolerance_s']):
            raise ValueError('Combined independent/NDI exposure uncertainty exceeds frozen synchronization tolerance')
        actual=np.asarray(match['value'],float);expected=np.asarray(self.data['start']['q_mm'],float)
        tolerance=float(self.data['start']['tolerance_mm'])
        if measured.shape!=(4,) or not np.isfinite(measured).all():raise ValueError('Raw NDI axis projection is invalid')
        command=np.asarray(getattr(widget,'current_axis_state',[]),float)
        if command.shape!=(4,) or not np.isfinite(command).all() or np.max(np.abs(command-expected))>tolerance:
            raise ValueError('Completed command ledger differs from the registered paired start')
        if (np.max(np.abs(actual-expected))+uncertainty[0]>tolerance or np.max(np.abs(measured-expected))>tolerance or
                np.max(np.abs(measured-actual))>tolerance):
            raise ValueError('Actual independent/NDI start differs from frozen paired start')
        if sha256_file(reference_path)!=reference_digest:raise ValueError('Independent start reference changed during verification; retry')
        return dict(protocol_digest=self.digest,reference_run_id=str(reference_run_id),
            reference_csv=str(Path(reference_path).resolve()),reference_sha256=reference_digest,
            reference_system=self.data['start']['reference_system'],reference_time=match['reference_time'],
            calibration_id=source['CalibrationId'],position_uncertainty_mm=float(uncertainty[0]),
            time_uncertainty_s=float(uncertainty[1]),clock_evidence_path=str(clock_path),
            clock_evidence_sha256=source['ClockEvidenceSha256'],clock_mapping_digest=clock.mapping_digest,
            ndi_receive_monotonic=receive,ndi_frame_id=frame,verified_monotonic=now,
            ndi_exposure_host_monotonic=match_time,ndi_clock_mapping_digest=ndi_clock.get('mapping_digest'),
            expected_q_mm=expected.tolist(),independent_q_mm=actual.tolist(),ndi_q_mm=measured.tolist(),
            completed_command_q_mm=command.tolist(),
            sync_error_s=match['time_error_s'],combined_sync_bound_s=combined_sync_bound,tolerance_mm=tolerance)


def generate_trial_plan(target_path,model32,modelp2,output_directory,sessions=3,repeats=3,seed=20261021,protocol_path=None):
    """Randomized complete target x method blocks; coordinates must be supplied."""
    targets,fields=read_csv(target_path)
    required={'TargetId','PX','PY','PZ','DX','DY','DZ'}
    if not targets or not required.issubset(fields) or sessions<1 or repeats<1:
        raise ValueError('Supply measured target coordinates and positive session/repeat counts')
    if len({r['TargetId'] for r in targets})!=len(targets):raise ValueError('TargetId must be unique')
    for r in targets:
        values=np.asarray([r[k] for k in ('PX','PY','PZ','DX','DY','DZ')],float)
        if not np.isfinite(values).all() or np.linalg.norm(values[3:])<1e-9:raise ValueError('Invalid target')
    if not protocol_path:raise ValueError('E4 plans require a frozen StudyProtocol JSON')
    protocol=StudyProtocol.load(protocol_path)
    models={name:str(Path(p).resolve()) for name,p in [('32GP_UKF',model32),('P1P2_UKF',modelp2)]}
    hashes={name:sha256_file(p) for name,p in models.items()}
    if len(set(hashes.values()))!=2:raise ValueError('The two GP study variants must bind distinct model artifacts')
    out=Path(output_directory);out.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(seed)
    report=dict(seed=int(seed),target_sha256=sha256_file(target_path),models=models,model_hashes=hashes,
                plans=[],session_views=[],protocol_digest=protocol.digest,protocol_sha256=protocol.file_sha256)
    all_rows=[]
    for session in range(sessions):
        rows=[];trial=0
        for repeat in range(repeats):
            block=[(target,method) for target in targets for method in ('open_loop','dls','ukf','32GP_UKF','P1P2_UKF')]
            for index in rng.permutation(len(block)):
                target,method=block[int(index)];trial+=1
                rows.append(dict(TargetId=target['TargetId'],Method='ukf_gpr' if method in models else method,
                    TrialIndex=trial,Coordinate='World',**{k:target[k] for k in ('PX','PY','PZ','DX','DY','DZ')},
                    StudyVariant=method,ModelPath=models.get(method,''),
                    FeedbackStateSource=protocol.data['control_profile']['feedback_state_source'],
                    ModelSha256=hashes.get(method,''),ProtocolPath=protocol.path,ProtocolSha256=protocol.file_sha256,
                    StartReferenceRunId='E4_S'+str(session+1)+':'+str(trial),
                    LearningPreset=8,FullTransition=1,Repeat=repeat+1,SessionId='E4_S'+str(session+1)))
        path=out/f'E4_session_{session+1}.csv';write_csv(path,rows)
        report['session_views'].append(dict(path=str(path),attempts=len(rows),
            purpose='view_only_load_the_canonical_all_sessions_plan_for_clustered_inference'))
        all_rows.extend(rows)
    canonical=out/'E4_all_sessions.csv';write_csv(canonical,all_rows)
    report['plans']=[dict(path=str(canonical),attempts=len(all_rows),sha256=sha256_file(canonical))]
    report['canonical_plan_path']=str(canonical);report['canonical_plan_sha256']=sha256_file(canonical)
    report['total_attempts']=len(all_rows)
    atomic_json(out/'plan_report.json',report);return report
