#!/usr/bin/env python3
"""Five-method fixed-polyline trials with explicit optional automatic continuation."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parent
sys.path.insert(0,str(WORKSPACE/'Underwater-Adaptive-Dynamics/src'))
TRAINING=ROOT/'ros2_ws/runtime/g1_mpc/new_data_comparison_20261103_0632'
ARMS=(('fossen','Fossen','fossen',None),
      ('new_g1','Fossen＋新数据 G1','g1','new_only'),
      ('mixed_g1','Fossen＋新旧数据 G1','g1','mixed'),
      ('new_online','Fossen＋新数据 G1＋在线','g1_online','new_only'),
      ('mixed_online','Fossen＋新旧数据 G1＋在线','g1_online','mixed'))


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def prepare(session):
    from polyline_trajectory import PolylineTrajectory
    from fossen_mpc import control_nominal
    path=session/'comparison_plan.json'
    if path.exists():raise FileExistsError('Existing frozen comparison plan')
    config=json.loads((session/'polyline_config.json').read_text())
    trajectory=PolylineTrajectory(config)
    params=WORKSPACE/'Underwater-Adaptive-Dynamics/configs/finssim_fossen.json'
    nominal=control_nominal(json.loads(params.read_text()))
    models=session/'models';models.mkdir()
    for name in ('new_only','mixed'):
        source=TRAINING/name/'budget4800/operator.json'
        model=json.loads(source.read_text())
        if model['nominal']!=nominal or model['sampleDt']!=.1:
            raise ValueError('Nominal/model sample interval mismatch')
        shutil.copy2(source,models/f'{name}.json')
    common=['--send','--trajectory','polyline','--polyline-config',str(session/'polyline_config.json'),
            '--control-hz','20','--dive-depth','.60','--dive-stable-time','2',
            '--dive-timeout','60','--throttle-limit','.18','--exit-after-trajectory']
    arms=[]
    for name,label,method,model in ARMS:
        command=[str(ROOT/'ros2_ws/scripts/run_fossen_mpc.sh'),*common,
                 '--method',method,'--experiment-label',label,'--output',str(session/name)]
        if model:command+=['--model',str(models/f'{model}.json')]
        arms.append(dict(id=name,label=label,method=method,model=model,command=command))
    sources=[ROOT/'tools'/name for name in ('fossen_mpc_teleop.py','fossen_mpc.py',
             'fossen_mpc_kernel.cpp','g1_mpc.py','polyline_trajectory.py','collection_trajectory.py',
             'mpc_runtime.py','run_closed_loop_comparison.py','polyline_preparation.py','comparison_continuation.py','continuous_comparison.py')]
    sources += [params,session/'polyline_config.json',*models.glob('*.json'),
                ROOT/'ros2_ws/src/hardware_bridge/config/pid_thrust_calibration.json',
                ROOT/'ros2_ws/src/hardware_bridge/config/mpc_joystick_mapping.json']
    snapshot=session/'frozen_sources';snapshot.mkdir()
    for p in sources:shutil.copy2(p,snapshot/p.name)
    plan=dict(arms=arms,source_sha256={str(p):digest(p) for p in sources},
        polyline_sha256=trajectory.path_sha256,nominal=nominal,control_hz=20,
        depth_m=.6,peak_speed_mps=trajectory.speed,distance_m=trajectory.distance,
        scored_reference_duration_sec=trajectory.path_duration,
        excluded='descent, visual preparation, and approach-to-common-start',
        execution='sequential, fresh operator R and physical Start required for EACH method; no auto-arm',
        selection='retain all attempts and failures; never choose successful trials silently',
        online='unchanged original 6D bias; reset at each manual arm; 100ms causal update',
        operator_boundary_policy='white ROI constrains planned reference only; no actual/predicted center boundary stop',
        feedback='EKF estimate, not independent ground truth',
        order_limitation='one sequential trial per method, battery/time/order effects not randomized',
        physical_deployment=True)
    write(path,plan)
    print(json.dumps(dict(distance_m=trajectory.distance,scored_minutes=trajectory.path_duration/60,
                          five_arm_nominal_minutes=5*(trajectory.path_duration+60)/60),indent=2))


def rows(path):
    result=[]
    for line in path.read_text().splitlines():
        try:result.append(json.loads(line))
        except json.JSONDecodeError:continue
    return result


def normal_completion(run):
    if not (run/'shutdown.json').exists():return False
    shutdown=json.loads((run/'shutdown.json').read_text())
    if not shutdown.get('logs_flushed'):return False
    data=rows(run/'control.jsonl')
    if not data:return False
    last=data[-1]
    return bool(not last.get('armed') and '轨迹完成' in last.get('status','')
                and last.get('motor_enabled_mask')==0
                and len((last.get('actuator_snapshot') or {}).get('motor_throttle',[]))==8
                and len((last.get('actuator_snapshot') or {}).get('dshot_value',[]))==8
                and not any((last.get('actuator_snapshot') or {}).get('motor_throttle',[1]))
                and not any((last.get('actuator_snapshot') or {}).get('dshot_value',[1])))


def authorize_continuation(session):
    """Keep the original frozen manual plan and record the user's changed policy."""
    path=session/'comparison_plan.json'
    plan=json.loads(path.read_text())
    if plan.get('automatic_continuation'):raise ValueError('Continuation already authorized')
    for source,sha in plan['source_sha256'].items():
        if Path(source).name not in ('fossen_mpc_teleop.py','run_closed_loop_comparison.py'):
            if digest(Path(source))!=sha:raise ValueError('Unrelated frozen source changed: '+source)
    shutil.copy2(path,session/'comparison_plan.manual_start.json')
    snapshot=session/'continuation_sources';snapshot.mkdir()
    for name in ('fossen_mpc_teleop.py','run_closed_loop_comparison.py','comparison_continuation.py'):
        source=ROOT/'tools'/name
        shutil.copy2(source,snapshot/name)
        plan['source_sha256'][str(source)]=digest(source)
    plan['automatic_continuation']=True
    plan['execution']='First arm operator-started; later arms auto-preview and auto-arm once after normal completion and 2s continuously ready, neutral, disabled outputs. Any abnormal stop prevents advancement.'
    plan['policy_revision']=dict(reason='User explicitly requested automatic continuation without further Start presses',
        previous_plan='comparison_plan.manual_start.json',first_running_trial_unchanged=True,
        controller_change='Start orchestration and logging only; dynamics, cost, constraints and online mathematics unchanged')
    for i,arm in enumerate(plan['arms']):
        if i:arm['command']+=['--continue-after',str(session/plan['arms'][i-1]['id'])]
    write(path,plan)


def summarize(session):
    from trajectory_dashboard import euler_ros
    plan=json.loads((session/'comparison_plan.json').read_text())
    report=[];curves=[]
    continuous_path=session/'continuous/control.jsonl'
    continuous=rows(continuous_path) if continuous_path.exists() else []
    event_path=session/'continuous/sequence_events.jsonl'
    completion_events={r['completed_arm']:r for r in rows(event_path)} if event_path.exists() else {}
    completed=set(completion_events)
    for arm in plan['arms']:
        runs=sorted((session/'retained_attempts'/arm['id']).glob('*'))
        runs.append(session/arm['id'])
        attempts=[]
        if continuous:
            selected=[dict(row,trial_log=str(continuous_path)) for row in continuous
                      if (row.get('comparison_sequence') or {}).get('arm_id')==arm['id']]
            if selected:attempts.append(dict(rows=selected))
        for run in runs:
            if (run/'control.jsonl').exists():
                current=None
                for row in rows(run/'control.jsonl'):
                    row=dict(row,trial_log=str(run/'control.jsonl'))
                    if row.get('armed') and current is None:
                        current=dict(start_ns=row['host_time_ns'],rows=[])
                    if current is not None:current['rows'].append(row)
                    if current is not None and not row.get('armed'):
                        attempts.append(current);current=None
                if current:attempts.append(current)
        for index,attempt in enumerate(attempts):
            selected=[r for r in attempt['rows'] if r.get('armed') and r.get('control_mode')=='mpc'
                and r.get('state_valid') and (r.get('comparison_stage') or {}).get('scored')]
            last=attempt['rows'][-1]
            result=dict(arm=arm['id'],label=arm['label'],attempt=index+1,
                trial_log=last.get('trial_log'),
                completed=arm['id'] in completed or (not last.get('armed') and '轨迹完成' in last.get('status','')),
                stop_reason=('全部组完成，已停用' if completion_events.get(arm['id'],{}).get('all_completed') else
                             '本组完成，连续切换（未停用）' if arm['id'] in completed else last.get('status')),scored_samples=len(selected))
            if selected:
                state=np.array([r['state_unity'] for r in selected])
                ref=np.array([r['collection_reference_state_unity'] for r in selected])
                error=state-ref
                error[:,3:6]=np.arctan2(np.sin(error[:,3:6]),np.cos(error[:,3:6]))
                angle=np.rad2deg(euler_ros(state))
                horizontal=np.linalg.norm(error[:,[0,2]],axis=1)*100
                result.update(horizontal_rmse_cm=float(np.sqrt(np.mean(horizontal**2))),
                    horizontal_p95_cm=float(np.percentile(horizontal,95)),
                    depth_rmse_cm=float(np.sqrt(np.mean(error[:,1]**2))*100),
                    yaw_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(error[:,4]**2)))),
                    roll_rmse_deg=float(np.sqrt(np.mean(angle[:,0]**2))),
                    pitch_rmse_deg=float(np.sqrt(np.mean(angle[:,1]**2))))
                if plan.get('profile') in ('fossen_full_g1_line','fossen_feedback_diagnostic','fossen_full_eight_percent_g1_line','fossen_g1_dkuc_line'):
                    cycles=np.array([r['comparison_stage']['cycle'] for r in selected])
                    result['cycles']=[dict(cycle=int(c),samples=int(np.sum(cycles==c)),
                        horizontal_rmse_cm=float(np.sqrt(np.mean(horizontal[cycles==c]**2))),
                        depth_rmse_cm=float(np.sqrt(np.mean(error[cycles==c,1]**2))*100))
                        for c in np.unique(cycles)]
                curves.append(dict(label=arm['label']+f' / {index+1}',
                    t=[r['comparison_stage']['scoring_elapsed_sec'] for r in selected],
                    x=state[:,0].tolist(),y=state[:,2].tolist(),
                    ref_x=ref[:,0].tolist(),ref_y=ref[:,2].tolist(),
                    error_cm=horizontal.tolist(),depth=(-state[:,1]).tolist(),
                    yaw_error=np.rad2deg(error[:,4]).tolist(),roll=angle[:,0].tolist(),
                    pitch=angle[:,1].tolist(),
                    solver_ms=[(r.get('solver') or {}).get('solve_ms') for r in selected],
                    bias_norm=[float(np.linalg.norm((r.get('online') or {}).get('bias',[0.]*6))) for r in selected]))
            report.append(result)
    write(session/'comparison_results.json',dict(attempts=report,conditions=plan))
    library=WORKSPACE/'.cache/plotly/plotly-2.35.2.min.js'
    if library.exists():
        payload=json.dumps(dict(rows=report,curves=curves),ensure_ascii=False,allow_nan=False).replace('</','<\\/')
        html='''<!doctype html><meta charset="utf-8"><title>五方法折线闭环</title><style>body{font:16px sans-serif;max-width:1400px;margin:25px auto}td,th{padding:8px;border:1px solid #ccc}.chart{height:420px}table{border-collapse:collapse}</style><h1>同一世界坐标折线：五方法闭环对比</h1><p>深度0.6 m，20Hz，峰值参考速度0.04 m/s。下潜及接近共同起点不计入跟踪指标。参考状态为EKF，并非独立真值；保留全部尝试。单次顺序实验有电量和顺序影响。</p><div id="table"></div><div id="plots"></div><script>__LIB__</script><script>const D=__DATA__;const keys=['label','attempt','completed','scored_samples','horizontal_rmse_cm','depth_rmse_cm','yaw_rmse_deg','stop_reason'];document.getElementById('table').innerHTML='<table><tr>'+keys.map(k=>'<th>'+k+'</th>').join('')+'</tr>'+D.rows.map(r=>'<tr>'+keys.map(k=>'<td>'+(typeof r[k]==='number'?r[k].toFixed(3):(r[k]??'—'))+'</td>').join('')+'</tr>').join('')+'</table>';function plot(key,title,unit){let e=document.createElement('div');e.className='chart';document.getElementById('plots').append(e);let traces=D.curves.map(c=>({name:c.label,x:key==='path'?c.x:c.t,y:key==='path'?c.y:c[key],mode:'lines'}));if(key==='path'&&D.curves.length)traces.push({name:'Reference',x:D.curves[0].ref_x,y:D.curves[0].ref_y,line:{dash:'dash',color:'black'}});Plotly.newPlot(e,traces,{title,xaxis:{title:key==='path'?'World x / m':'参考时钟 / s'},yaxis:{title:unit},legend:{orientation:'h'}},{responsive:true});}plot('path','世界坐标路径','World z / m');plot('error_cm','水平路径误差','cm');plot('depth','深度','m');plot('roll','Roll','deg');plot('pitch','Pitch','deg');plot('yaw_error','Yaw误差','deg');plot('bias_norm','在线偏置范数','normalized');</script>'''
        if plan.get('profile') in ('fossen_full_g1_line','fossen_full_eight_percent_g1_line','fossen_g1_dkuc_line'):
            html=html.replace('五方法折线闭环','Fossen 与全量 G1 直线闭环').replace(
                '同一世界坐标折线：五方法闭环对比','同一直线：Fossen 与全量 G1 各两次往返').replace(
                '深度0.6 m，20Hz，峰值参考速度0.04 m/s。下潜及接近共同起点不计入跟踪指标。',
                f'深度{plan["depth_m"]:.2f} m，20Hz，单程1 m，峰值参考速度{plan["peak_speed_mps"]:.3f} m/s，各两次往返。到深度且视觉稳定后捕获共同起点与航向；下潜不计入跟踪指标。中间保持水下，自动切换，不使用在线补偿。')
            if plan.get('reference_profile'):
                rp=plan['reference_profile']
                html=html.replace('</h1>','</h1><p>参考轨迹：平滑加速 '+
                    f'{rp["acceleration_duration_sec"]:.1f} s → 恒速 {rp["cruise_speed_mps"]:.2f} m/s '+
                    f'持续 {rp["cruise_duration_sec"]:.1f} s → 平滑减速 {rp["deceleration_duration_sec"]:.1f} s；'+
                    '端点无额外停留，然后反向。以上是参考速度，实测反馈来自 EKF。</p>',1)
        if plan.get('profile')=='fossen_full_eight_percent_g1_line':
            html=html.replace('Fossen 与全量 G1 直线闭环','Fossen、全量与8% G1直线闭环').replace(
                '同一直线：Fossen 与全量 G1 各两次往返','同一直线：Fossen、全量 G1、8% G1 各两次往返')
            html=html.replace('</h1>','</h1><p>8% 模型：seed281，1497 条转移，1200 步训练；全量模型 4800 步训练。此对照同时存在训练数据量和训练预算差异。</p>',1)
        if plan.get('profile')=='fossen_g1_dkuc_line':
            html=html.replace('Fossen 与全量 G1 直线闭环','Fossen、G1 与 DKUC 直线闭环').replace(
                '同一直线：Fossen 与全量 G1 各两次往返','同一直线：Fossen → Fossen＋G1 → DKUC，各两次往返')
            html=html.replace('</h1>','</h1><p>G1 与 DKUC 使用同一批全量训练数据、seed281、各 4800 次更新；DKUC 学习完整动力学，预测不叠加 Fossen。</p>',1)
        if plan.get('profile')=='fossen_feedback_diagnostic':
            html=html.replace('五方法折线闭环','Fossen 状态反馈验证').replace(
                '同一世界坐标折线：五方法闭环对比','纯 Fossen：状态反馈修复验证').replace(
                '深度0.6 m，20Hz，峰值参考速度0.04 m/s。下潜及接近共同起点不计入跟踪指标。',
                f'深度{plan["depth_m"]:.2f} m，20 Hz，单程1 m，参考速度{plan["peak_speed_mps"]:.2f} m/s，两次往返。下潜后捕获起点与航向，下潜不计分。使用低延迟水平 EKF；本轮不切换 G1。')
        html=html.replace('__LIB__',library.read_text().replace('</script','<\\/script')).replace('__DATA__',payload)
        (session/'comparison.html').write_text(html)
    return report


def latest_control(path):
    if not path.exists():return None
    with path.open('rb') as stream:
        stream.seek(max(0,path.stat().st_size-100000));lines=stream.read().splitlines()
    for line in reversed(lines):
        try:return json.loads(line)
        except json.JSONDecodeError:pass
    return None


def run_continuous(session,plan):
    folder=session/'continuous'
    if folder.exists():raise RuntimeError('Continuous trial already exists; preserve it and use a new session')
    command=list(plan['arms'][0]['command'])
    command[command.index('--output')+1]=str(folder)
    command+=['--comparison-sequence',str(session/'comparison_plan.json')]
    write(session/'continuous_execution.json',dict(command=command,
        first_start='operator R then physical Start',switching='continuous enabled; no per-method restart',
        heading='captured at first Start, held for all five methods'))
    with (session/'continuous_console.log').open('w') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
        while process.poll() is None:
            row=latest_control(folder/'control.jsonl')
            write(session/'progress.json',dict(status='running' if row and row.get('armed') else 'disabled',
                controller_pid=process.pid,reason=None if row is None else row.get('status'),
                sequence=None if row is None else row.get('comparison_sequence')))
            time.sleep(1.)
        code=process.returncode
    summarize(session)
    last=latest_control(folder/'control.jsonl')
    done=bool(code==0 and normal_completion(folder) and last and (last.get('comparison_sequence') or {}).get('completed'))
    write(session/'progress.json',dict(status='all_five_completed' if done else 'stopped_requires_review',
        exit_code=code,reason=None if last is None else last.get('status')))
    if not done:raise RuntimeError('Continuous trial stopped; no automatic retry or skipping')


def run(session,continuous=False):
    plan=json.loads((session/'comparison_plan.json').read_text())
    for source,sha in plan['source_sha256'].items():
        if digest(Path(source))!=sha:raise ValueError('Frozen comparison source changed: '+source)
    if continuous:return run_continuous(session,plan)
    for arm in plan['arms']:
        folder=session/arm['id']
        if folder.exists():
            if normal_completion(folder):continue
            raise RuntimeError('Existing incomplete attempt requires review: '+str(folder))
        else:
            automatic='--continue-after' in arm['command']
            if automatic:
                from comparison_continuation import verify_predecessor
                verify_predecessor(Path(arm['command'][-1]),json.loads((session/'polyline_config.json').read_text()))
            write(session/'progress.json',dict(arm=arm['id'],label=arm['label'],status='waiting_for_automatic_continuation' if automatic else 'waiting_for_operator_R_Start'))
            print('OPEN '+arm['label']+(' — 自动接续，Start 随时停用。' if automatic else ' — 按 R 核对，实体 Start 启动。'),flush=True)
            with (session/f'{arm["id"]}_console.log').open('w') as log:
                process=subprocess.Popen(arm['command'],stdout=log,stderr=subprocess.STDOUT)
                code=process.wait()
        summarize(session)
        if code or not normal_completion(folder):
            write(session/'progress.json',dict(arm=arm['id'],status='stopped_requires_review',exit_code=code))
            raise RuntimeError('Trial did not complete normally; no automatic advance')
        print('COMPLETE '+arm['label']+'，推进器已停用；准备下一组。',flush=True)
    write(session/'progress.json',dict(status='all_five_completed'))
    print('ALL FIVE COMPLETE '+str(session/'comparison.html'),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,required=True)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare',action='store_true')
    action.add_argument('--run',action='store_true')
    action.add_argument('--summarize',action='store_true')
    action.add_argument('--authorize-continuation',action='store_true')
    parser.add_argument('--continuous',action='store_true',help='Run all five methods in one enabled controller, first Start only')
    args=parser.parse_args();session=args.session.resolve()
    if not session.is_relative_to(WORKSPACE):parser.error('Session must stay inside workspace')
    if args.prepare:prepare(session)
    elif args.run:run(session,args.continuous)
    elif args.authorize_continuation:authorize_continuation(session)
    else:print(json.dumps(summarize(session),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
