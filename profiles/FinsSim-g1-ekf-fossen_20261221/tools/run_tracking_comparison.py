#!/usr/bin/env python3
"""Prepare/check/run/report paired Fossen/G1 line and figure-eight experiments.

prepare and check are offline. Only the explicit run action starts a controller;
its physical Start is still required to enable the vehicle.
"""
from __future__ import annotations

import argparse
import html
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parent
sys.path.insert(0,str(WORKSPACE/'Underwater-Adaptive-Dynamics/src'))

import numpy as np
from continuous_comparison import ContinuousComparison
from fossen_mpc import ForceMap, control_nominal, LINEAR_SPEED_LIMIT_MPS
from repeated_tracking import RepeatedTrackingTrajectory, SpeedProfile, trial_schedule, tracking_schedule, TCST_PROFILE
from run_line_comparison import MODEL, EXPECTED_MODEL, digest, write
from trajectory_dashboard import euler_ros
from control_log_storage import LOCAL_LOG_ENV, prepare_local_logs, archive_local_logs


def paper_static_settings(plan, session, sources):
    """Use the same mapping and depth protection as the MPC paper sessions."""
    import tcst_tracking
    command=plan['command']
    if '--disable-vision-hold-depth-stop' in command:
        command.remove('--disable-vision-hold-depth-stop')
    mapping=session/'xbox.json'
    write(mapping,tcst_tracking.XBOX)
    if '--mapping' in command:
        command[command.index('--mapping')+1]=str(mapping)
    else:
        command.extend(['--mapping',str(mapping)])
    plan.update(paper_static=True,xbox=True,
                historical_guard_note='Same depth stop and Xbox mapping as paired MPC')
    sources.extend([mapping,Path(tcst_tracking.__file__),*tcst_tracking.sources()])


def prepare(session,repeats=10,*,include_online=False,reference_session=None,record_passively=False,resume_from=None,
            multistep_depth_bias=False,core_logs_only=False,payload_condition=None,routes=None,tcst=None,
            xbox=False,paper_pair=None):
    if xbox and not tcst:raise ValueError('Xbox option requires a new TCST session')
    if tcst is not None:
        if (tcst not in ('paired','only') or payload_condition is None or record_passively
                or reference_session or multistep_depth_bias or resume_from or include_online):
            raise ValueError('Choose TCST with explicit payload and no other experiment profile or recorder')
        import tcst_tracking
        reference_session=tcst_tracking.REFERENCE
        include_online=core_logs_only=True
    if payload_condition not in (None,'no_extra_mass','unknown_added_mass'):
        raise ValueError('Unknown payload condition')
    if core_logs_only and record_passively:
        raise ValueError('Core-only task cannot launch the auxiliary recorder')
    if multistep_depth_bias:
        if resume_from is not None or reference_session is None:
            raise ValueError('New multi-step trial requires a historical reference and no resume')
        include_online=True
    if not session.resolve().is_relative_to(WORKSPACE.resolve()):raise ValueError('Session outside workspace')
    if session.exists():raise FileExistsError('Preserve previous experiments; choose a new session')
    resume=None;parent_plan=None;resume_sources=[]
    if resume_from is not None:
        parent=Path(resume_from).resolve()
        if not parent.is_relative_to(WORKSPACE.resolve()):raise ValueError('Resume parent outside workspace')
        parent_plan=json.loads((parent/'comparison_plan.json').read_text())
        if parent_plan['profile']==TCST_PROFILE:
            import tcst_tracking
            tcst=parent_plan['tcst']
            if paper_pair is not None and paper_pair!=parent_plan.get('paper_pair'):
                raise ValueError('Cannot change paper batch during resume')
            paper_pair=parent_plan.get('paper_pair')
            xbox=parent_plan.get('xbox',False)
            tcst_tracking.validate(parent_plan,parent,.05)
            if record_passively:raise ValueError('Cannot change TCST recording scope')
        inherited_routes=parent_plan.get('routes',['line','figure8'])
        if routes is not None and list(routes)!=inherited_routes:
            raise ValueError('Cannot change routes during resume; prepare a new experiment')
        routes=inherited_routes
        inherited_payload=parent_plan.get('payload_condition')
        if payload_condition is not None and payload_condition!=inherited_payload:
            raise ValueError('Cannot change payload condition during resume; prepare a new experiment')
        payload_condition=inherited_payload
        core_logs_only=core_logs_only or parent_plan.get('core_logs_only',False)
        multistep_depth_bias=parent_plan['profile']=='g1_multistep_depth_repeated_tracking'
        parent_arms=tracking_schedule(parent_plan)
        events=parent/'continuous/sequence_events.jsonl'
        completed=[json.loads(line)['completed_arm'] for line in events.read_text().splitlines() if line.strip()]
        if completed!=[a['id'] for a in parent_arms[:len(completed)]]:
            raise ValueError('Resume requires a completed prefix; no skipped trials')
        heading=parent/'continuous/initial_heading.json'
        resume=dict(parent_session=str(parent),parent_plan_sha256=digest(parent/'comparison_plan.json'),
            parent_events_sha256=digest(events),parent_heading_sha256=digest(heading),
            completed_prefix_ids=parent_plan.get('resume',{}).get('completed_prefix_ids',[])+completed,
            heading_unity_rad=json.loads(heading.read_text())['yaw_unity_rad'],
            restart='manual Start; restart first incomplete trial from its entrance; retain interrupted attempt',
            statistical_limitation='manual restart after interruption; session/environment discontinuity must be reported')
        old_limit=parent_plan.get('linear_speed_guard_mps',.20)
        if old_limit!=LINEAR_SPEED_LIMIT_MPS:
            resume['runtime_changes']=dict(linear_speed_guard_mps=dict(before=old_limit,after=LINEAR_SPEED_LIMIT_MPS,
                reason='operator requested 0.5 m/s protection threshold on all trajectory modes'))
        repeats=parent_plan['repeats'];include_online=parent_plan['online'];reference_session=parent
        record_passively=record_passively or bool(parent_plan.get('passive_recording'))
        if core_logs_only:record_passively=False
        resume_sources=[parent/'comparison_plan.json',events,heading,parent/'state_fusion.yaml']
    import yaml
    from camera_collection_region import CameraRegion
    region_source=ROOT/'ros2_ws/runtime/fossen_collection/white_boundary_preview_20261102/region.json'
    old=json.loads(region_source.read_text())
    region=CameraRegion(depth=.6,roi_pixels=old['roi_pixels'],center_roi=True,bottom_inset=.1)
    description=region.describe()
    inset=.02
    route_span=region.upper-region.lower-2*inset
    config=dict(depth_m=.6,speed_mps=.1,transfer_speed_mps=.05,
        line_distance_m=float(route_span[0]),line_world_axis=0,
        figure8_amplitudes_m=(route_span/2).tolist(),center_world_xy_m=((region.lower+region.upper)/2).tolist(),
        world_lower_xy_m=region.lower.tolist(),world_upper_xy_m=region.upper.tolist(),
        boundary_world_xy_m=description['center_boundary_world_xy_m'],
        reference_inset_from_world_rectangle_m=inset,
        reference_frame='pool_world_ROS_XY; Unity internal x,z; fixed geometry independent of vehicle yaw',
        bottom_inset_world_y_m=.1,heading='captured once after depth and fresh visual EKF stable',
        reference_margin='routes inside the white ROI; no actual/predicted center boundary stop')
    reference_sources=[]
    if reference_session is not None:
        reference_session=Path(reference_session).resolve()
        if not reference_session.is_relative_to(WORKSPACE.resolve()):raise ValueError('Reference session outside workspace')
        reference_config=reference_session/'tracking_config.json'
        config=json.loads(reference_config.read_text())
        description=json.loads((reference_session/'region.json').read_text())
        if config['depth_m']!=.6 or config['speed_mps']!=.1:raise ValueError('Reference experiment conditions differ')
        reference_sources=[reference_config,reference_session/'region.json',reference_session/'comparison_plan.json']
    trajectory=RepeatedTrackingTrajectory(config)
    arms=trial_schedule(repeats,include_online=include_online,online_only=multistep_depth_bias,routes=routes,tcst=tcst,paper_pair=paper_pair)
    if resume:
        validation=dict(parent_plan,resume=resume)
        arms=tracking_schedule(validation)
    if multistep_depth_bias:
        for a in arms:a['label']=a['label'].replace('在线 bias','多步深度 bias（λ=0.25）')
    parameters=WORKSPACE/'Underwater-Adaptive-Dynamics/configs/finssim_fossen.json'
    nominal=control_nominal(json.loads(parameters.read_text()))
    model=json.loads(MODEL.read_text())
    if digest(MODEL)!=EXPECTED_MODEL or model['nominal']!=nominal or model['sampleDt']!=.1:
        raise ValueError('Frozen G1/nominal identity mismatch')
    for a in arms:
        if a['model']:a['model_sha256']=EXPECTED_MODEL
    session.mkdir(parents=True);(session/'models').mkdir()
    shutil.copy2(MODEL,session/'models/full_data.json')
    write(session/'tracking_config.json',config);write(session/'region.json',description)
    # Same observer contract as the preceding real-robot comparisons. Copying
    # the profile does not restart any node or modify the active observer.
    fusion=ROOT/'ros2_ws/src/state_estimation/config/state_fusion.yaml'
    observer=yaml.safe_load(fusion.read_text())
    observer['state_fusion']['ros__parameters'].update(vision_hold_timeout_sec=10.,
        ekf_horizontal_acceleration_noise=1.,ekf_horizontal_position_noise=.0001)
    if resume or multistep_depth_bias or tcst:
        if not resume:parent_plan=json.loads((reference_session/'comparison_plan.json').read_text())
        if nominal!=parent_plan['nominal']:raise ValueError('Resumed nominal differs from parent')
        observer=yaml.safe_load((reference_session/'state_fusion.yaml').read_text())
        if digest(reference_session/'models/full_data.json')!=('e4150201652248eda3d6334863b13bb8068c7a1945bf22a1a087ba05d054606c' if tcst and not resume else EXPECTED_MODEL):
            raise ValueError('Resumed model differs from parent')
    (session/'state_fusion.yaml').write_text(yaml.safe_dump(observer,allow_unicode=True,sort_keys=False))
    if tcst:shutil.copy2(tcst_tracking.FUSION,session/'state_fusion.yaml')
    sources=[Path(__file__),parameters,MODEL,MODEL.with_name('training.json'),region_source,
        session/'tracking_config.json',session/'state_fusion.yaml',session/'region.json',
        ROOT/'ros2_ws/src/hardware_bridge/config/pid_thrust_calibration.json',
        ROOT/'ros2_ws/src/hardware_bridge/config/mpc_joystick_mapping.json',
        ROOT/'ros2_ws/src/perception/calibration/rgb_camera.yaml',
        ROOT/'ros2_ws/src/state_estimation/config/state_fusion_extrinsics.yaml',
        ROOT/'ros2_ws/src/state_estimation/config/pool_world.yaml',
        ROOT/'ros2_ws/src/perception/config/refractive_apriltag_rgb.yaml',
        ROOT/'ros2_ws/scripts/run_fossen_mpc.sh',ROOT/'ros2_ws/scripts/run_ros2_uv.sh']
    sources += [ROOT/'tools'/name for name in ('repeated_tracking.py','continuous_comparison.py',
        'fossen_mpc_teleop.py','fossen_mpc.py','fossen_mpc_kernel.cpp','g1_mpc.py','dkuc_mpc.py',
        'mpc_runtime.py','collection_recording.py','rosbag_batch_writer.py','dynamics_thrust.py','export_dynamics_training.py')]
    sources += list((WORKSPACE/'Underwater-Adaptive-Dynamics/src/finshybrid').glob('*.py'))
    sources += [ROOT/'ros2_ws/src/state_estimation/state_estimation'/name for name in
        ('state_fusion_node.py','filters.py','history.py','sensor_dispatch.py','runtime_diagnostics.py')]
    sources += reference_sources
    sources += resume_sources
    if tcst:
        sources += tcst_tracking.sources()+[reference_session/'continuous/initial_heading.json']
        if xbox:
            write(session/'xbox.json',tcst_tracking.XBOX)
            sources.append(session/'xbox.json')
    if multistep_depth_bias:
        sources += [ROOT/'tools'/name for name in ('multistep_bias.py','multistep_bias_kernel.cpp')]
        sources += [reference_session/'continuous/initial_heading.json']
    if include_online:
        sources += [WORKSPACE/'Underwater-Adaptive-Dynamics'/name for name in
            ('docs/methodology.md','reference/native/de83_online.cs.txt','tests/fixtures/bias_replay.json')]
    if record_passively:
        sources += [WORKSPACE/'hardware_experiment_data'/name for name in ('recorder.py','record.sh','vehicle.json')]
    frozen=session/'frozen_sources';frozen.mkdir()
    for i,p in enumerate(sources):shutil.copy2(p,frozen/f'{i:02d}_{p.name}')
    command=[str(ROOT/'ros2_ws/scripts/run_fossen_mpc.sh'),'--send','--trajectory','repeated',
        '--tracking-config',str(session/'tracking_config.json'),
        '--comparison-sequence',str(session/'comparison_plan.json'),'--method','fossen',
        '--params',str(parameters),'--control-hz','20','--dive-depth','.6','--dive-stable-time','2',
        '--dive-timeout','60','--vision-hold-timeout','10','--throttle-limit','.18',
        '--exit-after-trajectory','--output',str(session/'continuous')]
    if not core_logs_only:command += ['--record-sensors','--record-images']
    if tcst:
        command += ['--dive-depth-tolerance','.10']
        if xbox:command += ['--mapping',str(session/'xbox.json')]
    if multistep_depth_bias:
        # Retain the explicitly commissioned settings of the added-mass run.
        command += ['--dive-depth-tolerance','.10','--disable-vision-hold-depth-stop']
    scored=sum(2*trajectory.line_profile.duration if arm['route']=='line' else trajectory.eight_profile.duration for arm in arms)
    # Estimate transfers from a centered initial vehicle. A different initial
    # position or visual fallback can extend the actual wall time.
    transfer=0.;previous=trajectory.center
    for arm in arms:
        entrance=trajectory.a if arm['route']=='line' else trajectory.center
        distance=float(np.linalg.norm(entrance-previous))
        if distance>1e-12:transfer+=SpeedProfile(distance,trajectory.transfer_speed).duration
        previous=entrance
    total=scored+transfer
    estimated_minutes=[int(np.floor((total+60)/60)),int(np.ceil((total*1.15+120)/60))]
    plan=dict(profile='g1_multistep_depth_repeated_tracking' if multistep_depth_bias else
              'fossen_g1_bias_repeated_tracking' if include_online else 'fossen_g1_repeated_tracking',repeats=repeats,
        routes=['line','figure8'] if routes is None else list(routes),arms=arms,nominal=nominal,
        control_hz=20,prediction_dt_sec=.1,depth_m=.6,online=include_online,
        core_logs_only=core_logs_only,
        payload_condition=payload_condition,
        recording_scope=('core control/state/reference/bias/solver/MCU output JSON logs only; no auxiliary ROS bag or image archive'
                         if core_logs_only else 'core task logs and sensor/image ROS bag'),
        linear_speed_guard_mps=LINEAR_SPEED_LIMIT_MPS,
        reference_session=None if reference_session is None else str(reference_session),
        geometry_identical_to_reference=bool(reference_session is not None),
        passive_recording=(dict(launcher=str(WORKSPACE/'hardware_experiment_data/record.sh'),
            data_root=str(WORKSPACE/'hardware_experiment_data/sessions'),label=session.name,
            failure_policy='log recording error only; never alter vehicle/control state',
            lifecycle='start after controller creates its directory, stop only recorder after experiment exits') if record_passively else None),
        online_policy=(dict(implementation='finshybrid.bias.BiasUpdater; unchanged simulation reference',
            dimensions=6,period_ns=100_000_000,window=40,minimum_samples=20,forgetting=.98,
            gain=.2,bias_norm_bound=.25,per_update_norm_bound=.01,
            source='zero-bias one-step innovation from completed actual MCU-output interval integral',
            reset='zero bias/history at every online trial entry; no learning carried across repetitions',
            transfer='transfer belongs to the new trial; adaptation may begin during transfer when visual MPC is valid',
            gap='clear residual window and grid, retain bias within trial; never bridge missing states/outputs',
            scoring='all valid scored tracking ticks, including initial online warmup; never select accepted-bias-only ticks',
            horizon='fixed bias throughout a solve; no network/A/B/C/D update') if include_online else None),
        horizontal_tracking_error_stop=False,
        required_observer=dict(horizontal_process_model='continuous_white_acceleration',
            horizontal_acceleration_noise=1.,horizontal_position_noise=.0001),
        fusion_params_file=str(session/'state_fusion.yaml'),
        scored_reference_duration_sec=scored,estimated_transfer_duration_sec=transfer,
        total_reference_duration_sec=total,estimated_wall_minutes=estimated_minutes,
        duration_estimate_assumption='initial position at white-box center; additional visual fallback extends wall time',
        switches='no disable, no ascent, no repeated dive; actual MCU force warm start; continuous reference entrance',
        first_start='operator R preview then one physical Start; Start or stick input stops whole sequence',
        completion='disable at the end of all trials; require fresh all-zero MCU feedback before normal exit',
        faults='sensor/control faults stop whole sequence; diagnostic bag faults warn and mark incomplete; no auto retry/skip/rearm',
        scoring='one line out-and-back or one figure-eight loop; exclude dive, transfers and visual fallback; keep interruptions',
        statistical_unit='10 paired within-session rounds; not ten independent environments',
        tracking_config_sha256=digest(session/'tracking_config.json'),
        source_sha256={str(p):digest(p) for p in sources},command=command)
    if resume:
        plan['resume']=resume
        if core_logs_only!=parent_plan.get('core_logs_only',False):
            resume.setdefault('runtime_changes',{})['auxiliary_recording']=dict(before=True,after=False,
                reason='operator requested core task logs only; stop auxiliary sensor/image collection')
        plan['statistical_unit']='paired rounds spanning interrupted/resumed sessions; report session discontinuity'
    if multistep_depth_bias:
        plan['online_policy'].update(update_method='multistep_depth',depth_weight=.25,
            implementation='multistep_bias.MultiStepBiasUpdater',horizons=[1,5,8],
            maximum_anchors=8,anchor_age_stride_steps=4,depth_scale_m=.02,
            angle_scale_rad=.1,angle_weight=.2,regularization_amplitude=.05,
            regularization_change=.5,relative_fit_guard=.05,
            source='completed state/input windows; joint six-velocity, depth-increment and angle residuals')
        plan['fixed_heading_unity_rad']=json.loads((reference_session/'continuous/initial_heading.json').read_text())['yaw_unity_rad']
        plan['statistical_unit']=f'{repeats} new trials per route versus historical reference trials; exploratory cross-session comparison, not independent environmental replicates'
        if resume:
            plan['online_policy']=dict(parent_plan['online_policy'])
            plan['statistical_unit']+='; interrupted and resumed sessions must be disclosed'
    if tcst:
        plan.update(profile=TCST_PROFILE,tcst=tcst,xbox=xbox,online_policy=tcst_tracking.policy(),
            fixed_heading_unity_rad=json.loads((reference_session/'continuous/initial_heading.json').read_text())['yaw_unity_rad'],
            statistical_unit=('within-round paired comparisons' if tcst=='paired' else 'historical controls only'))
        plan['required_observer'].update(tcst_tracking.VERTICAL)
        if paper_pair is not None:plan['paper_pair']=paper_pair
        tcst_tracking.validate(plan,session,.05)
    if payload_condition=='no_extra_mass':
        plan['payload_note']='Remove only the additional experimental mass; retain original vehicle configuration. Physical removal must be confirmed before starting; no model/MPC retuning.'
    write(session/'comparison_plan.json',plan)
    preview(session,trajectory,arms)
    return plan


def load(session):
    plan=json.loads((session/'comparison_plan.json').read_text())
    if plan['profile'] not in (TCST_PROFILE,'fossen_g1_repeated_tracking','fossen_g1_bias_repeated_tracking',
                                'g1_multistep_depth_repeated_tracking','krbf_repeated_tracking','smc_repeated_tracking','pid_repeated_tracking'):raise ValueError('Wrong comparison profile')
    for p,expected in plan['source_sha256'].items():
        if digest(Path(p))!=expected:raise ValueError('Source changed after freeze: '+p)
    config=session/'tracking_config.json'
    if digest(config)!=plan['tracking_config_sha256']:raise ValueError('Tracking geometry hash mismatch')
    fm=ForceMap(json.loads((ROOT/'ros2_ws/src/hardware_bridge/config/pid_thrust_calibration.json').read_text()),.18)
    return plan,fm,ContinuousComparison(session/'comparison_plan.json',plan['nominal'],fm,.05),RepeatedTrackingTrajectory(
        json.loads(config.read_text()),heading_unity_rad=plan.get('resume',{}).get('heading_unity_rad',plan.get('fixed_heading_unity_rad')))


def check(session):
    plan,fm,sequence,line=load(session)
    state=np.r_[line.center[0],-.6,line.center[1],0.,-3.1,0.,np.zeros(6)]
    line.select_trial(sequence.current);line.plan(state,from_preparation=True)
    sequence.warmup(state);sequence.begin()
    previous=None;checks=[]
    for index in range(len(sequence.arms)):
        arm=sequence.current
        if index:
            line.select_trial(arm)
            np.testing.assert_allclose(line.point(0.)[0],previous,atol=1e-12)
            np.testing.assert_allclose(line.point(0.)[1],0.,atol=1e-12)
        line.reset(state,require_stationary=False)
        # Evaluate geometry, depth and speed over the COMPLETE reference,
        # plus representative MPC solves in entrance, cruise and reversal.
        times=np.linspace(0,line.duration,max(300,int(line.duration*20)))
        states=np.array([line.reference(t)[0] for t in times])
        xy=states[:,[0,2]]
        assert np.all(xy>=line.lower-1e-10) and np.all(xy<=line.upper+1e-10)
        np.testing.assert_allclose(states[:,1],-.6,atol=0)
        np.testing.assert_allclose(states[:,4],line.yaw,atol=0)
        assert np.max(np.linalg.norm(states[:,6:9],axis=1))<=.10000001
        if plan['profile']!=TCST_PROFILE:
            arm['mpc'].budget=10.  # legacy geometry checks only
        bias_probe=None
        if arm['online'] is not None:
            np.testing.assert_array_equal(arm['plant'].bias,np.zeros(6))
            assert arm['online'].online.tick==0
            # Exercise the same solver with a nonzero, fixed six-dimensional
            # correction. This is an offline probe, never a deployed bias value.
            bias_probe=[.004,-.003,.002,-.002,.003,-.001]
            arm['plant'].bias[:]=bias_probe
        samples=[]
        for fraction in (.15,.5,.85):
            t=line.approach_duration+line.scored_duration*fraction
            x=line.reference(t)[0]
            refs=np.array([line.reference(t+(j+1)*.1)[0] for j in range(8)])
            arm['mpc'].reset()
            throttle,info=arm['mpc'].solve(x,refs)
            assert np.isfinite(throttle).all() and max(abs(throttle))<=.18
            assert info['cost']<=info['warm_start_cost']+1e-8
            samples.append(info['elapsed_sec']*1000)
        checks.append(dict(id=arm['id'],route=arm['route'],repeat=arm['repeat'],
            scored_duration_sec=line.scored_duration,transfer_duration_sec=line.approach_duration,
            maximum_speed_mps=float(np.max(np.linalg.norm(states[:,6:9],axis=1))),solve_ms=samples,
            offline_nonzero_bias_probe=bias_probe))
        previous=line.point(line.duration)[0]
        assert sequence.advance()==(index<len(sequence.arms)-1)
    report=dict(hardware_dispatch=False,status='offline_checks_passed',trials=len(checks),
        counts={f'{m}/{r}':sum(a['method']==m and a['route']==r for a in plan['arms'])
                for m in dict.fromkeys(a['method'] for a in plan['arms']) for r in ('line','figure8')},
        reference_continuous=True,world_geometry_valid=True,checks=checks,
        scored_seconds=sum(r['scored_duration_sec'] for r in checks),
        entrance_and_transfer_seconds=sum(r['transfer_duration_sec'] for r in checks),
        closed_loop_validated=False)
    report['plan_sha256']=digest(session/'comparison_plan.json')
    write(session/'offline_check.json',report)
    return report


def preview(session,trajectory,arms):
    lower,upper=trajectory.lower,trajectory.upper
    scale=min(850/(upper[0]-lower[0]),380/(upper[1]-lower[1]))
    center=(lower+upper)/2
    def svg_point(p):return [475+(p[0]-center[0])*scale,250-(p[1]-center[1])*scale]
    def points(data):return ' '.join(f'{x:.3f},{y:.3f}' for x,y in map(svg_point,data))
    curve=trajectory.curve(np.linspace(0,2*np.pi,1000))
    polygon=trajectory.config['boundary_world_xy_m']
    schedule=''.join(f'<tr><td>{a["trial"]}</td><td>{a["repeat"]}</td><td>{html.escape(a["label"])}</td></tr>' for a in arms)
    plan=json.loads((session/'comparison_plan.json').read_text())
    span=2*trajectory.half;minutes=plan['estimated_wall_minutes']
    inset_cm=trajectory.config.get('reference_inset_from_world_rectangle_m',0)*100
    method_title='Fossen / 全量 G1 / 全量 G1＋在线 bias' if plan['online'] else 'Fossen / G1'
    online_note=('<p>在线组使用仿真参考实现的六维归一化速度 bias：100 ms 更新、40 样本窗口、至少 20 个区间、遗忘因子 0.98。每段在线试验独立归零；转场属于新段，可在有效视觉 MPC 时更新；正式评分保留在线预热过程。冻结网络权重与 Fossen 参数，控制和轨迹参数在三组之间一致。</p>' if plan['online'] else '')
    if plan['profile']=='krbf_repeated_tracking':
        method_title='KRBF 全动力学 MPC / '+('无附加质量' if plan['payload_condition']=='no_extra_mass' else '未知附加质量')
        online_note='<p>使用与全量 G1 相同的实机训练/验证数据拟合高斯 RBF 字典 EDMDc；独立验证集八步误差选择固定模型。预测不叠加 Fossen 或在线 bias，沿用统一 MPC 求解器、代价、约束与执行链路。模型为 100 ms 离散步长，上位机以 20 Hz 重规划；两种载荷工况使用同一冻结模型和控制参数。</p>'
    if plan['profile']=='smc_repeated_tracking':
        method_title='SMC / '+('无附加质量' if plan['payload_condition']=='no_extra_mass' else '未知附加质量')
        online_note='<p>采用固定滑模增益、机体系姿态误差和带约束的静态推力分配。两种载荷使用相同控制参数。</p>'
    if plan['profile']=='pid_repeated_tracking':
        method_title='PID / '+('无附加质量' if plan['payload_condition']=='no_extra_mass' else '未知附加质量')
        online_note='<p>采用标称前馈 PID、机体系姿态误差和带约束的静态推力分配。两种载荷使用相同控制参数。</p>'
    if plan['profile']=='g1_multistep_depth_repeated_tracking':
        method_title='G1＋多步深度 bias（λ=0.25）'
        online_note=f'<p>本轮仅执行新方法：直线往返和八字各 {plan["repeats"]} 次，共 {len(arms)} 组；在100 ms完成区间上，以1/5/8步速度、姿态和深度增量拟合六维bias，深度权重0.25，保留范数0.25和单次变化0.01上限。每条路线独立归零，正式评分包含预热；固定载荷、Fossen/G1、参考路径和航向，与历史附加质量实验进行探索性跨场次对照。</p>'
        if plan.get('routes')==['figure8']:
            online_note=online_note.replace(f'直线往返和八字各 {plan["repeats"]} 次',f'八字 {plan["repeats"]} 次，不执行直线')
            method_title+=' / 八字补测'
        if plan.get('payload_condition')=='no_extra_mass':
            method_title+=' / 无额外附加质量'
            online_note=online_note.replace('固定载荷、Fossen/G1、参考路径和航向，与历史附加质量实验进行探索性跨场次对照。',
                '本轮为无额外附加质量工况；保持 Fossen/G1、MPC 参数、参考路径、航向和新 bias 参数不变，仅改变实际附加载荷。与历史结果作跨场次对照，不能把载荷变化和环境差异当作算法变化。')
            online_note+='<p class="note">准备阶段不等于确认实物状态：启动前确认额外实验配重已移除，原艇体配重和设备保留；若断过电，须先在空气中重建压力零点。</p>'
    if plan['profile']==TCST_PROFILE:
        group=f"新版 EKF 空载纯 Fossen 三轮预实验" if plan.get('paper_pair') else ('五种 MPC 配对' if plan['tcst']=='paired' else '单方法')
        method_title='TCST 7b / '+group+' / '+plan['payload_condition']
        online_note='<p>固定实机模型和航向，20 Hz 控制，100 ms 模型步长，8 步预测。每回合清零在线补偿，转场允许更新，评分保留预热。启动前核对载荷和外部控制固件。</p>'
    if plan.get('resume'):
        r=plan['resume']
        online_note+=f'<p class="note">断点续跑：保留前 {len(r["completed_prefix_ids"])} 项，从原第 {arms[0]["trial"]} 项 {html.escape(arms[0]["id"])} 整段重跑。保持原航向；中断尝试保留在原目录。下位机复位后的会话差异须在统计中注明。</p>'
    recording_note=('只记录核心控制任务日志：状态、参考、bias、求解与 MCU 最终输出；不启动额外传感器或相机 ROS 录包。'
                    if plan.get('core_logs_only') else '所有回合连续录包并记录图像；下潜、转场、视觉降级单独标记。')
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>{method_title} 连续路线预览</title>
    <style>body{{max-width:1100px;margin:30px auto;font:16px/1.7 sans-serif;background:#eff3f8;color:#183047}}svg{{width:100%;background:#26364a}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccd;padding:7px}}.note{{padding:15px;background:#fff0ce}}</style>
    <h1>{method_title}：直线与八字形连续对照</h1><p class="note">这是离线规划预览，没有连接控制器或使能推进器。共 {len(arms)} 回合。世界坐标几何固定。到达 0.6 m 并确认视觉稳定后，按计划使用固定航向。</p>
    <svg viewBox="0 0 950 500"><polygon points="{points(polygon)}" fill="none" stroke="white" stroke-width="3"/>
    <polyline points="{points(curve)}" fill="none" stroke="#58d2ec" stroke-width="3"/>
    <polyline points="{points([trajectory.a,trajectory.b])}" stroke="#ffba57" stroke-width="4"/>
    <text x="50" y="25" fill="white">世界坐标 XY；白色为原白框，橙色为 {trajectory.distance:.2f} m 直线，蓝色为 {span[0]:.2f} × {span[1]:.2f} m 八字形</text></svg>
    <p>轨迹按白框内接世界坐标矩形生成，向内仅留 {inset_cm:.0f} cm 参考余量；直线沿世界 X 轴横跨长边，八字形覆盖两个方向的范围。深度仍为 0.6 m。</p>
    <p>直线每回合 A→B→A（参考 {2*trajectory.line_profile.duration:.1f} 秒）；八字每回合完整一圈（长 {trajectory.arc[-1]:.2f} m，参考 {trajectory.eight_profile.duration:.1f} 秒）。参考巡航 {trajectory.speed:.2f} m/s、转场 {trajectory.transfer_speed:.2f} m/s，平滑起停，不插入定时停顿。首次手动 Start 后自动接续；中途故障停止全组，不跳过失败回合。总耗时预计 {minutes[0]}–{minutes[1]} 分钟，视觉降级可能延长。</p>
    <p>{recording_note}<a href="comparison_plan.json">冻结实验计划</a> · <a href="tracking_config.json">轨迹参数</a> · <a href="offline_check.json">离线检查</a></p>
    {online_note}
    <table><tr><th>回合</th><th>配对轮次</th><th>方法 / 路线</th></tr>{schedule}</table></html>'''
    (session/'preview.html').write_text(page)


def summarize(session,*,persist=True):
    plan=json.loads((session/'comparison_plan.json').read_text());run=session/'continuous'
    rows=[];events=[]
    for path,target in ((run/'control.jsonl',rows),(run/'sequence_events.jsonl',events)):
        if path.exists():
            for line in path.open():target.append(json.loads(line))
    completed={r['completed_arm'] for r in events};results=[]
    for arm in plan['arms']:
        selected=[r for r in rows if (r.get('comparison_sequence') or {}).get('arm_id')==arm['id']]
        # Score the sampled observation against its same-tick reference. Never
        # score a stale EKF, a transfer, a fallback, or a retained post-stop pose.
        scored=[r for r in selected if r.get('armed') and r.get('control_mode') in ('mpc','smc','pid')
            and r.get('state_valid') and (r.get('comparison_stage') or {}).get('scored')
            and r.get('collection_reference_state_unity')]
        result={k:arm[k] for k in ('id','method','route','repeat','trial','label')}
        faults=[r for r in selected if not r.get('armed')]
        result.update(completed=arm['id'] in completed,started=bool(selected),scored_samples=len(scored),
            stop_reason='completed' if arm['id'] in completed else
                faults[0].get('status') if faults else 'in_progress' if selected else 'not_started',
            fallback_samples=sum(r.get('armed') and r.get('control_mode') in
                ('depth_attitude_hold','vision_recovered_wait_neutral') for r in selected),
            diagnostic_recording_unready_samples=sum(r.get('armed') and not r.get('recording_ready',True) for r in selected))
        if scored:
            x=np.array([r['state_unity'] for r in scored]);ref=np.array([r['collection_reference_state_unity'] for r in scored])
            d=x-ref;d[:,3:6]=np.arctan2(np.sin(d[:,3:6]),np.cos(d[:,3:6]));horizontal=np.linalg.norm(d[:,[0,2]],axis=1)
            result.update(horizontal_rmse_cm=float(np.sqrt(np.mean(horizontal**2))*100),
                horizontal_p95_cm=float(np.percentile(horizontal,95)*100),horizontal_max_cm=float(max(horizontal)*100),
                depth_rmse_cm=float(np.sqrt(np.mean(d[:,1]**2))*100),
                yaw_rmse_deg=float(np.degrees(np.sqrt(np.mean(d[:,4]**2)))),
                roll_pitch_max_deg=float(np.max(abs(np.degrees(euler_ros(x)[:,:2])))),
                solve_ms_median=float(np.median([(r.get('solver') or {}).get('elapsed_sec',0)*1000 for r in scored])))
        if plan.get('profile')==TCST_PROFILE:
            from tcst_tracking import diagnostics
            result.update(diagnostics(selected,scored))
        results.append(result)
    groups=[];pairs=[]
    methods=list(dict.fromkeys(a['method'] for a in plan['arms']))
    for method in methods:
        for route in ('line','figure8'):
            selected=[r for r in results if r['method']==method and r['route']==route]
            successful=[r for r in selected if r['completed'] and 'horizontal_rmse_cm' in r]
            group=dict(method=method,route=route,attempted=sum(r['started'] for r in selected),
                completed=len(successful),planned=len(selected))
            if successful:
                values=[r['horizontal_rmse_cm'] for r in successful]
                group.update(mean_rmse_cm=float(np.mean(values)),median_rmse_cm=float(np.median(values)),
                    sample_std_rmse_cm=float(np.std(values,ddof=1)) if len(values)>1 else None)
                if plan.get('profile')==TCST_PROFILE:
                    for key in ('depth_rmse_cm','yaw_rmse_deg'):
                        values=[r[key] for r in successful]
                        group['mean_'+key]=float(np.mean(values))
                        group['sample_std_'+key]=float(np.std(values,ddof=1)) if len(values)>1 else None
            groups.append(group)
    for repeat in range(1,plan['repeats']+1):
        for route in ('line','figure8'):
            pair=[next((r for r in results if (r['repeat'],r['route'],r['method'])==(repeat,route,m)),None) for m in ('fossen','g1')]
            if any(r is None for r in pair):continue
            if all(r['completed'] and 'horizontal_rmse_cm' in r for r in pair):
                pairs.append(dict(repeat=repeat,route=route,g1_minus_fossen_rmse_cm=pair[1]['horizontal_rmse_cm']-pair[0]['horizontal_rmse_cm']))
            if 'g1_online' in methods:
                online=next((r for r in results if (r['repeat'],r['route'],r['method'])==(repeat,route,'g1_online')),None)
                if online is None:continue
                if online['completed'] and 'horizontal_rmse_cm' in online and all(
                        r['completed'] and 'horizontal_rmse_cm' in r for r in pair):
                    pairs.append(dict(repeat=repeat,route=route,
                        online_minus_fossen_rmse_cm=online['horizontal_rmse_cm']-pair[0]['horizontal_rmse_cm'],
                        online_minus_g1_rmse_cm=online['horizontal_rmse_cm']-pair[1]['horizontal_rmse_cm']))
    report=dict(results=results,groups=groups,paired_differences=pairs,
        all_completed=len(completed)==len(plan['arms']),feedback='EKF estimate, not independent ground truth',
        scoring='completed-only aggregate alongside explicit attempted/completed counts; failures retained',
        repetitions='within one session, not independent environmental replicates')
    if plan.get('profile')==TCST_PROFILE:
        from tcst_tracking import paired_differences
        report.update(tcst_minus_baseline=paired_differences(results),payload_condition=plan['payload_condition'])
    if plan.get('resume'):
        report['resume']=plan['resume']
        report['repetitions']='resumed session; completed parent trials and interrupted attempts remain in parent; do not treat session break as uninterrupted'
    if not persist:return report
    write(session/'results.json',report)
    tables=''.join('<tr>'+''.join(f'<td>{html.escape(str(r.get(k,"—")))}</td>' for k in
        ('trial','label','completed','scored_samples','horizontal_rmse_cm','depth_rmse_cm','stop_reason'))+'</tr>' for r in results)
    (session/'results.html').write_text('<!doctype html><meta charset="utf-8"><title>连续路线实验结果</title><h1>逐回合结果</h1><p>EKF 为观测参考；失败与未开始回合保留。<a href="results.json">完整统计 JSON</a></p><table border="1"><tr><th>回合</th><th>方法</th><th>完成</th><th>N</th><th>水平 RMSE cm</th><th>深度 RMSE cm</th><th>结束原因</th></tr>'+tables+'</table>')
    return report


def run(session):
    load(session)
    if not (session/'offline_check.json').exists():raise ValueError('Run offline check before hardware control')
    checked=json.loads((session/'offline_check.json').read_text())
    if checked.get('status')!='offline_checks_passed':raise ValueError('Offline checks did not pass')
    plan=json.loads((session/'comparison_plan.json').read_text())
    if plan.get('profile') in (TCST_PROFILE,'pid_repeated_tracking') and checked.get('plan_sha256')!=digest(session/'comparison_plan.json'):
        raise ValueError('Offline check belongs to a different frozen plan')
    if plan.get('profile')=='krbf_repeated_tracking':
        live=json.loads((session/'live_shadow.json').read_text())
        if live.get('status')!='live_shadow_passed' or live.get('model_sha256')!=plan['model_sha256']:
            raise ValueError('KRBF needs passed live disabled-output timing qualification with the frozen model')
    if plan.get('profile') in ('smc_repeated_tracking','pid_repeated_tracking'):
        live=json.loads((session/'live_shadow.json').read_text())
        if live.get('status')!='live_shadow_passed' or live.get('plan_sha256')!=digest(session/'comparison_plan.json'):
            raise ValueError('Static controller needs passed live disabled-output timing qualification with the frozen plan')
    if (session/'continuous').exists():raise FileExistsError('Never restart a used session or skip failed trials')
    command=plan['command']
    # PID uses persistent SSD logging; workspace links preserve existing readers.
    env=dict(os.environ,ROS_HOME=str(session/'ros_home'),ROS_LOG_DIR=str(session/'ros_logs'),
             XDG_CACHE_HOME=str(session/'cache'))
    local_root=plan.get('journal_policy',{}).get('local_root')
    if local_root:env[LOCAL_LOG_ENV]=local_root
    console_root=prepare_local_logs(session,('console.log',),local_root=local_root)
    passive=None;passive_log=None;result=None;recording_status=None
    try:
        with (console_root/'console.log').open('w') as log:
            result=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env)
            while result.poll() is None:
                if plan.get('passive_recording') and passive is None and (session/'continuous/manifest.json').exists():
                    passive_log=(session/'passive_recorder.log').open('w')
                    passive=subprocess.Popen(['bash',plan['passive_recording']['launcher'],
                        '--label',session.name,'--controller-run',str(session/'continuous'),
                        '--config-file',str(session/'state_fusion.yaml')],
                        stdout=passive_log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                time.sleep(.25)
    finally:
        if passive is not None:
            if passive.poll() is None:
                # The launcher has a shell/ROS wrapper. Signal its private
                # group so the actual Python recorder receives shutdown too.
                try:os.killpg(passive.pid,signal.SIGINT)
                except ProcessLookupError:pass
                try:passive.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    try:os.killpg(passive.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    try:passive.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try:os.killpg(passive.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                        passive.wait(timeout=5)
            recording_status=dict(pid=passive.pid,exit_code=passive.poll(),
                                  log=str(session/'passive_recorder.log'),controller_stop_requested=False)
            write(session/'passive_recording_process.json',recording_status)
        if passive_log:passive_log.close()
        # Controller has exited and its disable/shutdown sequence has finished.
        # Never perform FUSE archive work while it owns enabled output.
        for directory in (session/'continuous',session):
            try:archive_local_logs(directory)
            except (OSError,ValueError) as exc:
                write(session/'log_archive_error.json',dict(directory=str(directory),error=str(exc),
                    recovery='SSD originals and remaining workspace links retained; do not delete local log storage'))
        summarize(session)
    return result.returncode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','check','run','summarize'))
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=10)
    parser.add_argument('--xbox',action='store_true',help='Verified Xbox SDL Start=7, triggers=2/5')
    parser.add_argument('--tcst',choices=('paired','only'),help='Five paired MPC arms or TCST 7b alone, requires --payload-condition')
    parser.add_argument('--routes',nargs='+',choices=('line','figure8'),help='Routes to run; defaults to both, immutable across resumes')
    parser.add_argument('--include-online',action='store_true',help='Add full-data G1 with unchanged simulation 6D online velocity bias')
    parser.add_argument('--multistep-depth-bias',action='store_true',help='Only run new depth-bias line and figure8 trials; keep historical reference conditions')
    parser.add_argument('--reference-session',type=Path,help='Copy exact frozen geometry from an earlier tracking session')
    parser.add_argument('--record-passively',action='store_true',help='Run the independent workspace recorder alongside the controller')
    parser.add_argument('--core-logs-only',action='store_true',help='Keep task JSON logs; do not run auxiliary sensor/image ROS recording')
    parser.add_argument('--payload-condition',choices=('no_extra_mass','unknown_added_mass'),
                        help='Label actual load condition without changing dynamics/control parameters; immutable across resumes')
    parser.add_argument('--resume-from',type=Path,help='Prepare a new session at the first incomplete parent trial; requires a new manual Start')
    args=parser.parse_args();session=args.session.resolve()
    if args.action=='run':raise SystemExit(run(session))
    if args.action=='prepare':
        plan=prepare(session,args.repeats,include_online=args.include_online,reference_session=args.reference_session,
                     record_passively=args.record_passively,resume_from=args.resume_from,
                     multistep_depth_bias=args.multistep_depth_bias,core_logs_only=args.core_logs_only,
                     payload_condition=args.payload_condition,routes=args.routes,tcst=args.tcst,xbox=args.xbox)
        result=dict(session=str(session),trials=len(plan['arms']),hardware_dispatch=False)
    elif args.action=='check':
        result=check(session);result={k:v for k,v in result.items() if k!='checks'}
    else:result=summarize(session)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
