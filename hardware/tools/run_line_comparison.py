#!/usr/bin/env python3
"""Freeze and run the Fossen -> full-data G1 underwater line comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parent
MODEL=ROOT/'assets/operator.json'
EXPECTED_MODEL='11d6a1f97c9475dfeb76eece7ec0dbb0f0bfcf5ee81e5664c9fb7a3e531cfeae'
LOW_DATA_STUDY=ROOT/'ros2_ws/runtime/g1_mpc/low_data_study_20261105'
EIGHT_PERCENT_MODEL=LOW_DATA_STUDY/'training/p008_seed281/operator.json'
EXPECTED_EIGHT_PERCENT_MODEL='5bfc5a83d248facaa00d61566cffa8b8b1da4c573deb83a24868561258de7a78'
DKUC_STUDY=ROOT/'ros2_ws/runtime/g1_mpc/dkuc_prediction_study_20261106'
DKUC_MODEL=DKUC_STUDY/'reference_models/dkuc/seed281/operator.json'


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def prepare(session,depth=.60,vision_hold_timeout=10.,speed=.04,*,low_lag_fusion=False,
            fossen_only=False,include_eight_percent=False,include_dkuc=False):
    from fossen_mpc import control_nominal
    from continuous_comparison import ComparisonLineTrajectory
    if not session.resolve().is_relative_to(WORKSPACE.resolve()):raise ValueError('Session outside workspace')
    if session.exists():raise FileExistsError('Preserve existing trials; use a new session')
    if sum((fossen_only,include_eight_percent,include_dkuc))>1:
        raise ValueError('Comparison profile conflict')
    if not .225<=depth<=.625 or not .5<=vision_hold_timeout<=15.:
        raise ValueError('Invalid depth or vision hold timing')
    params=WORKSPACE/'Underwater-Adaptive-Dynamics/configs/finssim_fossen.json'
    model=json.loads(MODEL.read_text())
    nominal=control_nominal(json.loads(params.read_text()))
    if digest(MODEL)!=EXPECTED_MODEL or model['nominal']!=nominal or model['sampleDt']!=.1:
        raise ValueError('Full-data model identity, nominal or sampling interval mismatch')
    provenance=None;extra_sources=[]
    dkuc_provenance=None
    if include_dkuc:
        from finshybrid.dkuc import DKUCModel
        DKUCModel(DKUC_MODEL)
        dkuc_training=DKUC_MODEL.with_name('training.json')
        dt=json.loads(dkuc_training.read_text())
        gt=json.loads(MODEL.with_name('training.json').read_text())
        if dt['seed']!=281 or dt['steps']!=4800 or dt['data_sha256']!=gt['data_sha256']:
            raise ValueError('DKUC/G1 training data, seed or budget mismatch')
        dkuc_provenance=dict(model_source=str(DKUC_MODEL),model_sha256=digest(DKUC_MODEL),
            training_sha256=digest(dkuc_training),seed=281,training_steps=dt['steps'],
            selected_step=dt['best_step'],data_sha256=dt['data_sha256'],
            prediction='Full learned velocity and world translation/body SO3 increment; no nominal Fossen')
        extra_sources += [DKUC_MODEL,dkuc_training,ROOT/'tools/dkuc_mpc.py',
            WORKSPACE/'Underwater-Adaptive-Dynamics/src/finshybrid/dkuc.py']
    if include_eight_percent:
        low=json.loads(EIGHT_PERCENT_MODEL.read_text())
        training_path=EIGHT_PERCENT_MODEL.with_name('training.json')
        study_path=LOW_DATA_STUDY/'experiment_plan.json'
        training=json.loads(training_path.read_text());study=json.loads(study_path.read_text())
        record=next(r for r in study['records'] if r['label']=='p008_seed281')
        subset=LOW_DATA_STUDY/'dataset/p008_seed281.npz'
        if (digest(EIGHT_PERCENT_MODEL)!=EXPECTED_EIGHT_PERCENT_MODEL or
            low['nominal']!=nominal or low['sampleDt']!=.1 or
            record['fraction']!=.08 or record['seed']!=281 or training['seed']!=281 or
            digest(subset)!=record['dataset_sha256'] or
            training['data_sha256']['train']!=record['dataset_sha256'] or
            training['data_sha256']['validation']!=study['fixed_dataset_sha256']['validation']):
            raise ValueError('Eight-percent model identity or training provenance mismatch')
        provenance=dict(record,model_source=str(EIGHT_PERCENT_MODEL),
            model_sha256=EXPECTED_EIGHT_PERCENT_MODEL,training_steps=training['steps'],
            selected_step=training['best_step'],source_train_transitions=study['source_train_transitions'],
            limitation='8% model trained for 1200 steps; deployed full-data model for 4800; not a data-quantity-only ablation')
        extra_sources=[EIGHT_PERCENT_MODEL,training_path,study_path]
    trajectory=ComparisonLineTrajectory(1.,speed,2,.2,.65,control_period=.05)
    duration=trajectory.duration
    session.mkdir(parents=True);(session/'models').mkdir()
    import yaml
    fusion_source=ROOT/'ros2_ws/src/state_estimation/config/state_fusion.yaml'
    fusion_config=yaml.safe_load(fusion_source.read_text())
    fusion_config['state_fusion']['ros__parameters']['vision_hold_timeout_sec']=vision_hold_timeout
    if low_lag_fusion:
        fusion_config['state_fusion']['ros__parameters'].update(
            ekf_horizontal_acceleration_noise=1.0, ekf_horizontal_position_noise=.0001)
    fusion_path=session/'state_fusion.yaml'
    fusion_path.write_text(yaml.safe_dump(fusion_config,allow_unicode=True,sort_keys=False))
    shutil.copy2(MODEL,session/'models/full_data.json')
    arms=[dict(id='fossen',label='仅标定 Fossen',method='fossen',model=None),
          dict(id='full_g1',label='Fossen＋今晚全量 G1（4800 updates / seed281）',method='g1',
               model='full_data',model_sha256=EXPECTED_MODEL)]
    if fossen_only:arms=arms[:1]
    if include_eight_percent:
        shutil.copy2(EIGHT_PERCENT_MODEL,session/'models/eight_percent.json')
        arms.append(dict(id='eight_percent_g1',label='Fossen＋8% 数据 G1（1200 updates / seed281）',
            method='g1',model='eight_percent',model_sha256=EXPECTED_EIGHT_PERCENT_MODEL))
    if include_dkuc:
        shutil.copy2(DKUC_MODEL,session/'models/dkuc.json')
        arms.append(dict(id='dkuc',label='DKUC 全量完整动力学（4800 updates / seed281）',
            method='dkuc',model='dkuc',model_sha256=dkuc_provenance['model_sha256']))
    sources=[Path(__file__),params,MODEL,*[ROOT/'tools'/name for name in (
        'fossen_mpc.py','fossen_mpc_teleop.py','continuous_comparison.py','g1_mpc.py',
        'fossen_mpc_kernel.cpp','mpc_runtime.py')],
        ROOT/'ros2_ws/src/hardware_bridge/config/pid_thrust_calibration.json',
        ROOT/'ros2_ws/src/hardware_bridge/config/mpc_joystick_mapping.json',
        ROOT/'tools/collection_recording.py',
        ROOT/'ros2_ws/src/perception/src/direct_apriltag_node.cpp',
        ROOT/'ros2_ws/src/perception/src/refractive_apriltag_pose_node.cpp',fusion_source,fusion_path]
    sources += [ROOT/'ros2_ws/src/state_estimation/state_estimation'/name
                for name in ('filters.py','history.py','state_fusion_node.py','runtime_diagnostics.py','sensor_dispatch.py')]
    sources += extra_sources
    sources += [ROOT/'tools/run_closed_loop_comparison.py']
    frozen=session/'frozen_sources';frozen.mkdir()
    for i,path in enumerate(sources):shutil.copy2(path,frozen/f'{i:02d}_{path.name}')
    command=[str(ROOT/'ros2_ws/scripts/run_fossen_mpc.sh'),'--send','--trajectory','line',
        '--comparison-sequence',str(session/'comparison_plan.json'),'--method','fossen',
        '--params',str(params),'--control-hz','20','--dive-depth',str(depth),'--dive-stable-time','2',
        '--vision-hold-timeout',str(vision_hold_timeout),
        '--line-distance','1','--line-speed',str(speed),'--line-cycles','2',
        '--dive-timeout','60','--throttle-limit','.18','--exit-after-trajectory',
        '--record-sensors','--record-images',
        '--output',str(session/'continuous')]
    profile=('fossen_feedback_diagnostic' if fossen_only else
             'fossen_g1_dkuc_line' if include_dkuc else
             'fossen_full_eight_percent_g1_line' if include_eight_percent else 'fossen_full_g1_line')
    plan=dict(profile=profile,
        arms=arms,nominal=nominal,depth_m=depth,control_hz=20,
        vision_hold_timeout_sec=vision_hold_timeout,fusion_params_file=str(fusion_path),
        horizontal_process_model=('continuous_white_acceleration' if low_lag_fusion else 'independent_random_walk'),
        required_observer=(dict(horizontal_process_model='continuous_white_acceleration',
            horizontal_acceleration_noise=1.0,horizontal_position_noise=.0001) if low_lag_fusion else {}),
        observer_validation='diagnostic; changed feedback must be validated before interpreting G1 comparisons',
        line_distance_m=1.,peak_speed_mps=speed,cycles_per_method=2,
        reference_profile=trajectory.profile_description(),
        scored_reference_duration_sec=duration,total_reference_duration_sec=len(arms)*duration,
        heading=f'capture after {depth:.2f}m depth within 2cm and fresh visual EKF persist 2s',
        path='capture actual underwater start once; immutable endpoints for all methods',
        transitions='no disable, no ascent, no new descent; actual MCU output force warm start',
        execution='R advisory preview, one physical Start; Start stops the whole experiment',
        faults='retain failures; no automatic retries or skipping',online=False,
        feedback='EKF estimate; not independent ground truth',
        order_limitation=('Fossen-only observer diagnostic; no G1 comparison' if fossen_only else
                          'Fixed method order; battery/time/order are not randomized'),
        eight_percent_training=provenance,
        dkuc_training=dkuc_provenance,
        model_source=str(MODEL),source_sha256={str(p):digest(p) for p in sources},command=command)
    write(session/'comparison_plan.json',plan)
    return plan


def run(session):
    plan=json.loads((session/'comparison_plan.json').read_text())
    for path,expected in plan['source_sha256'].items():
        if digest(Path(path))!=expected:raise ValueError(f'Source changed after freeze: {path}')
    if (session/'continuous').exists():raise FileExistsError('Trial already exists; do not restart it')
    with (session/'console.log').open('w') as log:
        result=subprocess.run(plan['command'],stdout=log,stderr=subprocess.STDOUT)
    from run_closed_loop_comparison import summarize
    summarize(session)
    return result.returncode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','summarize'))
    parser.add_argument('--session',type=Path,required=True)
    parser.add_argument('--depth',type=float,default=.60,help='Preparation only: target body-origin depth')
    parser.add_argument('--vision-hold-timeout',type=float,default=10.,help='Preparation only: sensor-only fallback time')
    parser.add_argument('--speed',type=float,default=.04,help='Preparation only: peak reference speed in m/s, at most .10')
    parser.add_argument('--low-lag-fusion',action='store_true',
        help='Prepare explicit horizontal acceleration-process EKF profile; does not restart fusion or arm motors')
    methods=parser.add_mutually_exclusive_group()
    methods.add_argument('--fossen-only',action='store_true',
        help='Prepare a Fossen-only feedback diagnostic; completes without switching to G1')
    methods.add_argument('--include-eight-percent',action='store_true',
        help='Append the frozen 8-percent seed281 G1 after Fossen and full-data G1')
    methods.add_argument('--include-dkuc',action='store_true',
        help='Fossen -> full-data G1 -> full-data DKUC, matched training data/seed/update budget')
    args=parser.parse_args();session=args.session.resolve()
    if args.action=='prepare':
        plan=prepare(session,args.depth,args.vision_hold_timeout,args.speed,
                     low_lag_fusion=args.low_lag_fusion,fossen_only=args.fossen_only,
                     include_eight_percent=args.include_eight_percent,include_dkuc=args.include_dkuc)
        print(json.dumps(dict(session=str(session),reference_minutes=plan['total_reference_duration_sec']/60,
                              status='prepared, motors not enabled'),ensure_ascii=False))
    elif args.action=='run':raise SystemExit(run(session))
    else:
        from run_closed_loop_comparison import summarize
        print(json.dumps(summarize(session),ensure_ascii=False))


if __name__=='__main__':main()
