#!/usr/bin/env python3
"""Gamepad -> Fossen MPC / pressure-IMU fallback -> thrusters; shadow by default."""
from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
from dataclasses import replace
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import sys
import time

import numpy as np
import yaml

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parent
sys.path.insert(0,str(WORKSPACE/'Underwater-Adaptive-Dynamics/src'))
sys.path.insert(0,str(WORKSPACE/'FineSUB-v4pro1/tools/joystick'))
from fossen_mpc import (DT,ForceMap,FossenPlant,FossenMPC,PilotInput,PilotReference,
                        PilotGate,convert_state,external_frame,control_nominal,VisionFallback,DepthAttitudeHold,
                        LineTrajectory,DivePreparation,LINEAR_SPEED_LIMIT_MPS)
from v5_joystick import Mapping,map_input
from export_dynamics_training import quaternion_matrix
from g1_mpc import G1Plant,CausalG1Bias
from mpc_runtime import (CycleWatchdog,ProcessDisplay,ProcessJournal,initialize_controller_input,
                         RealtimeGarbageCollector)


class StateCache:
    frame_fields=('pose','velocity','imu','status')

    def __init__(self,calibration,surface,tilt_limit_deg=45.,vision_hold_timeout=3.,*,observer_contract=None):
        if not np.isfinite(vision_hold_timeout) or not .5<=vision_hold_timeout<=15.:
            raise ValueError('Invalid vision hold timeout')
        self.samples={};self.com=calibration['center_of_mass_from_body_origin_ros_m'];self.surface=surface
        self.tilt_limit_rad=np.deg2rad(tilt_limit_deg)
        self.vision_hold_timeout=vision_hold_timeout
        self.observer_contract=dict(observer_contract or {})
        self.sequence=None;self.reboot=False
        self.pending={};self.completed=deque(maxlen=180);self.frame_stamp=None
        self.incomplete_dropped=0;self.unstamped_status=0;self.frame_queue_dropped=0

    def put(self,name,value,stamp=None):
        received=time.monotonic()
        if name not in self.frame_fields:
            self.samples[name]=(received,stamp,value)
            return
        if name=='status':
            if stamp is None:stamp=value.get('state_stamp_ns')
            if stamp is None:
                self.unstamped_status+=1
                return
            if value.get('state_stamp_ns',stamp)!=stamp:return
        if not isinstance(stamp,int) or isinstance(stamp,bool) or stamp<=0:return
        if self.frame_stamp is not None and stamp<=self.frame_stamp:return
        for old in list(self.pending):
            if received-min(item[0] for item in self.pending[old].values())>.2:
                del self.pending[old];self.incomplete_dropped+=1
        frame=self.pending.setdefault(stamp,{})
        frame.setdefault(name,(received,stamp,deepcopy(value)))
        if all(key in frame for key in self.frame_fields):
            self.samples.update(frame);self.frame_stamp=stamp
            if len(self.completed)==self.completed.maxlen:self.frame_queue_dropped+=1
            self.completed.append(frame)
            self.pending={t:f for t,f in self.pending.items() if t>stamp}
        while len(self.pending)>128:
            del self.pending[min(self.pending)];self.incomplete_dropped+=1

    def take_completed(self):
        frames=list(self.completed);self.completed.clear()
        return frames

    def diagnostics(self):
        """Keep failed EKF inputs observable without reusing a valid snapshot."""
        now=time.monotonic();result={}
        fields={
            'status':('ready','vision_mode','vision_fresh','imu_fresh','depth_fresh',
                      'age_vision','age_imu','age_depth','reject_reason','runtime'),
            'vision':('detected','detected_ids','frame_stamp_ns','timestamp_source',
                      'detection_start_ns','detection_complete_ns','frame_queue_ms',
                      'detection_ms','capture_to_detection_ms'),
            'refraction':('input_stamp_ns','mode','visible_tag_ids','constrained_valid',
                          'constrained_reject_reason','constrained_output_model'),
            'actuator':('mcu_sequence','mcu_time_ms','valid_flags','motor_enabled_mask',
                        'motor_throttle','dshot_value'),
        }
        for name,keys in fields.items():
            if name in self.samples:
                received,_,value=self.samples[name]
                result[name]={'receive_age_sec':now-received,
                              **{key:value.get(key) for key in keys}}
        result['synchronization']=dict(state_stamp_ns=self.frame_stamp,pending_frames=len(self.pending),
            incomplete_dropped=self.incomplete_dropped,unstamped_status=self.unstamped_status,
            frame_queue_dropped=self.frame_queue_dropped)
        return result

    def snapshot(self,now_ros_ns,*,allow_vision_loss=False):
        state=self.frame_state(self.samples,now_ros_ns,allow_vision_loss=allow_vision_loss)
        return state,self.sensor_snapshot(now_ros_ns)

    def frame_state(self,frame,now_ros_ns,*,allow_vision_loss=False):
        """Validate one immutable publication, including its own quality status."""
        if self.frame_stamp is None and self.unstamped_status:
            raise ValueError('status_missing_state_stamp_restart_state_fusion')
        now=time.monotonic()
        for name in self.frame_fields:
            if name not in frame or now-frame[name][0]>.2:
                if name=='status' and self.unstamped_status:
                    raise ValueError('status_missing_state_stamp_restart_state_fusion')
                raise ValueError(f'{name}_stale')
        times=[frame[name][1] for name in self.frame_fields]
        if any(t is None or not 0<=now_ros_ns-t<=200_000_000 for t in times):
            raise ValueError('state_timestamp_stale_or_future')
        if len(set(times))!=1:raise ValueError('state_streams_not_synchronized')
        status=frame['status'][2]
        if any(status.get(key)!=value for key,value in self.observer_contract.items()):
            raise ValueError('EKF_process_model_mismatch_restart_fusion_with_frozen_params')
        for sensor,label in (('imu','IMU'),('depth','深度')):
            if not status.get(sensor+'_fresh'):
                raise ValueError(f'EKF {label}数据过期（距更新 {status.get("age_"+sensor)} s），已停用')
        if not status.get('vision_fresh') or status.get('vision_mode')!='fresh':
            age=status.get('age_vision');age_text=f'{age:.3f}' if isinstance(age,(int,float)) else '--'
            allowed=(allow_vision_loss and status.get('vision_mode') in ('coast','hold')
                     and isinstance(age,(int,float)) and np.isfinite(age) and 0<=age<self.vision_hold_timeout)
            if not allowed:
                raise ValueError(f'视觉位姿中断 {age_text} s（{status.get("vision_mode","unknown")}），已停用')
        if not status.get('ready'):
            raise ValueError('EKF 尚未就绪，已停用')
        if abs(status.get('water_surface_z_m',-100)-self.surface)>1e-6:
            raise ValueError('Water_surface_configuration_mismatch')
        position,q=frame['pose'][2]
        state=convert_state(position,q,frame['velocity'][2],frame['imu'][2],self.com,self.surface,
                            tilt_limit_rad=self.tilt_limit_rad)
        return state

    def sensor_snapshot(self,now_ros_ns):
        """Atomic MCU sensors only; used by the bounded dive preparation stage."""
        if 'actuator' not in self.samples or time.monotonic()-self.samples['actuator'][0]>.2:
            raise ValueError('actuator_stale')
        actuator=self.samples['actuator'][2]
        if self.reboot:raise ValueError('MCU_reboot_restart_required')
        if not 0<=now_ros_ns-actuator.get('mapped_snapshot_time_ns',0)<=200_000_000:
            raise ValueError('MCU_timestamp_stale_or_future')
        if actuator.get('valid_flags',0)&31!=31:raise ValueError('MCU_sensors_or_outputs_invalid')
        tick=actuator['mcu_time_ms']
        if any((tick-actuator[k])&0xffffffff>200 for k in ('attitude_time_ms','gyro_time_ms')):
            raise ValueError('MCU_IMU_cache_stale')
        if any((tick-t)&0xffffffff>500 for t in actuator['pressure_time_ms']):
            raise ValueError('MCU_pressure_cache_stale')
        if max(actuator['output_age_ms'])>50:raise ValueError('MCU_output_stale')
        return actuator


def update_online(cache,online,now_ros_ns,active):
    """Consume complete frames independently of the MPC solve frequency."""
    frames=cache.take_completed()
    if online is None:return
    if not active:
        online.pause('not_in_valid_visual_MPC')
        return
    for frame in frames:
        try:
            state=cache.frame_state(frame,now_ros_ns)
            online.observe(frame['pose'][1],state)
        except ValueError as exc:
            online.pause(str(exc))


def next_deadline(deadline,now,period=DT):
    """Keep an absolute monotonic grid and skip missed slots without bursts."""
    return deadline+(int(max(0.,now-deadline)/period)+1)*period


def completed_zero_feedback(armed,reason,actuator,received,now):
    """A completed comparison may exit only on a fresh disabled driver packet."""
    return bool(not armed and '轨迹完成' in reason and received is not None
        and 0<=now-received<.2 and actuator.get('motor_enabled_mask')==0
        and len(actuator.get('motor_throttle',[]))==8
        and len(actuator.get('dshot_value',[]))==8
        and not any(actuator['motor_throttle']) and not any(actuator['dshot_value']))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--send',action='store_true',help='Send only to capability-checked external MPC firmware')
    mode.add_argument('--shadow',action='store_true',help='Display computed output without any actuator transport (default)')
    p.add_argument('--device',type=int,default=0)
    p.add_argument('--mapping',type=Path,default=ROOT/'ros2_ws/src/hardware_bridge/config/mpc_joystick_mapping.json')
    p.add_argument('--params',type=Path,default=WORKSPACE/'Underwater-Adaptive-Dynamics/configs/finssim_fossen.json')
    p.add_argument('--method',choices=('fossen','g1','g1_online','pid'),default='fossen',
                   help='Nominal/G1 MPC, or PID through a frozen repeated-tracking comparison plan')
    p.add_argument('--model',type=Path,help='Required for G1 methods; checkpoint nominal must match --params/restoring-model')
    p.add_argument('--control-hz',type=int,choices=(10,20),default=10,
                   help='Replan and dispatch rate; G1 prediction/online grid remain 100 ms')
    p.add_argument('--restoring-model',choices=('omit_unverified','configured'),default='omit_unverified',
                   help='Live roll/pitch restoring stiffness: omit the unverified archived values (default) or reproduce configured values')
    p.add_argument('--calibration',type=Path,default=ROOT/'ros2_ws/src/hardware_bridge/config/pid_thrust_calibration.json')
    p.add_argument('--jetson-ip',default='192.168.0.2')
    p.add_argument('--port',type=int,default=58766)
    p.add_argument('--throttle-limit',type=float,default=.25)
    p.add_argument('--tilt-limit-deg',type=float,default=45.,help='Roll/pitch stop angle in degrees, at most 45; MCU hard limit 50')
    p.add_argument('--forward-speed',type=float,default=.12)
    p.add_argument('--lateral-speed',type=float,default=.10)
    p.add_argument('--yaw-rate',type=float,default=.4)
    p.add_argument('--depth-rate',type=float,default=.10)
    p.add_argument('--descent-rate',type=float,default=.04,help='Downward depth target rate in m/s; --depth-rate controls ascent')
    p.add_argument('--vision-hold-timeout',type=float,default=3.,help='Bounded sensor-only hold, 0.5 to 15 seconds; fusion hold timeout must cover it')
    p.add_argument('--disable-vision-hold-depth-stop',action='store_true',help='Keep bounded visual-loss PD active across the configured depth range; sensor, attitude, timeout and output checks remain active')
    p.add_argument('--trajectory',choices=('manual','line','collection','polyline','repeated'),default='manual',help='Automatic modes require R to plan while disabled; Start runs the displayed path')
    p.add_argument('--tracking-config',type=Path,help='Frozen paired line/figure-eight world geometry')
    p.add_argument('--polyline-config',type=Path,help='Frozen world-coordinate polyline JSON shared across comparison methods')
    p.add_argument('--experiment-label',default='',help='Method/dataset label shown in the control window and logs')
    p.add_argument('--exit-after-trajectory',action='store_true',help='Polyline comparison: exit only after normal completion and fresh zero-output feedback')
    p.add_argument('--continue-after',type=Path,help='Explicitly authorized one-shot automatic continuation after this normally completed polyline trial')
    p.add_argument('--comparison-sequence',type=Path,help='Reviewed comparison plan; one manual Start, continuous method changes without disabling')
    p.add_argument('--collection-config',help='JSON mission configuration from collect_fossen_training.py')
    p.add_argument('--collection-split',choices=('train','validation','test'),default='train')
    p.add_argument('--training-hz',type=int,choices=(10,20),default=10,help='Collection training export rate')
    p.add_argument('--record-sensors',action='store_true',help='Record raw/fused sensor topics for offline diagnostics')
    p.add_argument('--record-images',action='store_true',help='With collection or --record-sensors: also record compressed camera images')
    p.add_argument('--line-distance',type=float,default=.30)
    p.add_argument('--line-speed',type=float,default=.03)
    p.add_argument('--line-cycles',type=int,default=2)
    p.add_argument('--dive-depth',type=float,default=.40,help='Line mode: body-origin depth before horizontal tracking')
    p.add_argument('--dive-stable-time',type=float,default=2.,help='Consecutive target depth and fresh visual EKF, 1 to 5 seconds')
    p.add_argument('--dive-depth-tolerance',type=float,default=.02,help='Depth acquisition tolerance in metres, .005 to .10; does not change the tracking depth target')
    p.add_argument('--dive-timeout',type=float,default=60.,help='Total bounded dive and visual preparation time, 10 to 60 seconds')
    p.add_argument('--depth-min',type=float,default=.05)
    p.add_argument('--depth-max',type=float,default=.70)
    p.add_argument('--duration',type=float,default=0.,help='Optional automatic stop time in seconds')
    p.add_argument('--output',type=Path,help='New log directory, default workspace runtime/fossen_mpc/<timestamp>')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if (args.trajectory=='polyline') != (args.polyline_config is not None):
        raise ValueError('Polyline mode requires --polyline-config, exclusive to that mode')
    if args.exit_after_trajectory and args.trajectory not in ('line','polyline','repeated'):
        raise ValueError('Automatic completion exit requires a line or polyline')
    if args.continue_after and (args.trajectory!='polyline' or not args.exit_after_trajectory):
        raise ValueError('Automatic continuation requires a completing polyline comparison')
    if (args.trajectory=='repeated') != (args.tracking_config is not None):
        raise ValueError('Repeated tracking requires its frozen --tracking-config')
    if args.trajectory=='repeated' and not args.comparison_sequence:
        raise ValueError('Repeated tracking requires a paired comparison sequence')
    if args.comparison_sequence and (args.trajectory not in ('line','polyline','repeated') or not args.exit_after_trajectory
                                     or args.continue_after or args.method not in ('fossen','pid') or args.model):
        raise ValueError('Continuous comparison requires a nominal or PID factory and a completing trajectory')
    if args.method=='pid' and (args.trajectory!='repeated' or not args.comparison_sequence):
        raise ValueError('PID requires the frozen repeated-tracking comparison plan')
    mission=json.loads(args.collection_config) if args.collection_config else None
    depth_collection=(args.trajectory=='collection' and mission is not None and
                      mission.get('profile') in ('depth-pilot','depth-full'))
    expected_depth=.55 if depth_collection else .60
    if args.trajectory=='collection' and (args.method!='fossen' or not mission or args.dive_depth!=expected_depth):
        raise ValueError('Collection requires pure Fossen and the matching mission entry depth')
    if args.trajectory!='collection' and args.collection_config:
        raise ValueError('Collection options require --trajectory collection')
    if args.record_images and args.trajectory!='collection' and not args.record_sensors:
        raise ValueError('--record-images requires collection or --record-sensors')
    control_period=1./args.control_hz
    watchdog=CycleWatchdog(control_period)
    if not (0<args.forward_speed<=.3 and 0<args.lateral_speed<=.3 and 0<args.yaw_rate<=.8
            and 0<args.depth_rate<=.2 and 0<args.descent_rate<=.10
            and .5<=args.vision_hold_timeout<=15.
            and 0<=args.depth_min<args.depth_max<=3 and args.duration>=0
            and 0<args.tilt_limit_deg<=45.):
        raise ValueError('Operating limits are outside supported commissioning range')
    parameter_document=json.loads(args.params.read_text())
    config=control_nominal(parameter_document,configured_restoring=args.restoring_model=='configured')
    calibration=json.loads(args.calibration.read_text())
    throttle_limit=min(args.throttle_limit,.18) if args.trajectory!='manual' else args.throttle_limit
    force_map=ForceMap(calibration,throttle_limit)
    if args.method in ('g1','g1_online') and args.model is None:raise ValueError('G1 methods require --model')
    if args.method in ('fossen','pid') and args.model is not None:raise ValueError('--model is only valid with G1 methods')
    plant=FossenPlant(config,force_map.matrix) if args.method in ('fossen','pid') else G1Plant(args.model,config,force_map.matrix)
    mpc=FossenMPC(plant,force_map,control_period=control_period)
    online=CausalG1Bias(plant,force_map.estimator) if args.method=='g1_online' else None
    method_label={'fossen':'Fossen','g1':'G1 离线补偿','g1_online':'G1 + 在线补偿','pid':'PID'}[args.method]
    if args.experiment_label:method_label=args.experiment_label
    pilot=PilotReference(args.forward_speed,args.lateral_speed,args.yaw_rate,args.depth_rate,args.depth_min,args.depth_max,
                         descent_rate=args.descent_rate,control_period=control_period)
    trajectory=None
    if args.trajectory=='line':
        line_class=LineTrajectory
        if args.comparison_sequence:
            from continuous_comparison import ComparisonLineTrajectory
            line_class=ComparisonLineTrajectory
        trajectory=line_class(args.line_distance,args.line_speed,args.line_cycles,
                                  max(.20,args.depth_min),min(.65,args.depth_max),control_period=control_period)
        pilot=trajectory
        mpc.weights[[0,2]]=350.  # World horizontal position errors, formerly zero in velocity teleoperation.
    if args.trajectory=='polyline':
        from polyline_trajectory import PolylineTrajectory
        trajectory=PolylineTrajectory(json.loads(args.polyline_config.read_text()),control_period=control_period)
        if trajectory.fixed_depth!=args.dive_depth:raise ValueError('Polyline and dive depth differ')
        pilot=trajectory;mpc.weights[[0,2]]=350.
    if args.trajectory=='repeated':
        from repeated_tracking import RepeatedTrackingTrajectory
        trajectory=RepeatedTrackingTrajectory(json.loads(args.tracking_config.read_text()),control_period=control_period)
        if trajectory.fixed_depth!=args.dive_depth:raise ValueError('Repeated tracking and dive depth differ')
        pilot=trajectory;mpc.weights[[0,2]]=350.
    if args.trajectory=='collection':
        from camera_collection_region import CameraRegion
        from collection_trajectory import CollectionTrajectory
        mission=json.loads(args.collection_config)
        region=CameraRegion(depth=expected_depth,margin=mission.get('camera_margin',.30),
            pixel_margin=mission['pixel_margin'],roi_pixels=mission['roi_pixels'],
            center_roi=mission.get('boundary_mode')=='center_roi',bottom_inset=mission.get('bottom_inset',0.))
        if depth_collection:
            from depth_collection import DepthCollectionTrajectory
            trajectory=DepthCollectionTrajectory(region,profile=mission['profile'].removeprefix('depth-'),
                seed=mission['seed'],control_period=control_period,
                vertical_speed=mission['vertical_speed'],vertical_acceleration=mission['vertical_acceleration'],
                heave_force_n=mission['heave_force_n'])
        else:trajectory=CollectionTrajectory(region,mission['routes'],mission['speeds'],mission['repeats'],
            mission['yaw_amplitude'],mission['seed'],control_period=control_period,
            route_margin=mission.get('route_margin',.10),boundary_tolerance=mission.get('boundary_tolerance',.05),
            continuous=mission.get('continuous',False),coverage=mission.get('coverage'))
        pilot=trajectory;mpc.weights[[0,2]]=350.
    mapping=replace(Mapping(),**json.loads(args.mapping.read_text()));mapping.validate()
    pool=yaml.safe_load((ROOT/'ros2_ws/src/state_estimation/config/pool_world.yaml').read_text())['/**']['ros__parameters']
    surface=pool['water_surface_z_m']
    if pool['depth_sign']!=-1.:raise ValueError('Expected positive-down pressure depth')
    fallback=VisionFallback(args.vision_hold_timeout)
    hold=DepthAttitudeHold(ForceMap(calibration,min(.20,throttle_limit)),
                          pool['pressure_sensor_offset_z_body'],config['bias'][1],args.depth_min,args.depth_max,
                          control_period=control_period,enforce_depth_limits=not args.disable_vision_hold_depth_stop)
    preparation=DivePreparation(trajectory,hold,args.dive_depth,args.dive_stable_time,args.dive_timeout,
        require_stationary=args.trajectory!='repeated',depth_tolerance=args.dive_depth_tolerance) if trajectory else None
    if args.trajectory=='polyline':
        from polyline_preparation import PolylinePreparation
        preparation=PolylinePreparation(trajectory,hold,args.dive_depth,args.dive_stable_time,args.dive_timeout,
            depth_tolerance=args.dive_depth_tolerance)
    if depth_collection:
        if args.depth_max<.75:raise ValueError('Slow depth mission requires operating headroom above .70 m target')
        from depth_collection import DepthCollectionPreparation
        preparation=DepthCollectionPreparation(trajectory,hold,args.dive_stable_time,
            depth_tolerance=args.dive_depth_tolerance)
    sequence=None;sequence_warmup=None
    if args.comparison_sequence:
        if not args.comparison_sequence.resolve().is_relative_to(WORKSPACE):raise ValueError('Sequence plan outside workspace')
        from continuous_comparison import ContinuousComparison
        sequence=ContinuousComparison(args.comparison_sequence,config,force_map,control_period)
        if sequence.online_method=='per_arm':
            frozen=json.loads(args.comparison_sequence.read_text())
            if (sys.argv[1:] if argv is None else argv)!=frozen['command'][1:]:
                raise ValueError('TCST requires the frozen tracking command')
            if any(os.environ.get(key)!='1' for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')):
                raise ValueError('Use the single-threaded tracking launcher')
        if args.method=='pid' and any(a['method']!='pid' for a in sequence.arms):
            raise ValueError('PID command requires a PID-only frozen comparison plan')
        if (sequence.line_comparison != (args.trajectory=='line')
                or sequence.tracking_comparison != (args.trajectory=='repeated')):
            raise ValueError('Comparison profile and trajectory mode disagree')
        if sequence.tracking_comparison:
            trajectory.resume_heading=sequence.resume_heading
            trajectory.select_trial(sequence.current)
        plant,mpc,online=[sequence.current[k] for k in ('plant','mpc','online')]
        method_label=sequence.current['label']
        warm_state=(np.r_[0.,-args.dive_depth,0.,np.zeros(9)] if sequence.defer_heading else
                    np.r_[trajectory.points[0,0],-args.dive_depth,trajectory.points[0,1],0.,trajectory.fixed_yaw,0.,np.zeros(6)])
        if sequence.current['method'] in ('krbf','smc','pid'):
            warm_state=np.r_[trajectory.center[0],-args.dive_depth,trajectory.center[1],
                             0.,sequence.resume_heading or 0.,0.,np.zeros(6)]
        sequence_warmup=sequence.warmup(warm_state)
    automatic=None
    if args.continue_after:
        from comparison_continuation import AutomaticContinuation,verify_predecessor
        predecessor=args.continue_after.resolve()
        if not predecessor.is_relative_to(WORKSPACE):raise ValueError('Predecessor must stay inside workspace')
        verify_predecessor(predecessor,trajectory.config)
        automatic=AutomaticContinuation()
    observer_contract=({} if args.comparison_sequence is None else
        json.loads(args.comparison_sequence.read_text()).get('required_observer',{}))
    cache=StateCache(calibration,surface,args.tilt_limit_deg,args.vision_hold_timeout,
                     observer_contract=observer_contract)
    gate=PilotGate()
    run=(args.output or ROOT/'ros2_ws/runtime/fossen_mpc'/time.strftime('%Y%m%d_%H%M%S')).resolve()
    if not run.is_relative_to(WORKSPACE):raise ValueError('Logs must stay inside workspace')
    run.mkdir(parents=True,exist_ok=False)
    plan_id=None
    lock=(ROOT/'ros2_ws/runtime/fossen_mpc/controller.lock')
    lock.parent.mkdir(parents=True,exist_ok=True)
    lockfile=lock.open('a')
    fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=dict(mode='send' if args.send else 'shadow',controller=args.method+'_RTI_box_QP_with_pressure_IMU_fallback',
                  method=args.method,model=None if args.model is None else str(args.model.resolve()),
                  model_sha256=None if args.model is None else hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  residual_model=args.method!='fossen' or bool(sequence and any(a['method'].startswith('g1') for a in sequence.arms)),
                  online_compensation=online is not None or bool(sequence and any(a['online'] is not None for a in sequence.arms)),
                  dt_sec=control_period,prediction_dt_sec=DT,control_hz=args.control_hz,horizon=8,input_blocks=4,
                  linear_speed_guard=dict(limit_mps=LINEAR_SPEED_LIMIT_MPS,metric='maximum_absolute_body_axis_component',axes='forward_vertical_lateral'),
                  prediction_policy=dict(model_step_sec=DT,horizon_sec=8*DT,
                      replan_period_sec=control_period,hold_first_move_until_next_replan=True,
                      warm_start_shift='overlap_time_average_on_fixed_model_grid',
                      force_slew_n_per_sec=7.,hold_force_slew_n_per_sec=3.5),
                  synchronization_policy=dict(frame_fields=StateCache.frame_fields,stamp_match='exact_nanoseconds',
                      maximum_state_age_sec=.2,sensor_history_sec=2.,
                      control_schedule='absolute_monotonic_skip_missed_slots'),
                  runtime_policy=dict(display='separate_process_latest_value_10Hz',
                      journal='separate_process_bounded_lossless_queue_fail_closed',
                      journal_local_root=os.environ.get('FINSSIM_LOCAL_LOG_ROOT'),
                      joystick='controller_owned_SDL_dummy_display',
                      joystick_background_events=True,
                      control_period_sec=control_period,maximum_cycle_gap_sec=watchdog.maximum_gap_sec,
                      maximum_compute_sec=watchdog.maximum_compute_sec,
                      compute_timer_scope='validation_and_online_update_through_pre_dispatch; wall_clock',
                      maximum_display_heartbeat_age_sec=2.,ros_spin_budget_sec=.003,
                      garbage_collection='automatic_disabled; full_collect_only_when_disarmed_and_fresh_MCU_outputs_zero',
                      debug_topic='best_effort_depth_1'),
                  online_policy=(dict(period_ns=100_000_000,window=40,minimum_samples=20,forgetting=.98,
                      source='completed_actual_MCU_output_integral; causal_interpolated_observations',
                      gap_policy='clear residual window; retain bias; reset all at manual arm and new online trial',
                      horizon_policy='bias frozen throughout solve; encode initial observation once')
                      if online or (sequence and any(a['online'] is not None for a in sequence.arms)) else None),
                  polyline=(None if args.trajectory!='polyline' else trajectory.config),
                  experiment_label=args.experiment_label,
                  heading_preparation=None if args.trajectory!='polyline' else preparation.settings,
                  continuous_comparison=None if sequence is None else sequence.manifest(),
                  sequence_warmup=sequence_warmup,
                  automatic_continuation=None if automatic is None else dict(predecessor=str(predecessor),
                      stable_sec=automatic.stable_sec,timeout_sec=automatic.timeout_sec,
                      one_shot=True,operator_input_cancels=True,abnormal_stop_no_restart=True),
                  reference=('paired_fixed_world_line_figure8' if args.trajectory=='repeated' else 'fixed_world_polyline_comparison' if args.trajectory=='polyline' else 'camera_bounded_fixed_world_XY_routes' if args.trajectory=='collection' else
                      ('world_constant_depth_line' if trajectory else 'body_horizontal_velocity_plus_depth_and_heading_hold')),
                  collection=None if args.trajectory!='collection' else dict(mission=mission,
                      region=region.describe(),split=args.collection_split,training_hz=args.training_hz,
                      prediction_boundary_check=False,actual_center_boundary_check=not region.center_roi,
                      training_selection='fresh_actual_Fossen_MPC_only; break_at_fallback_rearm_and_time_gaps'),
                  trajectory_preparation=(dict(target_depth_m=preparation.target_depth,
                      depth_target_policy=getattr(preparation,'depth_policy','direct_setpoint'),
                      stable_sec=preparation.stable_sec,timeout_sec=preparation.timeout,
                      horizontal_channels=('balanced_initial_heading_hold_if_fresh_vision; no_alignment_stage'
                                           if args.trajectory=='polyline' else 'zero'),
                      readiness_gate=dict(pressure_depth_error_max_m=preparation.depth_tolerance,fresh_visual_EKF_required=True,
                                          stationary_state_required=False),
                      feedback='atomic_MCU_pressure_IMU',final_anchor='fresh_EKF_after_depth_and_vision_stable',
                      surface_preview_enforced=False,
                      tracking_corridor_frame='fixed_anchor_acquired_at_target_depth') if preparation else None),
                  state_cost_weights=mpc.weights.tolist(),effective_throttle_limit=throttle_limit,
                  recording_failure_policy=('stop_collection' if args.trajectory=='collection' else
                      'diagnostic_warning_after_recording_preflight; sensor_protections_unchanged'),
                  restoring_model=args.restoring_model,effective_nominal=config,
                  configured_spring=parameter_document['nominal']['spring'],
                  vision_fallback=dict(timeout_sec=fallback.timeout,recovery_sec=fallback.recovery_sec,
                                       recovery='fresh_0.5s_then_neutral_with_enable_retained',
                                       rearm_after_fault='manual_Start',horizontal_channels='zero',
                                       feedback='MCU_pressure_IMU_only',parameters=hold.settings),
                  params=str(args.params.resolve()),calibration=str(args.calibration.resolve()),
                  args={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                 (Path(__file__),Path(__file__).with_name('fossen_mpc.py'),
                                  Path(__file__).with_name('fossen_mpc_kernel.cpp'),
                                  Path(__file__).with_name('mpc_runtime.py'),
                                  Path(__file__).with_name('control_log_storage.py'),
                                  ROOT/'ros2_ws/src/state_estimation/state_estimation/state_fusion_node.py',
                                  ROOT/'ros2_ws/src/state_estimation/state_estimation/filters.py',
                                  ROOT/'ros2_ws/src/state_estimation/state_estimation/history.py',
                                  args.params,args.calibration,args.mapping)})
    if args.model is not None or sequence is not None:
        model_sources=([args.model] if args.model is not None else [])+[Path(__file__).with_name('g1_mpc.py')]
        from finshybrid import predictor,bias,encoder,geometry,physics,scales
        model_sources += [Path(m.__file__) for m in (predictor,bias,encoder,geometry,physics,scales)]
        if sequence is not None and sequence.online_method=='per_arm':
            from tcst_tracking import sources
            model_sources += sources()
            if manifest['online_policy'] is not None:
                manifest['online_policy'].update(sequence.online_policy)
        if sequence is not None and sequence.online_method=='multistep_depth':
            model_sources += [Path(__file__).with_name(name) for name in ('multistep_bias.py','multistep_bias_kernel.cpp')]
            manifest['online_policy'].update(sequence.online_policy)
        manifest['source_sha256'].update({str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in model_sources})
    if args.trajectory=='polyline':
        for source in (args.polyline_config,Path(__file__).with_name('polyline_trajectory.py'),
                       Path(__file__).with_name('polyline_preparation.py'),Path(__file__).with_name('collection_trajectory.py')):
            manifest['source_sha256'][str(source.resolve())]=hashlib.sha256(source.read_bytes()).hexdigest()
    if args.continue_after:
        source=Path(__file__).with_name('comparison_continuation.py')
        manifest['source_sha256'][str(source.resolve())]=hashlib.sha256(source.read_bytes()).hexdigest()
    if sequence is not None:
        for source in (args.comparison_sequence,Path(__file__).with_name('continuous_comparison.py')):
            manifest['source_sha256'][str(source.resolve())]=hashlib.sha256(source.read_bytes()).hexdigest()
        if sequence.tracking_comparison:
            for source in (args.tracking_config,Path(__file__).with_name('repeated_tracking.py')):
                manifest['source_sha256'][str(source.resolve())]=hashlib.sha256(source.read_bytes()).hexdigest()
            manifest['repeated_tracking']=trajectory.config
        if any(a['method']=='krbf' for a in sequence.arms):
            from krbf_mpc import ALGORITHM,HANDOFF
            sources=[Path(__file__).with_name('krbf_mpc.py'),ALGORITHM,HANDOFF/'MANIFEST.json']
            for arm in sequence.arms:
                if arm['method']=='krbf':
                    sources.extend(Path(arm['model_path'])/name for name in ('contract.json','model.npz'))
            manifest['full_dynamics_model']='KRBF EDMDc; no Fossen residual or online bias'
            manifest['source_sha256'].update({str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
        if all(a['method']=='smc' for a in sequence.arms):
            from smc_control import ALGORITHM,HANDOFF
            sources=[Path(__file__).with_name('smc_control.py'),ALGORITHM,HANDOFF/'MANIFEST.json']
            manifest.update(controller='SMC_with_pressure_IMU_fallback',method='smc',
                residual_model=False,online_compensation=False,prediction_policy=None,
                prediction_dt_sec=None,horizon=None,input_blocks=None,state_cost_weights=None,
                smc_policy=mpc.settings)
            manifest['source_sha256'].update({str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
        if all(a['method']=='pid' for a in sequence.arms):
            from pid_control import SOURCES
            sources=[Path(__file__).with_name('pid_control.py'),Path(__file__).with_name('smc_control.py'),*SOURCES]
            manifest.update(controller='PID_with_pressure_IMU_fallback',method='pid',
                residual_model=False,online_compensation=False,prediction_policy=None,
                prediction_dt_sec=None,horizon=None,input_blocks=None,state_cost_weights=None,
                pid_policy=mpc.settings)
            manifest['source_sha256'].update({str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    if args.trajectory=='collection':
        for name in ('collect_fossen_training.py','collection_trajectory.py','depth_collection.py',
                     'collection_recording.py','camera_collection_region.py','export_dynamics_training.py'):
            source=Path(__file__).with_name(name)
            manifest['source_sha256'][str(source.resolve())]=hashlib.sha256(source.read_bytes()).hexdigest()
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    journal=display=collector=recorder=None
    recording_topics=None
    if args.trajectory=='collection' or args.record_sensors:
        from collection_recording import freeze_capture,ProcessRecorder
        recording_topics=freeze_capture(run/'capture',manifest,args.collection_split,args.record_images,
            purpose='motion' if args.trajectory=='collection' else 'diagnostic')
    import rclpy
    from rclpy.qos import qos_profile_sensor_data,QoSProfile,ReliabilityPolicy
    from geometry_msgs.msg import PoseWithCovarianceStamped,TwistWithCovarianceStamped
    from sensor_msgs.msg import Imu
    from std_msgs.msg import String
    import pygame
    rclpy.init(args=[]);node=rclpy.create_node('fossen_mpc_teleop')
    sock=None;packet_sequence=0;transport_verified=False;stream_started=False
    running=True;armed_at=0.;completed_zero_since=None
    from collection_recording import RecordingMonitor
    recording_monitor=None
    stage_max={}
    def measured(name,started):
        stage_max[name]=max(stage_max.get(name,0.),(time.monotonic()-started)*1000)
    info={};reason='等待 EKF 和遥测';fault_reason=None;fault_diagnostics=None
    state=None;actuator={};throttle=np.zeros(8);observation=None
    def stamp(msg):return msg.header.stamp.sec*1_000_000_000+msg.header.stamp.nanosec
    def pose_cb(msg):
        if msg.header.frame_id!='pool_world':return
        p,q=msg.pose.pose.position,msg.pose.pose.orientation
        cache.put('pose',([p.x,p.y,p.z],[q.x,q.y,q.z,q.w]),stamp(msg))
    def velocity_cb(msg):
        if msg.header.frame_id!='finsrov_base_link':return
        v=msg.twist.twist.linear;cache.put('velocity',[v.x,v.y,v.z],stamp(msg))
    def imu_cb(msg):
        if msg.header.frame_id!='finsrov_base_link':return
        v=msg.angular_velocity;cache.put('imu',[v.x,v.y,v.z],stamp(msg))
    def actuator_cb(msg):
        value=json.loads(msg.data)
        segment=value.get('clock_segment')
        if cache.sequence is not None and segment!=cache.sequence:cache.reboot=True
        cache.sequence=segment;cache.put('actuator',value)
        journal.put('actuator_snapshots.jsonl',value)
        if online:
            try:online.put_output(value)
            except ValueError:
                online.outputs.clear();online.pause('invalid_actuator_output')
    node.create_subscription(PoseWithCovarianceStamped,'/finsrov/pose',pose_cb,qos_profile_sensor_data)
    node.create_subscription(TwistWithCovarianceStamped,'/finsrov/dvl_link',velocity_cb,qos_profile_sensor_data)
    node.create_subscription(Imu,'/finsrov/imu_link',imu_cb,qos_profile_sensor_data)
    node.create_subscription(String,'/finsrov/state/status',lambda m:cache.put('status',json.loads(m.data)),qos_profile_sensor_data)
    node.create_subscription(String,'/finsrov/hardware/actuator_snapshot',actuator_cb,qos_profile_sensor_data)
    node.create_subscription(String,'/finsrov/vision/status',lambda m:cache.put('vision',json.loads(m.data)),qos_profile_sensor_data)
    node.create_subscription(String,'/finsrov/vision/refracted/status',lambda m:cache.put('refraction',json.loads(m.data)),qos_profile_sensor_data)
    debug_pub=node.create_publisher(String,'/finsrov/mpc/status',
        QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))
    def send(values,enabled):
        nonlocal packet_sequence,stream_started
        if not args.send or not transport_verified:return
        sock.sendto(external_frame(values,enabled,packet_sequence),(args.jetson_ip,args.port))
        packet_sequence=(packet_sequence+1)&63;stream_started=True
    def save_plan(plan,stage):
        nonlocal plan_id
        plan_id=time.time_ns()
        journal.put(f'trajectory_plans/{plan_id}.json',dict(**plan,plan_stage=stage,
            planned_host_time_ns=plan_id,preview_plan_id=preview_plan_id,
            anchor_ros=[plan['anchor_unity'][0],plan['anchor_unity'][2],plan['anchor_unity'][1]+surface],
            endpoint_ros=[plan['endpoint_unity'][0],plan['endpoint_unity'][2],plan['endpoint_unity'][1]+surface]))
    preview_plan_id=None
    def stop_signal(*_):
        nonlocal running
        running=False
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,stop_signal)
    try:
        journal=ProcessJournal(run)
        window_title=(sequence.current['method'].upper()+' 连续路线控制' if sequence is not None and sequence.current['method'] in ('smc','pid') else
                      ('连续闭环对比' if sequence else method_label)+' MPC 手柄控制')
        display=ProcessDisplay(window_title+' — '+('实际发送' if args.send else '只计算预览'),
                               line_mode=trajectory is not None)
        if recording_topics is not None:recorder=ProcessRecorder(run/'capture',recording_topics)
        recording_monitor=RecordingMonitor(recorder,required=args.trajectory=='collection')
        if args.send:
            sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);sock.setblocking(False)
        # The real window lives in another process. Keep joystick/event polling
        # here so display rendering/vsync cannot delay Start or motor output.
        initialize_controller_input(pygame)
        if not 0<=args.device<pygame.joystick.get_count():raise ValueError('未找到指定手柄')
        joy=pygame.joystick.Joystick(args.device);joy.init()
        mapping.validate_device(joy.get_numaxes(),joy.get_numbuttons(),joy.get_numhats())
        instance=joy.get_instance_id()
        collector=RealtimeGarbageCollector()
        next_control=time.monotonic();started=next_control;last_print=0
        while running and rclpy.ok():
            previous=cache.samples.get('actuator')
            confirmed_zero=bool(previous and time.monotonic()-previous[0]<=.2
                and previous[2].get('motor_enabled_mask')==0
                and len(previous[2].get('motor_throttle',[]))==8
                and len(previous[2].get('dshot_value',[]))==8
                and not any(previous[2]['motor_throttle']) and not any(previous[2]['dshot_value']))
            collector.collect_if_idle(time.monotonic(),armed=gate.armed,
                                      outputs_disabled=confirmed_zero or not args.send)
            loop_started=time.monotonic()
            journal.check()
            ui_events=display.poll(loop_started)
            request_plan='plan' in ui_events
            if 'quit' in ui_events:break
            for event in pygame.event.get():
                if event.type==pygame.QUIT:running=False
                if event.type==pygame.JOYDEVICEREMOVED and event.instance_id==instance:
                    raise RuntimeError('手柄已拔出')
            if not running:break
            spin_started=time.monotonic()
            for _ in range(12):
                rclpy.spin_once(node,timeout_sec=0.)
                if time.monotonic()-spin_started>=.003:break
            measured('ros_callbacks_ms',spin_started)
            now=time.monotonic()
            if args.duration and now-started>=args.duration:break
            validation_started=time.monotonic()
            raw=map_input([joy.get_axis(i) for i in range(joy.get_numaxes())],
                          [joy.get_button(i) for i in range(joy.get_numbuttons())],
                          [joy.get_hat(i) for i in range(joy.get_numhats())],mapping,.08,1.)
            command=PilotInput(raw.forward,raw.lateral,raw.yaw,raw.down,raw.up,bool(raw.start))
            measured('gamepad_ms',validation_started)
            control_transition=None
            # Firmware capability is independent of EKF readiness. Retain its
            # fresh telemetry even if snapshot() rejects missing vision.
            actuator=cache.samples.get('actuator',(None,None,{}))[2]
            sensor_healthy=False;state_healthy=False;sensor_reason=None
            sensor_validation_started=time.monotonic()
            try:
                actuator=cache.sensor_snapshot(node.get_clock().now().nanoseconds)
                observation=hold.observe(actuator)
                if max(abs(observation[k]) for k in ('roll_rad','pitch_rad'))>cache.tilt_limit_rad:
                    raise ValueError('MCU 倾角超过保护阈值，已停用')
                sensor_healthy=True
            except ValueError as exc:sensor_reason=str(exc)
            measured('sensor_validation_ms',sensor_validation_started)
            state_validation_started=time.monotonic()
            try:
                state,actuator=cache.snapshot(node.get_clock().now().nanoseconds,
                    allow_vision_loss=gate.armed and not (preparation and preparation.active))
                state_healthy=True;reason='状态就绪'
            except ValueError as exc:
                reason=str(exc)
            measured('state_validation_ms',state_validation_started)
            preparing=bool(gate.armed and preparation and preparation.active)
            healthy=sensor_healthy and (preparing or state_healthy)
            if not sensor_healthy:reason=sensor_reason
            elif preparing:reason=preparation.message
            recording_check_started=time.monotonic()
            recording_ready,recording_blocking,recording_message=recording_monitor.poll()
            measured('recording_check_ms',recording_check_started)
            if not recording_ready:
                if recording_blocking:
                    recording_reason=f'训练录包未就绪：{recording_message}；保持停用'
                    reason=recording_reason if healthy else f'{reason}；{recording_reason}'
                    healthy=False
                else:reason+=f'；诊断录包告警（数据不完整）：{recording_message}'
            if trajectory and request_plan:
                if gate.armed:
                    gate.stop();fault_reason='请先停用，再按 R 规划；已请求停用'
                    send(np.zeros(8),False);throttle.fill(0)
                elif healthy:
                    try:
                        plan=preparation.prepare(state);fault_reason=None
                        preview_plan_id=None;save_plan(plan,'preview');preview_plan_id=plan_id
                        if args.trajectory=='collection':
                            from collect_fossen_training import write_preview
                            write_preview(run/'preview',trajectory)
                    except ValueError as exc:fault_reason=str(exc)
                else:fault_reason='状态未就绪，不能规划轨迹：'+reason
            cap=bool(actuator.get('valid_flags',0)&32)
            if args.send and not cap:
                healthy=False
                reason='等待下位机遥测（未发送）' if not actuator else '需刷写外部 MPC 固件（未发送）'
            # First transport frame is always disabled and requires a fresh,
            # observed all-zero output on the matching external firmware.
            if args.send and cap and healthy and actuator.get('motor_enabled_mask')==0:
                if not any(actuator.get('motor_throttle',[1])) and not any(actuator.get('dshot_value',[1])):
                    transport_verified=True
            ekf_status=cache.samples.get('status',(None,None,{}))[2]
            vision_fresh=bool(state_healthy and ekf_status.get('vision_fresh') and ekf_status.get('vision_mode')=='fresh')
            can_arm=vision_fresh and (not args.send or (transport_verified and bool(actuator.get('valid_flags',0)&64)
                                      and actuator.get('motor_enabled_mask')==0))
            was_armed=gate.armed
            auto_request=False
            if automatic is not None and not automatic.finished:
                auto_ready=bool(healthy and can_arm and confirmed_zero and gate.neutral_seen
                    and state is not None and max(abs(state[6:9]))<=.05
                    and max(abs(state[9:]))<=.15 and max(abs(state[[3,5]]))<=np.deg2rad(15)
                    and abs(-state[1]-observation['depth_m'])<=.04
                    and len(actuator.get('motor_throttle',[]))==8
                    and len(actuator.get('dshot_value',[]))==8
                    and not any(actuator['motor_throttle']) and not any(actuator['dshot_value']))
                if auto_ready:
                    try:
                        plan=preparation.prepare(state)
                    except ValueError:
                        auto_ready=False
                auto_request=automatic.tick(now,ready=auto_ready,neutral=command.neutral(),
                                            start_pressed=command.start)
                if auto_request:
                    save_plan(plan,'automatic_continuation');preview_plan_id=plan_id
                elif automatic.cancelled:
                    fault_reason=automatic.cancelled
                else:
                    reason='自动接续：等待定位、可下潜状态、回中及零输出连续正常 2s'
            if command.start and not gate.last_start and not was_armed:
                if not healthy:fault_reason=reason
                elif not command.neutral():fault_reason='请回中摇杆、松开扳机，再按 Start'
                elif not gate.neutral_seen:fault_reason='请先松开 Start 并回中，再按 Start'
                elif not can_arm:fault_reason='等待下位机停用握手，请稍后重新按 Start'
            if automatic is None:gate.tick(command,healthy,can_arm)
            else:automatic.apply_gate(gate,command,healthy,can_arm,auto_request)
            if trajectory and gate.armed and not command.neutral():
                gate.stop();fault_reason='检测到手柄运动输入，轨迹已停用'
            if trajectory and gate.armed and was_armed and preparation.phase=='tracking' and healthy:
                try:
                    trajectory.check(state)
                except ValueError as exc:
                    gate.stop();fault_reason=str(exc);fault_diagnostics=cache.diagnostics()
            if gate.armed and not was_armed:
                try:
                    if sequence is not None:
                        if sequence.started:raise ValueError('本轮已运行过，停止后请重新打开；不会跳过失败组')
                        if not sequence.defer_heading:trajectory.capture_heading(state[4])
                    mpc.reset();fallback.reset();hold.target_depth=None
                    if online:
                        online.reset();cache.take_completed()
                    if preparation:preparation.start(state,observation,now)
                    else:pilot.reset(state)
                    if sequence is not None:
                        sequence.begin()
                        if not sequence.defer_heading:
                            journal.put('initial_heading.json',dict(yaw_unity_rad=trajectory.fixed_yaw,
                                yaw_ros_deg=float(np.degrees(np.arctan2(np.sin(-trajectory.fixed_yaw),np.cos(-trajectory.fixed_yaw)))),
                                polyline=trajectory.config,path_sha256=trajectory.path_sha256,
                                host_time_ns=time.time_ns(),capture='first physical Start'))
                    armed_at=now;next_control=now;watchdog.reset()
                    fault_reason=None;fault_diagnostics=None
                except ValueError as exc:
                    gate.stop();fault_reason=str(exc);send(np.zeros(8),False)
            try:
                was_holding=fallback.active
                fallback.update(gate.armed and not (preparation and preparation.active),vision_fresh,ekf_status.get('age_vision',float('nan')),now,
                                neutral=command.neutral())
                if fallback.active and not was_holding:
                    observation=hold.observe(actuator);hold.enter(observation)
                    if depth_collection:trajectory.on_visual_loss()
                    if not trajectory:pilot.depth=hold.target_depth
                    mpc.reset();next_control=now
                    control_transition='mpc_to_depth_attitude_hold'
                if was_holding and not fallback.active and gate.armed:
                    if trajectory:
                        if depth_collection:trajectory.on_visual_recovery(state)
                        trajectory.check(state);trajectory.segment+=1
                        if depth_collection:save_plan(trajectory.description(),'slow_depth_visual_recovery')
                    else:pilot.reset(state)
                    mpc.reset(hold.previous);next_control=now
                    control_transition='depth_attitude_hold_to_mpc'
                    reason='视觉已恢复，已在回中状态接回 MPC'
                if fallback.active:
                    if fallback.waiting_neutral:
                        reason='视觉已恢复，保持定深；请松开 LT/RT、回中摇杆，随后继续操作，无需按 Start'
                    else:
                        reason=f'视觉降级：定深/横滚/俯仰，水平归零，不保持航向；剩余 {max(0.,fallback.deadline-now):.1f}s'
            except (ValueError,RuntimeError,TimeoutError) as exc:
                gate.stop();fault_reason=str(exc);fault_diagnostics=cache.diagnostics()
                send(np.zeros(8),False)
            if was_armed and not gate.armed:
                if not healthy:
                    fault_reason=reason;fault_diagnostics=cache.diagnostics()
                send(np.zeros(8),False);mpc.reset();fallback.reset();throttle.fill(0)
                if preparation:preparation.stop()
            if gate.armed and args.send and now-armed_at>.2:
                if actuator.get('motor_enabled_mask')!=255 or not actuator.get('valid_flags',0)&128:
                    gate.stop();fault_reason=f'未收到持续使能反馈，已停用（MCU flags={actuator.get("valid_flags",0):#05x}）';send(np.zeros(8),False)
            if not gate.armed and preparation and preparation.active:preparation.stop()
            measured('input_and_validation_ms',validation_started)
            online_started=time.monotonic()
            update_online(cache,online,node.get_clock().now().nanoseconds,
                gate.armed and sensor_healthy and state_healthy and vision_fresh
                and not fallback.active and not (preparation and preparation.active))
            measured('online_update_ms',online_started)
            if now>=next_control:
                next_control=next_deadline(next_control,now,control_period)
                if gate.armed:
                    try:
                        transition_warm_start=None
                        watchdog.begin(now)
                        solve_started=time.monotonic()
                        observation=hold.observe(actuator)
                        if preparation and preparation.active:
                            if preparation.update(observation,state if vision_fresh else None,now):
                                mpc.reset(hold.previous)
                                save_plan(trajectory.description(),'tracking_after_stable_dive')
                                if sequence is not None and sequence.defer_heading:
                                    journal.put('initial_heading.json',dict(yaw_unity_rad=trajectory.yaw,
                                        yaw_ros_deg=float(np.degrees(np.arctan2(np.sin(-trajectory.yaw),np.cos(-trajectory.yaw)))),
                                        common_line=trajectory.description(),host_time_ns=time.time_ns(),
                                        capture='target_depth_and_fresh_visual_EKF_stable'))
                                control_transition='stable_dive_to_horizontal_mpc'
                            reason=preparation.message
                        if preparation and preparation.active:
                            throttle,info=preparation.solve(observation,state if vision_fresh else None)
                        elif fallback.active:
                            throttle,info=hold.solve(observation)
                        else:
                            if sequence is not None and trajectory.elapsed>=trajectory.duration:
                                completed_arm=sequence.current['id']
                                more=sequence.advance()
                                journal.put('sequence_events.jsonl',dict(host_time_ns=time.time_ns(),
                                    completed_arm=completed_arm,next_arm=sequence.current['id'] if more else None,
                                    all_completed=not more,transport_disabled=not more))
                                if not more:raise RuntimeError('轨迹完成，全部对照组完成，已停用')
                                plant,mpc,online=[sequence.current[k] for k in ('plant','mpc','online')]
                                method_label=sequence.current['label']
                                cache.take_completed()
                                transition_warm_start=mpc.reset_applied(actuator['motor_throttle'],actuator['motor_enabled_mask'])
                                if sequence.tracking_comparison:trajectory.select_trial(sequence.current)
                                elif not sequence.line_comparison:trajectory.plan(state,from_preparation=True)
                                trajectory.reset(state,require_stationary=False)
                                save_plan(trajectory.description(),'continuous_method_change')
                                control_transition='continuous_method_change_without_disable'
                            references=pilot.build(state,command)
                            previous_force=mpc.previous.copy() if depth_collection else None
                            if sequence is not None and sequence.current['method'] in ('smc','pid'):
                                throttle,info=mpc.solve_trajectory(state,trajectory,max(0.,trajectory.elapsed-control_period))
                            else:throttle,info=mpc.solve(state,references)
                            if depth_collection:
                                from depth_collection import apply_heave_excitation
                                requested,permitted=trajectory.excitation_request(observation)
                                throttle,info=apply_heave_excitation(mpc,state,references,info,previous_force,requested,permitted)
                            if trajectory:
                                info['reference_states_unity']=references.tolist()
                        if transition_warm_start is not None:
                            info['transition_warm_start']=transition_warm_start
                        measured('solve_wall_ms',solve_started)
                        if not running:raise RuntimeError('stopping')
                        # Reject late or stale results before transmitting. A
                        # slow compute must never refresh the MCU watchdog.
                        cache.sensor_snapshot(node.get_clock().now().nanoseconds)
                        if not fallback.active and not (preparation and preparation.active):
                            cache.frame_state(cache.samples,node.get_clock().now().nanoseconds)
                        watchdog.before_send(time.monotonic())
                        send_started=time.monotonic()
                        send(throttle,True);watchdog.sent(time.monotonic())
                        measured('dispatch_ms',send_started)
                    except (ValueError,RuntimeError,TimeoutError,FloatingPointError,OSError) as exc:
                        gate.stop();mpc.reset();throttle.fill(0);fault_reason=str(exc);send(throttle,False)
                        fault_diagnostics=cache.diagnostics()
                else:
                    throttle.fill(0);send(throttle,False)
                if online and (not gate.armed or fallback.active or (preparation and preparation.active)):
                    online.pause('not_in_valid_visual_MPC')
                collection_reference=(trajectory.reference(max(0.,trajectory.elapsed-control_period))[0].tolist()
                    if (args.trajectory in ('collection','polyline') or sequence is not None) and preparation.phase=='tracking' else None)
                record=dict(host_time_ns=time.time_ns(),control_ros_time_ns=node.get_clock().now().nanoseconds,
                            armed=gate.armed,send=args.send,recording_ready=recording_ready,
                            recording_error=recording_message,recording_blocks_control=recording_blocking,
                            method=sequence.current['method'] if sequence else args.method,
                            comparison_sequence=None if sequence is None else sequence.diagnostics(),
                            online=None if online is None else online.diagnostics(),
                            state_stamp_ns=cache.samples.get('pose',(None,None,None))[1],
                            state_stream_stamps_ns={k:cache.samples.get(k,(None,None,None))[1] for k in ('pose','velocity','imu')},
                            actuator_snapshot=actuator,
                            status=fault_reason or reason,joystick=command.__dict__,target_depth_m=(hold.target_depth
                                if (preparation and preparation.active) or (depth_collection and fallback.active) else pilot.depth),
                            target_yaw_unity_rad=(trajectory.fixed_yaw if args.trajectory=='polyline' and preparation.active else None if preparation and preparation.active else
                                (collection_reference[4] if collection_reference else pilot.yaw)),
                            state_unity=None if state is None else state.tolist(),
                            tracking_error_unity=(np.r_[
                                (state-np.asarray(collection_reference))[:3],
                                np.arctan2(np.sin((state-np.asarray(collection_reference))[3:6]),
                                           np.cos((state-np.asarray(collection_reference))[3:6])),
                                (state-np.asarray(collection_reference))[6:]].tolist()
                                if sequence is not None and sequence.current['method']=='pid'
                                and collection_reference is not None and state is not None else None),
                            motor_enabled_mask=actuator.get('motor_enabled_mask'),throttle=throttle.tolist(),
                            mcu_valid_flags=actuator.get('valid_flags'),mcu_time_ms=actuator.get('mcu_time_ms'),
                            mcu_sequence=actuator.get('mcu_sequence'),
                            state_valid=sensor_healthy and state_healthy and vision_fresh,sensor_state_valid=sensor_healthy,
                            control_mode=(preparation.phase if preparation and preparation.active else
                                (('vision_recovered_wait_neutral' if fallback.waiting_neutral else 'depth_attitude_hold') if fallback.active else
                                 sequence.current['method'] if sequence is not None and sequence.current['method'] in ('smc','pid') else 'mpc')) if gate.armed else 'disabled',
                            control_transition=control_transition,
                            hold_observation=observation,vision_hold_deadline_monotonic=fallback.deadline,
                            trajectory_elapsed_sec=trajectory.elapsed if trajectory else None,
                            trajectory_plan_id=plan_id,
                            trajectory_preview_plan_id=preview_plan_id,
                            automatic_continuation=None if automatic is None else dict(
                                finished=automatic.finished,cancelled=automatic.cancelled,
                                automatic_arm_requested=auto_request),
                            preparation_phase=preparation.phase if preparation else None,
                            preparation_blocking_reasons=list(preparation.blocking_reasons) if preparation else None,
                            preparation_elapsed_sec=now-preparation.started if preparation and preparation.started is not None and gate.armed and preparation.active else None,
                            trajectory_segment=trajectory.segment if trajectory else None,
                            collection_stage=trajectory.stage_description() if args.trajectory=='collection' and trajectory.anchor is not None else None,
                            comparison_stage=trajectory.stage_description() if (args.trajectory=='polyline' or sequence is not None) and trajectory.anchor is not None else None,
                            collection_reference_state_unity=collection_reference,
                            depth_collection_reference=(trajectory.stage_description() if depth_collection and
                                preparation.phase=='tracking' else None),
                            depth_collection_excitation=(info.get('heave_excitation') if depth_collection and
                                gate.armed and not fallback.active and preparation.phase=='tracking' else
                                dict(requested_upward_force_n=0.,effective_upward_force_n=0.,permitted=False)) if depth_collection else None,
                            trajectory_reference_unity=trajectory.point(max(0.,trajectory.elapsed-control_period))[0].tolist() if trajectory and preparation.phase=='tracking' else None,
                            input_diagnostics=cache.diagnostics(),
                            fault_diagnostics=fault_diagnostics,
                            solver=info if gate.armed else None,
                            runtime_timing=dict(stage_max,
                                control_start_gap_ms=None if watchdog.start_gap_sec is None else watchdog.start_gap_sec*1000,
                                enabled_send_gap_ms=None if watchdog.send_gap_sec is None else watchdog.send_gap_sec*1000,
                                compute_to_dispatch_ms=None if watchdog.compute_sec is None else watchdog.compute_sec*1000,
                                journal_high_water=journal.pending_high_water,
                                idle_gc_collections=collector.collections,
                                last_idle_gc_pause_ms=collector.last_pause_ms,
                                display_dropped_views=display.dropped_views))
                stage_max.clear()
                enqueue_started=time.monotonic()
                journal.put('control.jsonl',record)
                measured('journal_enqueue_ms',enqueue_started)
                publish_started=time.monotonic()
                debug_pub.publish(String(data=json.dumps(record,allow_nan=False)))
                measured('debug_publish_ms',publish_started)
                if not gate.armed and preparation and preparation.active:preparation.stop()
            if not display.due(time.monotonic()):
                measured('loop_ms',loop_started)
                time.sleep(.002)
                continue
            view_started=time.monotonic()
            depth='--' if state is None else f'{-state[1]:.3f} m'
            if (fallback.active or (preparation and preparation.active)) and observation is not None:
                depth=f'{observation["depth_m"]:.3f} m（压力）'
            yaw='--' if state is None else f'{-np.degrees(state[4]):.1f}° (ROS)'
            roll=pitch='--'
            if state is not None:
                q=np.asarray(cache.samples['pose'][2][1],dtype=float)
                r=quaternion_matrix(q/np.linalg.norm(q))
                roll=f'{np.degrees(np.arctan2(r[2,1],r[2,2])):.1f}°'
                pitch=f'{np.degrees(np.arcsin(np.clip(-r[2,0],-1,1))):.1f}°'
                yaw=f'{np.degrees(np.arctan2(r[1,0],r[0,0])):.1f}°'
            if preparation and preparation.active and observation is not None:
                roll=f'{np.degrees(observation["roll_rad"]):.1f}°（IMU）'
                pitch=f'{np.degrees(observation["pitch_rad"]):.1f}°（IMU）'
                if not vision_fresh:yaw+='（视觉未就绪）'
            target='--' if pilot.depth is None else f'{pilot.depth:.3f} m'
            if preparation and preparation.active:target=f'{hold.target_depth:.3f} m → {preparation.target_depth:.2f} m'
            diagnostics=cache.diagnostics();ekf=diagnostics.get('status',{})
            vision=diagnostics.get('vision',{});refraction=diagnostics.get('refraction',{})
            def age_text(value):return f'{value:.3f}s' if isinstance(value,(int,float)) else '--'
            controller_suffix='' if sequence is not None and sequence.current['method'] in ('smc','pid') else ' MPC'
            lines=[f'{method_label}{controller_suffix} | {args.control_hz} Hz | {"实际发送" if args.send else "预览：不发送"} | {"已启动" if gate.armed else "已停用"}',
                   f'深度 {depth}  期望 {target}  roll {roll}  pitch {pitch}  yaw {yaw} (ROS)',
                   ('轨迹自动执行：Start 启停；停用时按 R 规划；摇杆/扳机输入会中止' if trajectory else
                    '右杆：前后/横移速度；左杆：偏航；LT 上浮 / RT 下潜；Start 启停'),
                   f'最大前进 {args.forward_speed:.2f} m/s  横移 {args.lateral_speed:.2f} m/s  偏航 {args.yaw_rate:.2f} rad/s  倾斜限值 {args.tilt_limit_deg:.0f}°  线速度保护 {LINEAR_SPEED_LIMIT_MPS:.2f} m/s',
                   f'手柄 {joy.get_name()} | Start=button {mapping.start_button}',
                   f'状态：{fault_reason or reason}',
                   f'反馈使能位：{actuator.get("motor_enabled_mask",0):#04x} | 求解 {info.get("elapsed_sec",0)*1000:.1f} ms',
                   f'输入 前进 {command.forward:+.2f} 左移 {command.left:+.2f} 左转 {command.yaw_ccw:+.2f} 上浮 {command.up:.2f} 下潜 {command.down:.2f}',
                   f'视觉 {ekf.get("vision_mode","--")} | 位姿距更新 {age_text(ekf.get("age_vision"))} | 标签 {vision.get("detected_ids",[])} | 检测消息距接收 {age_text(vision.get("receive_age_sec"))}',
                   f'折射 {refraction.get("mode","--")} | {refraction.get("constrained_reject_reason","--")} | 距接收 {age_text(refraction.get("receive_age_sec"))}']
            if online:
                lines[-1]+=f' | 在线窗 {len(online.online.history)}/40  偏置范数 {np.linalg.norm(plant.bias):.4f}  已接受 {online.accepted}'
            if args.trajectory=='polyline':
                yaw_target=np.degrees(np.arctan2(np.sin(-trajectory.fixed_yaw),np.cos(-trajectory.fixed_yaw)))
                lines[3]=f'保持初始航向 {yaw_target:+.1f}° (ROS) | 不设偏航对齐阶段 | '+(f'连续第 {sequence.index+1}/{len(sequence.arms)} 组' if sequence else '定深后直接开始路线')
                if sequence is not None and not sequence.started:
                    lines[3]='首次 Start 时记录当前航向，五组共用；不需人工对齐旧航向 | 五方法连续运行'
            if sequence is not None and sequence.line_comparison:
                lines[3]=f'第 {sequence.index+1}/{len(sequence.arms)} 组：{method_label} | 各两次往返'
                if len(sequence.arms)>1:lines[3]+=' | 组间保持水下、自动接续'
                if preparation.phase!='tracking':lines[3]+=' | 到深度且视觉稳定后锁定航向与共同路线'
                if trajectory.anchor is not None and preparation.phase=='tracking':
                    phase=trajectory.stage_description()['speed_phase']
                    phase_text={'acceleration':'加速','cruise':'恒速','deceleration':'减速',
                                'initial_hold':'起点保持','final_hold':'终点保持'}[phase]
                    lines[2]=f'直线中段恒速 {trajectory.speed:.2f} m/s | 当前：{phase_text} | 深度 {args.dive_depth:.2f} m | {args.control_hz} Hz'
            if sequence is not None and sequence.tracking_comparison:
                trial=sequence.current
                lines[3]=f'连续第 {sequence.index+1}/{len(sequence.arms)} 回合 | {method_label} | 20 Hz | 定深 {args.dive_depth:.2f} m'
                lines[3]+=f' | 轨迹倾角 {trajectory.tracking_tilt_limit_deg:g}°'
                if preparation.phase=='tracking':
                    stage=trajectory.stage_description()
                    lines[2]=('低速转场（不计跟踪误差）' if not stage['scored'] else
                              f'{"直线往返" if trial["route"]=="line" else "八字一圈"}：{stage["scoring_elapsed_sec"]:.1f}/{trajectory.scored_duration:.1f}s')
            if recorder and args.trajectory=='collection':
                stage=trajectory.stage_description() if trajectory.anchor is not None else {}
                cycle_text=f' | 连续第 {stage.get("cycle",0)+1} 轮' if trajectory.continuous else ''
                lines[3]=f'训练录包：{"就绪" if recording_ready else "等待话题"} | 导出 {args.training_hz} Hz | split={args.collection_split} | 世界路线 {stage.get("route","未规划")}{cycle_text}'
                if depth_collection:
                    lines[3]+=f' | 深度参考变化 {stage.get("reference_depth_rate_mps",0)*100:+.2f} cm/s'
            elif recorder:
                lines.append(f'诊断录包：{"就绪" if recording_ready else "等待话题"} | 原始传感器与状态'+
                             (' | 同步图像' if args.record_images else ''))
            lines.append((f'直接深度目标 {preparation.target_depth:.2f} m | 入场容差 ±{preparation.depth_tolerance*100:g} cm | 稳定 {preparation.stable_sec:.1f}s | 准备最长 {preparation.timeout:.0f}s'
                          if preparation else f'上浮目标速度 {args.depth_rate:.2f} m/s | 下潜目标速度 {args.descent_rate:.2f} m/s | 失视觉最多 {args.vision_hold_timeout:.1f}s，恢复后松扳机回中即可继续'))
            plan_view=None
            if trajectory:
                planned=trajectory.anchor is not None
                plan_view=dict(anchor=trajectory.anchor[:3].tolist() if planned else None,
                    endpoint=trajectory.endpoint.tolist() if planned else None,
                    direction=trajectory.direction.tolist() if planned else None,
                    depth=trajectory.depth,distance=trajectory.distance,speed=trajectory.speed,
                    elapsed=trajectory.elapsed,duration=trajectory.duration,
                    phase=preparation.phase,active=preparation.active,
                    target_depth=preparation.target_depth,blocking_reasons=list(preparation.blocking_reasons))
                if args.trajectory in ('collection','polyline','repeated') and planned:
                    plan_view.update(path=trajectory.path_unity,
                        bounds=trajectory.description_bounds,
                        collection_stage=trajectory.stage_description())
            display.publish(dict(monotonic=time.monotonic(),lines=lines,throttle=throttle.tolist(),
                trajectory=plan_view,position=None if state is None else state[:3].tolist()))
            measured('display_enqueue_ms',view_started)
            if now-last_print>1:
                journal.put('console',f'{"SEND" if args.send else "SHADOW"} armed={gate.armed} depth={depth} target={target} yaw={yaw} | {fault_reason or reason}')
                last_print=now
            if args.exit_after_trajectory:
                feedback=cache.samples.get('actuator')
                complete=completed_zero_feedback(gate.armed,fault_reason or reason,actuator,
                    None if feedback is None else feedback[0],now)
                if complete:
                    if completed_zero_since is None:completed_zero_since=now
                    elif now-completed_zero_since>=.5:running=False
                else:completed_zero_since=None
            measured('loop_ms',loop_started)
            time.sleep(.002)
    except BaseException as exc:
        fault_reason=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        gate.stop()
        if stream_started:
            for _ in range(5):
                try:send(np.zeros(8),False)
                except OSError:pass
                time.sleep(.02)
        if sock:sock.close()
        recording_flushed=recorder.close() if recorder else None
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        pygame.quit()
        if display:display.close()
        logs_flushed=journal.close() if journal else False
        if collector:collector.close()
        lockfile.close()
        (run/'shutdown.json').write_text(json.dumps(dict(disable_frames_attempted=stream_started,
            logs_flushed=logs_flushed,recording_flushed=recording_flushed,last_fault=fault_reason,
            note='Exit requests disable; physical stop must be confirmed from fresh telemetry or MCU watchdog'))+'\n')


if __name__=='__main__':main()
