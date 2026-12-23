"""Preload reviewed controllers and switch without a transport disable."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from fossen_mpc import FossenPlant,FossenMPC,LineTrajectory,rotation,check_linear_speed
from g1_mpc import G1Plant,CausalG1Bias
from dkuc_mpc import DKUCPlant
from repeated_tracking import TCST_PROFILE


class ContinuousComparison:
    def __init__(self,plan_path,nominal,force_map,control_period):
        self.path=Path(plan_path).resolve()
        plan=json.loads(self.path.read_text())
        self.tracking_comparison=plan.get('profile') in (TCST_PROFILE,'fossen_g1_repeated_tracking','fossen_g1_bias_repeated_tracking',
                                                        'g1_multistep_depth_repeated_tracking','krbf_repeated_tracking','smc_repeated_tracking','pid_repeated_tracking')
        self.online_method='multistep_depth' if plan.get('profile')=='g1_multistep_depth_repeated_tracking' else 'single_step'
        self.online_policy=dict(plan.get('online_policy') or {})
        calibration=None
        if plan.get('profile')==TCST_PROFILE:
            from tcst_tracking import validate
            calibration=validate(plan,self.path.parent,control_period)
            self.online_method='per_arm'
        if self.online_method=='multistep_depth':
            policy=plan.get('online_policy') or {}
            if policy.get('update_method')!='multistep_depth' or policy.get('depth_weight')!=.25:
                raise ValueError('Multi-step depth experiment requires the evaluated weight 0.25')
        expected=[('fossen','fossen'),('new_g1','g1'),('mixed_g1','g1'),
                  ('new_online','g1_online'),('mixed_online','g1_online')]
        self.line_comparison=plan.get('profile') in (
            'fossen_full_g1_line','fossen_feedback_diagnostic','fossen_full_eight_percent_g1_line',
            'fossen_g1_dkuc_line')
        if plan.get('profile')=='fossen_full_g1_line':expected=[('fossen','fossen'),('full_g1','g1')]
        elif plan.get('profile')=='fossen_feedback_diagnostic':expected=[('fossen','fossen')]
        elif plan.get('profile')=='fossen_full_eight_percent_g1_line':
            expected=[('fossen','fossen'),('full_g1','g1'),('eight_percent_g1','g1')]
        elif plan.get('profile')=='fossen_g1_dkuc_line':
            expected=[('fossen','fossen'),('full_g1','g1'),('dkuc','dkuc')]
        elif self.tracking_comparison:
            from repeated_tracking import tracking_schedule
            scheduled=tracking_schedule(plan)
            expected=[(a['id'],a['method']) for a in scheduled]
            for actual,wanted in zip(plan['arms'],scheduled):
                if any(actual.get(k)!=wanted[k] for k in ('route','repeat','trial','model')):
                    raise ValueError('Repeated trial metadata differs from paired schedule')
        if [(a['id'],a['method']) for a in plan['arms']]!=expected:
            raise ValueError('Comparison methods differ from the reviewed profile')
        self.arms=[];controllers={}
        self.resume_heading=plan.get('resume',{}).get('heading_unity_rad',plan.get('fixed_heading_unity_rad'))
        if self.resume_heading is not None and not np.isfinite(self.resume_heading):
            raise ValueError('Invalid fixed comparison heading')
        self.defer_heading=self.line_comparison or self.tracking_comparison
        for a in plan['arms']:
            is_krbf=a['method']=='krbf'
            model=None if a['model'] is None else self.path.parent/'models'/(a['model'] if is_krbf else f'{a["model"]}.json')
            if model is not None and not model.resolve().is_relative_to(self.path.parent):
                raise ValueError('Model outside comparison session')
            if self.defer_heading and ((a['method'] in ('fossen','smc','pid')) != (model is None)):
                raise ValueError('Fossen must have no model and G1 must have a model')
            if model is not None:
                if is_krbf:
                    from krbf_mpc import KRBFModel,KRBFPlant,model_digest
                    actual_hash=model_digest(model)
                else:actual_hash=hashlib.sha256(model.read_bytes()).hexdigest()
                if self.defer_heading and actual_hash!=a['model_sha256']:
                    raise ValueError('Frozen full-data model hash mismatch')
            cached=controllers.get(a['method']) if self.tracking_comparison else None
            plant=(cached[0] if cached is not None else
                   FossenPlant(nominal,force_map.matrix) if model is None else
                   KRBFPlant(KRBFModel(model),force_map.matrix) if is_krbf else
                   DKUCPlant(model,nominal,force_map.matrix) if a['method']=='dkuc' else
                   G1Plant(model,nominal,force_map.matrix))
            if a['method']=='pid':
                from pid_control import PIDController
                mpc=cached[1] if cached is not None else PIDController(plant,force_map,
                    control_period=control_period,heading=self.resume_heading or 0.)
            elif a['method']=='smc':
                from smc_control import SMCController
                mpc=cached[1] if cached is not None else SMCController(plant,force_map,
                    control_period=control_period,heading=self.resume_heading or 0.)
            else:mpc=cached[1] if cached is not None else FossenMPC(plant,force_map,control_period=control_period)
            mpc.weights[[0,2]]=350.
            if calibration is not None:
                depth_q = self.online_policy['mpc_depth_position_weight']
                if depth_q not in (450.,600.):
                    raise ValueError('Unexpected depth position weight')
                mpc.weights[1] = depth_q
            if calibration is not None and (mpc.budget!=.075 or mpc.force_slew!=.35
                    or force_map.limit!=.18 or nominal!=plan['nominal']):
                raise ValueError('TCST actuator, nominal or solver budget mismatch')
            method=(self.online_policy['methods'].get(a['method']) if calibration is not None
                    else self.online_method if a['method']=='g1_online' else None)
            online=(cached[2] if cached is not None else
                    CausalG1Bias(plant,force_map.estimator,method=method,depth_weight=.25,
                                 strict_grid=calibration is not None,
                                 calibration=calibration if method=='tcst' else None)
                    if method else None)
            if self.tracking_comparison:controllers[a['method']]=(plant,mpc,online)
            self.arms.append(dict(a,plant=plant,mpc=mpc,online=online,
                model_path=None if model is None else str(model),
                model_sha256=None if model is None else actual_hash))
        self.index=0;self.started=False;self.completed=False

    @property
    def current(self):return self.arms[self.index]

    def begin(self):
        if self.started:raise ValueError('本轮连续实验已启动过；停止后请重新打开，禁止跳过失败组')
        self.started=True

    def warmup(self,state):
        result=[];seen=set()
        for a in self.arms:
            if id(a['mpc']) in seen:continue
            seen.add(id(a['mpc']))
            a['mpc'].reset()
            for _ in range(2):
                output,info=a['mpc'].solve(state,np.repeat(np.asarray(state)[None,:],8,axis=0))
                if not np.isfinite(output).all():raise ValueError('Nonfinite warmup output')
            result.append(dict(id=a['id'],warm_solve_ms=1000*info['elapsed_sec']))
            a['mpc'].reset()
        return result

    def advance(self):
        if not self.started or self.completed:raise ValueError('Invalid comparison transition')
        if self.index==len(self.arms)-1:
            self.completed=True
            return False
        self.index+=1
        if self.current['online'] is not None:self.current['online'].reset()
        return True

    def diagnostics(self):
        return dict(index=self.index,arm_id=self.current['id'],label=self.current['label'],
                    route=self.current.get('route'),repeat=self.current.get('repeat'),trial=self.current.get('trial'),
                    started=self.started,completed=self.completed,total=len(self.arms),
                    model_path=self.current['model_path'],model_sha256=self.current['model_sha256'])

    def manifest(self):
        return dict(mode='one_process_continuous_enabled',first_start='physical_Start',
            heading=('captured after target depth and fresh visual EKF stable, shared by all methods'
                     if self.defer_heading else 'captured once at first Start, shared by all methods'),
            transitions='no disable packet, no repeated descent, reset warm start from actual MCU forces',
            faults='stop whole experiment; never skip or automatically retry a failed method',
            online_trial_policy='Each online trial begins with zero bias/history; separate plant from offline G1',
            online_update_method=self.online_method,
            arms=[{k:a[k] for k in ('id','label','method','model_path','model_sha256')} for a in self.arms])


class ComparisonLineTrajectory(LineTrajectory):
    """Constant cruise with smooth speed ramps; freeze the common underwater line."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.ramp_sec=min(3.,.3*self.distance/self.speed)
        self.cruise_sec=self.distance/self.speed-self.ramp_sec
        self.half_period=self.cruise_sec+2*self.ramp_sec
        self.duration=4.+2*self.cycles*self.half_period

    def profile_description(self):
        return dict(speed_profile='constant_cruise_with_smooth_acceleration_and_deceleration',
            cruise_speed_mps=self.speed,acceleration_duration_sec=self.ramp_sec,
            cruise_duration_sec=self.cruise_sec,deceleration_duration_sec=self.ramp_sec,
            one_way_duration_sec=self.half_period,
            cruise_distance_m=self.speed*self.cruise_sec,
            maximum_reference_acceleration_mps2=1.5*self.speed/self.ramp_sec,
            endpoint_dwell_sec=0.,start_dwell_sec=2.,finish_dwell_sec=2.)

    def description(self):
        result=super().description()
        if result is not None:
            result.update(self.profile_description(),kind='constant_cruise_line_out_and_back',
                          heading_error_stop=False,actual_center_boundary_check=False)
        return result

    def point(self,t):
        if t<=2. or t>=self.duration-2.:
            return self.anchor[:3].copy(),np.zeros(3)
        active=t-2.
        leg=min(2*self.cycles-1,int(active/self.half_period))
        local=active-leg*self.half_period
        # Smoothstep velocity has zero acceleration at both ends. Its exact
        # integral keeps position and velocity consistent across phase joins.
        def integral(u):return u**3-.5*u**4
        def smoothstep(u):return 3*u*u-2*u*u*u
        if local<self.ramp_sec:
            u=local/self.ramp_sec
            distance=self.speed*self.ramp_sec*integral(u)
            speed=self.speed*smoothstep(u)
        elif local<self.ramp_sec+self.cruise_sec:
            distance=self.speed*(.5*self.ramp_sec+local-self.ramp_sec)
            speed=self.speed
        else:
            u=np.clip((self.half_period-local)/self.ramp_sec,0.,1.)
            distance=self.distance-self.speed*self.ramp_sec*integral(u)
            speed=self.speed*smoothstep(u)
        if leg%2:distance=self.distance-distance;speed=-speed
        return self.anchor[:3]+distance*self.direction,speed*self.direction

    def reference(self,t):
        position,velocity=self.point(t)
        pose=np.r_[position,self.anchor[3:6]]
        return np.r_[pose,rotation(pose[None])[0].T@velocity,np.zeros(3)],velocity

    def stage_description(self):
        clock=max(0.,self.elapsed-self.control_period)
        active=np.clip(clock-2.,0.,2*self.cycles*self.half_period)
        leg=min(2*self.cycles-1,int(active/self.half_period))
        local=float(active-leg*self.half_period)
        phase=('initial_hold' if clock<2. else 'final_hold' if clock>=self.duration-2.
               else 'acceleration' if local<self.ramp_sec else
               'cruise' if local<self.ramp_sec+self.cruise_sec else 'deceleration')
        return dict(route='start_hold' if clock<2. else 'finish_hold' if clock>=self.duration-2.
                    else f'cycle_{leg//2+1}_'+('out' if leg%2==0 else 'back'),
                    cycle=leg//2+1,speed_phase=phase,scored=True,scoring_elapsed_sec=clock)

    def check(self,state):
        # As for the reviewed polyline: retain tilt, speed and tracking-error
        # guards, with no actual-center boundary or heading-alignment gate.
        if self.anchor is None:raise ValueError('请先按 R 核对直线预览')
        state=np.asarray(state,dtype=float)
        if state.shape!=(12,) or not np.isfinite(state).all():raise ValueError('Invalid line state')
        if max(abs(state[[3,5]]))>np.deg2rad(20):raise ValueError('轨迹倾角超过 20°，已停用')
        check_linear_speed(state)
