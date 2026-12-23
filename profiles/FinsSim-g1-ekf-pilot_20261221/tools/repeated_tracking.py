"""Fixed world line/figure-eight references for paired repeated trials; no I/O."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

from fossen_mpc import DT, H, control_period_seconds, rotation, check_linear_speed


TCST_PROFILE = 'tcst_repeated_tracking'
TCST_METHODS = ('fossen','g1','g1_online','g1_multistep','g1_tcst')
PAPER_METHODS = ('g1','g1_multistep','g1_tcst')


def trial_schedule(repeats=10,*,include_online=False,online_only=False,routes=None,krbf_only=False,smc_only=False,pid_only=False,tcst=None,paper_pair=None):
    if isinstance(repeats, bool) or int(repeats)!=repeats or not 1<=repeats<=10:
        raise ValueError('Expected one to ten paired rounds')
    if online_only and not include_online:raise ValueError('Online-only schedule requires online compensation')
    if krbf_only and (include_online or online_only):raise ValueError('KRBF has no residual or online bias')
    if smc_only and (krbf_only or include_online or online_only):raise ValueError('SMC has no learned model or online bias')
    if pid_only and (smc_only or krbf_only or include_online or online_only):raise ValueError('PID has no learned model or online bias')
    routes=('line','figure8') if routes is None else tuple(routes)
    if not routes or len(set(routes))!=len(routes) or not set(routes)<= {'line','figure8'}:
        raise ValueError('Expected unique line/figure8 routes')
    methods=('pid',) if pid_only else ('smc',) if smc_only else ('krbf',) if krbf_only else ('g1_online',) if online_only else ('fossen','g1','g1_online') if include_online else ('fossen','g1')
    if paper_pair is not None and (type(paper_pair) is not int or not paper_pair==1
            or tcst!='paired' or repeats!=3 or routes!=('line','figure8')):
        raise ValueError('Paper MPC requires a three-round pilot on both routes')
    if tcst is not None:
        if tcst not in ('paired','only') or krbf_only or smc_only or pid_only or online_only:
            raise ValueError('Invalid TCST comparison')
        methods=TCST_METHODS if tcst=='paired' else ('g1_tcst',)
        if paper_pair is not None:
            methods=PAPER_METHODS
    labels={'fossen':'Fossen','g1':'Fossen＋全量 G1','g1_online':'Fossen＋全量 G1＋在线 bias','krbf':'KRBF 全动力学 MPC','smc':'SMC','pid':'PID'}
    result=[]
    labels.update(g1_multistep='G1＋多步深度 bias',g1_tcst='G1＋TCST 7b')
    for repeat in range(1,repeats+1):
        # The pilot follows the first pair and rotates the third round.
        offset=((paper_pair-1+(repeat-1)//2 if paper_pair else (repeat-1)//2)%len(methods)) if tcst else 0
        forward=tuple((method,route) for route in routes for method in methods[offset:]+methods[:offset])
        for method,route in (forward if repeat%2 else forward[::-1]):
            result.append(dict(id=f'r{repeat:02d}_{method}_{route}',method=method,
                route=route,repeat=repeat,trial=len(result)+1,
                label=f'{labels[method]} / {"直线" if route=="line" else "八字"} / 第 {repeat}/{repeats} 次',
                model=None if method in ('fossen','smc','pid') else 'krbf' if method=='krbf' else 'full_data'))
    assert set(Counter((r['method'],r['route']) for r in result).values())=={repeats}
    return result


def tracking_schedule(plan, _visited=()):
    """Validate an explicit manual restart against the immutable parent events."""
    multistep=plan['profile']=='g1_multistep_depth_repeated_tracking'
    scheduled=trial_schedule(plan['repeats'],tcst=plan['tcst'] if plan['profile']==TCST_PROFILE else None,
                             paper_pair=plan.get('paper_pair'),
                             include_online=multistep or plan['profile']=='fossen_g1_bias_repeated_tracking',
                             online_only=multistep,routes=plan.get('routes'),krbf_only=plan['profile']=='krbf_repeated_tracking',
                             smc_only=plan['profile']=='smc_repeated_tracking',pid_only=plan['profile']=='pid_repeated_tracking')
    resume=plan.get('resume')
    if resume is None:return scheduled
    parent=Path(resume['parent_session']).resolve()
    if parent in _visited:raise ValueError('Cyclic tracking resume chain')
    for filename,key in (('comparison_plan.json','parent_plan_sha256'),
                         ('continuous/sequence_events.jsonl','parent_events_sha256'),
                         ('continuous/initial_heading.json','parent_heading_sha256')):
        if hashlib.sha256((parent/filename).read_bytes()).hexdigest()!=resume[key]:
            raise ValueError('Resume parent hash mismatch: '+filename)
    previous=json.loads((parent/'comparison_plan.json').read_text())
    if plan.get('paper_pair')!=previous.get('paper_pair'):
        raise ValueError('Cannot change paper batch during resume')
    if plan['profile']==TCST_PROFILE and plan['tcst']!=previous['tcst']:
        raise ValueError('Cannot change TCST arms during resume')
    if plan.get('routes',['line','figure8'])!=previous.get('routes',['line','figure8']):
        raise ValueError('Resume experiment conditions differ: routes')
    for key in ('profile','repeats','nominal','control_hz','prediction_dt_sec','depth_m','online','online_policy','required_observer','payload_condition'):
        if plan.get(key)!=previous.get(key):raise ValueError('Resume experiment conditions differ: '+key)
    parent_arms=tracking_schedule(previous,(*_visited,parent))
    if [(a['id'],a['method']) for a in previous['arms']]!=[(a['id'],a['method']) for a in parent_arms]:
        raise ValueError('Invalid parent tracking schedule')
    events=[json.loads(line) for line in (parent/'continuous/sequence_events.jsonl').read_text().splitlines() if line.strip()]
    completed=[e['completed_arm'] for e in events]
    if completed!=[a['id'] for a in parent_arms[:len(completed)]]:
        raise ValueError('Resume requires an ordered completed prefix; no skipped trials')
    for i,event in enumerate(events):
        next_id=parent_arms[i+1]['id'] if i+1<len(parent_arms) else None
        if event.get('next_arm')!=next_id or bool(event.get('all_completed'))!=(next_id is None):
            raise ValueError('Invalid parent completion transition')
    inherited=previous.get('resume',{}).get('completed_prefix_ids',[])
    prefix=inherited+completed
    if prefix!=resume['completed_prefix_ids'] or prefix!=[a['id'] for a in scheduled[:len(prefix)]]:
        raise ValueError('Resume completed prefix mismatch')
    if len(prefix)>=len(scheduled):raise ValueError('Tracking experiment already completed')
    heading=json.loads((parent/'continuous/initial_heading.json').read_text())['yaw_unity_rad']
    if not np.isfinite(heading) or heading!=resume['heading_unity_rad']:
        raise ValueError('Resume heading differs from the recorded heading')
    return scheduled[len(prefix):]


class SpeedProfile:
    """Exact distance integral of smoothstep speed ramps; no endpoint dwell."""
    def __init__(self,distance,speed,ramp=3.):
        if not np.isfinite([distance,speed,ramp]).all() or min(distance,speed,ramp)<=0:
            raise ValueError('Invalid reference speed profile')
        self.distance,self.speed=float(distance),float(speed)
        self.ramp=min(float(ramp),self.distance/self.speed)
        self.cruise=max(0.,self.distance/self.speed-self.ramp)
        self.duration=self.cruise+2*self.ramp

    def at(self,t):
        if t<=0:return 0.,0.,'acceleration'
        if t>=self.duration:return self.distance,0.,'complete'
        if t<self.ramp:
            u=t/self.ramp
            return self.speed*self.ramp*(u**3-.5*u**4),self.speed*(3*u*u-2*u**3),'acceleration'
        if t<self.ramp+self.cruise:
            return self.speed*(.5*self.ramp+t-self.ramp),self.speed,'cruise'
        u=(self.duration-t)/self.ramp
        return self.distance-self.speed*self.ramp*(u**3-.5*u**4),self.speed*(3*u*u-2*u**3),'deceleration'


class RepeatedTrackingTrajectory:
    """Immutable pool-world geometry, one captured heading and unscored transfers.

    Transitions start at the previous REFERENCE endpoint, not the measured
    position: tracking errors must not create discontinuities or move the path.
    Only initial descent completion uses the observed position for entrance.
    """
    def __init__(self,config,*,control_period=.05,heading_unity_rad=None):
        self.config=config
        self.resume_heading=heading_unity_rad
        if heading_unity_rad is not None and not np.isfinite(heading_unity_rad):
            raise ValueError('Invalid resumed heading')
        self.control_period=control_period_seconds(control_period)
        self.tracking_tilt_limit_deg=float(config.get('tracking_tilt_limit_deg',20.))
        if not np.isfinite(self.tracking_tilt_limit_deg) or not 0<self.tracking_tilt_limit_deg<=45.:
            raise ValueError('Tracking tilt limit must be positive and at most 45 degrees')
        self.depth_min,self.depth_max=.20,.65
        self.fixed_depth=float(config['depth_m']);self.speed=float(config['speed_mps'])
        self.transfer_speed=float(config.get('transfer_speed_mps',.05))
        self.distance=float(config['line_distance_m']);self.half=np.asarray(config['figure8_amplitudes_m'],float)
        self.center=np.asarray(config['center_world_xy_m'],float)
        self.lower=np.asarray(config['world_lower_xy_m'],float);self.upper=np.asarray(config['world_upper_xy_m'],float)
        if (self.center.shape!=(2,) or self.half.shape!=(2,) or self.lower.shape!=(2,) or self.upper.shape!=(2,)
                or not np.isfinite(np.r_[self.center,self.half,self.lower,self.upper,self.fixed_depth,self.speed,self.transfer_speed,self.distance]).all()
                or not .225<=self.fixed_depth<=.625 or not .01<=self.transfer_speed<=self.speed<=.10
                or self.distance<.1 or np.any(self.half<=0) or np.any(self.upper<=self.lower)):
            raise ValueError('Invalid repeated tracking geometry')
        self.axis=int(config.get('line_world_axis',0))
        if self.axis not in (0,1):raise ValueError('Line axis must be a pool-world horizontal axis')
        axis=np.eye(2)[self.axis]*self.distance/2
        self.a,self.b=self.center-axis,self.center+axis
        # Exact geometry checks against the frozen inscribed white-box rectangle.
        if np.any(self.center-self.half<self.lower) or np.any(self.center+self.half>self.upper):
            raise ValueError('Figure-eight is outside the white ROI')
        if np.any(np.minimum(self.a,self.b)<self.lower) or np.any(np.maximum(self.a,self.b)>self.upper):
            raise ValueError('Line is outside the white ROI')
        self.parameter=np.linspace(0.,2*np.pi,65537)
        curve=self.curve(self.parameter)
        self.arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]
        self.arc_slope=1/np.hypot(self.half[0]*np.cos(self.parameter),2*self.half[1]*np.cos(2*self.parameter))
        self.line_profile=SpeedProfile(self.distance,self.speed)
        self.eight_profile=SpeedProfile(self.arc[-1],self.speed)
        # Precompute display geometry while disarmed, never sample curves inside
        # a live 50 ms method-switch cycle.
        self.route_paths={
            'line':[[p[0],-self.fixed_depth,p[1]] for p in (self.a,self.b,self.a)],
            'figure8':[[p[0],-self.fixed_depth,p[1]] for p in self.curve(np.linspace(0,2*np.pi,257))]}
        self.depth=self.fixed_depth;self.fixed_yaw=None;self.yaw=None;self.anchor=None
        self.elapsed=0.;self.segment=0;self.trial=None;self.approach=None;self.approach_duration=0.
        self.approach_start=None;self.duration=0.;self.scored_duration=0.
        self.endpoint=None;self.direction=np.array([1.,0.,0.])
        self.path_unity=[]
        polygon=config.get('boundary_world_xy_m',[[*self.lower],[self.upper[0],self.lower[1]],
            [*self.upper],[self.lower[0],self.upper[1]]])
        self.description_bounds=[[p[0],-self.depth,p[1]] for p in polygon]

    def curve(self,t):
        return self.center+np.stack([self.half[0]*np.sin(t),self.half[1]*np.sin(2*t)],axis=-1)

    def select_trial(self,trial):
        if trial['route'] not in ('line','figure8') or trial['method'] not in (*TCST_METHODS,'krbf','smc','pid'):
            raise ValueError('Invalid repeated trial')
        previous=None if self.anchor is None else self.point(self.duration)[0][[0,2]]
        self.trial={k:trial[k] for k in ('id','method','route','repeat','trial','label')}
        if previous is not None:self._entrance(previous)

    def _entrance(self,start):
        self.route_start=self.a.copy() if self.trial['route']=='line' else self.center.copy()
        self.approach_start=np.asarray(start,dtype=float).copy()
        distance=float(np.linalg.norm(self.route_start-self.approach_start))
        # Even tiny nonzero offsets have a short smooth transfer, never a snap.
        self.approach=None if distance<=1e-12 else SpeedProfile(distance,self.transfer_speed)
        self.approach_duration=0. if self.approach is None else self.approach.duration
        self.scored_duration=(2*self.line_profile.duration if self.trial['route']=='line' else self.eight_profile.duration)
        self.duration=self.approach_duration+self.scored_duration
        self.endpoint=np.array([self.route_start[0],-self.depth,self.route_start[1]])
        self.elapsed=0.;self.segment=0
        self.path_unity=[[self.approach_start[0],-self.depth,self.approach_start[1]],
                         *self.route_paths[self.trial['route']]]

    def plan(self,state,*,from_preparation=False):
        state=np.asarray(state,dtype=float)
        if state.shape!=(12,) or not np.isfinite(state).all() or self.trial is None:
            raise ValueError('Select trial and provide a finite state before planning')
        if abs(-state[1]-self.depth)>.04:raise ValueError('Tracking plan requires target depth')
        if max(abs(state[[3,5]]))>np.deg2rad(20 if from_preparation else 15):
            raise ValueError('轨迹规划倾角超限')
        # Called for advisory preview and once again after the stable dive.
        # Trial transitions call select_trial/reset, never plan/capture again.
        self.fixed_yaw=self.yaw=float(state[4] if self.resume_heading is None else self.resume_heading)
        self.anchor=state[:6].copy();self.anchor[4]=self.yaw
        self.anchor[1]=-self.depth;self.anchor[[3,5]]=0.
        self._entrance(state[[0,2]])
        return self.description()

    def reset(self,state,*,require_stationary=True):
        self.check(state)
        if require_stationary and (max(abs(np.asarray(state)[6:9]))>.05 or max(abs(np.asarray(state)[9:]))>.15):
            raise ValueError('请先保持静止')
        self.elapsed=0.;self.segment=0

    def point(self,t):
        if self.trial is None or self.approach_start is None:raise ValueError('Trajectory has not been planned')
        if self.approach is not None and t<self.approach_duration:
            distance,speed,_=self.approach.at(t)
            direction=(self.route_start-self.approach_start)/self.approach.distance
            xy=self.approach_start+distance*direction;velocity=speed*direction
        else:
            t=max(0.,t-self.approach_duration)
            if self.trial['route']=='line':
                half=self.line_profile.duration;back=t>=half
                distance,speed,_=self.line_profile.at(t-half if back else t)
                direction=(self.b-self.a)/self.distance
                xy=(self.b-distance*direction if back else self.a+distance*direction)
                velocity=(-1 if back else 1)*speed*direction
            else:
                distance,speed,_=self.eight_profile.at(t)
                # C1 Hermite inverse arc length: linear table inversion makes
                # position derivatives jump at every table knot. Differentiate
                # this SAME interpolant for the reference velocity.
                i=int(np.clip(np.searchsorted(self.arc,distance,side='right')-1,0,len(self.arc)-2))
                width=self.arc[i+1]-self.arc[i];u=(distance-self.arc[i])/width
                delta=self.parameter[i+1]-self.parameter[i]
                phase=(self.parameter[i]+(u**3-2*u*u+u)*width*self.arc_slope[i]
                       +(-2*u**3+3*u*u)*delta+(u**3-u*u)*width*self.arc_slope[i+1])
                phase_rate=((3*u*u-4*u+1)*self.arc_slope[i]
                            +(-6*u*u+6*u)*delta/width+(3*u*u-2*u)*self.arc_slope[i+1])
                xy=self.curve(phase)
                tangent=np.array([self.half[0]*np.cos(phase),2*self.half[1]*np.cos(2*phase)])
                velocity=speed*tangent*phase_rate
                if t>=self.eight_profile.duration:xy=self.center.copy()
        return np.array([xy[0],-self.depth,xy[1]]),np.array([velocity[0],0.,velocity[1]])

    def reference(self,t):
        position,velocity=self.point(t)
        pose=np.r_[position,0.,self.yaw,0.]
        return np.r_[pose,rotation(pose[None])[0].T@velocity,np.zeros(3)],velocity

    def stage_description(self):
        clock=max(0.,self.elapsed-self.control_period)
        scored=clock>=self.approach_duration
        t=max(0.,clock-self.approach_duration)
        if not scored:phase=self.approach.at(clock)[2]
        elif self.trial['route']=='line':phase=self.line_profile.at(t%self.line_profile.duration)[2]
        else:phase=self.eight_profile.at(t)[2]
        return dict(trial=self.trial['trial'],trial_id=self.trial['id'],repeat=self.trial['repeat'],
            route=self.trial['route'] if scored else 'approach_start',planned_route=self.trial['route'],
            method=self.trial['method'],scored=bool(scored),scoring_elapsed_sec=t,
            speed_phase=phase,cycle=1,scored_duration_sec=self.scored_duration)

    def check(self,state):
        state=np.asarray(state,dtype=float)
        if self.anchor is None or state.shape!=(12,) or not np.isfinite(state).all():
            raise ValueError('请先按 R 核对路线')
        if max(abs(state[[3,5]]))>np.deg2rad(self.tracking_tilt_limit_deg):
            raise ValueError(f'轨迹倾角超过 {self.tracking_tilt_limit_deg:g}°，已停用')
        check_linear_speed(state)

    def build(self,state,command):
        if not command.neutral():raise ValueError('手柄产生运动输入，轨迹已停用')
        self.check(state)
        if self.elapsed>=self.duration:raise RuntimeError('轨迹完成，已停用')
        refs=np.array([self.reference(self.elapsed+(j+1)*DT)[0] for j in range(H)])
        self.elapsed+=self.control_period
        return refs

    def description(self):
        if self.anchor is None:return None
        return dict(kind='paired_world_line_figure8',**self.config,trial=self.trial,
            anchor_unity=self.anchor.tolist(),endpoint_unity=self.endpoint.tolist(),
            yaw_unity_rad=self.yaw,entrance_duration_sec=self.approach_duration,
            scored_duration_sec=self.scored_duration,duration_sec=self.duration,
            path_unity=self.path_unity,bounds_unity=self.description_bounds,
            figure8_length_m=float(self.arc[-1]),actual_center_boundary_check=False,
            heading_error_stop=False,horizontal_tracking_error_stop=False,
            scoring='exclude entrance, dive and vision fallback',
            speed_profile='arc_length_cruise_with_C2_position_ramps; no dwell')
