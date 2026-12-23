"""Slow world-frame depth identification missions; no ROS or transport imports."""
from __future__ import annotations

from dataclasses import replace
import numpy as np

from collection_trajectory import CollectionTrajectory, Stage, smooth
from fossen_mpc import DivePreparation, rotation


def transition_seconds(distance, speed=.005, acceleration=.001):
    """Exact quintic peak factors: max q'=1.875, max |q''|=10/sqrt(3)."""
    if not np.isfinite([distance, speed, acceleration]).all() or speed<=0 or acceleration<=0:
        raise ValueError('Invalid smooth transition limits')
    return max(2., 1.875*abs(distance)/speed,
               np.sqrt(10/np.sqrt(3)*abs(distance)/acceleration))


class DepthCollectionTrajectory(CollectionTrajectory):
    def __init__(self, region, *, profile='pilot', seed=281, control_period=.05,
                 vertical_speed=.005, vertical_acceleration=.001, heave_force_n=.15):
        if (profile not in ('pilot','full') or
                not np.isfinite([vertical_speed,vertical_acceleration,heave_force_n]).all() or
                not 0<vertical_speed<=.005 or not 0<vertical_acceleration<=.001 or
                not 0<=heave_force_n<=.3 or abs(region.depth-.55)>1e-9 or not region.center_roi):
            raise ValueError('Depth collection requires .55 m center, <=.005 m/s, <=.001 m/s² and 0–.3 N excitation')
        super().__init__(region,routes=('world_x',),speeds=(.02,),seed=seed,control_period=control_period)
        self.profile=profile;self.vertical_speed=vertical_speed
        self.vertical_acceleration=vertical_acceleration;self.heave_force_n=heave_force_n
        # These are preparation admission limits, not the commanded depth band.
        self.depth_min,self.depth_max=.20,.80
        self.recoveries=0;self.vision_paused=False
        self.depth_policy='quintic_speed_and_acceleration_limited'

    def _duration(self,a,b):
        return max(transition_seconds(b[3]-a[3],self.vertical_speed,self.vertical_acceleration),
                   1.875*np.linalg.norm(b[:2]-a[:2])/.02)

    def _schedule(self,start):
        self.stages=[];self.duration=0.;self.recoveries=0;self.vision_paused=False
        center=(self.region.lower+self.region.upper)/2
        current=np.r_[start,.55]
        position_policy='hold_deep_anchor'
        def add(name,target=None,hold=0.,force=0.,policy=None):
            nonlocal current
            target=current.copy() if target is None else np.asarray(target,dtype=float)
            duration=float(hold) if hold else self._duration(current,target)
            self.stages.append(Stage(name,.02 if np.linalg.norm(target[:2]-current[:2]) else 0.,
                duration,self.duration,current.copy(),target.copy(),
                condition=dict(profile=self.profile,heave_force_amplitude_n=force,
                               position_policy=policy or position_policy)))
            self.duration+=duration;current=target.copy()
        self.loop_start=0.
        if self.schedule_template is not None:
            template,_,original_anchor=self.schedule_template
            offset=np.r_[np.asarray(start)[:2]-original_anchor,0.,0.]
            clock=0.
            for s in template:
                policy=s.condition['position_policy']
                a=s.a+offset if policy in ('hold_deep_anchor','deep_anchor_to_camera_world') else s.a
                b=s.b+offset if policy=='hold_deep_anchor' else s.b
                duration=self._duration(a,b) if policy=='deep_anchor_to_camera_world' else s.duration
                self.stages.append(replace(s,start=clock,duration=duration,a=a.copy(),b=b.copy()))
                clock+=duration
            self.duration=clock
            self.stage_starts=np.array([s.start for s in self.stages])
            self.endpoint=np.array([self.stages[-1].b[0],-self.stages[-1].b[3],self.stages[-1].b[1]])
            return
        # Acquire this world XY once at target depth. All vertical blocks hold
        # it, without an automatic horizontal transit before the pilot.
        depth_anchor=np.asarray(start)[:2].copy()
        def depth_target(d):return np.r_[depth_anchor,0.,d]
        add('stationary_at_depth_anchor',hold=60.)
        # The pilot is also the first block of the full mission.
        for d in (.57,.53,.58,.52,.55):
            add('small_depth_transition',depth_target(d));add('small_depth_hold',hold=60.)
        add('pilot_final_hold',hold=max(60.,600.-(self.duration-self.loop_start)))
        if self.profile=='full':
            for d in (.40,.50,.60,.70,.55):
                add('multidepth_transition',depth_target(d));add('multidepth_hold',hold=60.)
            for d in (.40,.70,.40,.70,.55):
                add('large_depth_transition',depth_target(d));add('large_depth_hold',hold=25.)
            # Alternating bounded periods, followed by seeded independent levels.
            for d in (.50,.60,.50,.60,.55):
                add('periodic_depth_transition',depth_target(d));add('periodic_depth_hold',hold=15.)
            rng=np.random.default_rng(self.seed)
            for d in rng.choice(np.arange(.40,.701,.025),size=10):
                add('random_depth_transition',depth_target(d));add('random_depth_hold',hold=float(rng.uniform(15,30)))
            for d in (.45,.55,.65):
                add('force_block_approach',depth_target(d));add('force_block_settle',hold=30.)
                add('independent_heave_excitation',hold=120.,force=self.heave_force_n)
            add('xy_block_approach',np.r_[center,0.,.55],policy='deep_anchor_to_camera_world')
            position_policy='camera_world_xy'
            # Small fixed-world movements, checked against the white ROI at
            # all operating depths when the plan is made. No boundary stop.
            half=np.minimum(self.route_half*.4,[.20,.12])
            for offset,d in (([half[0],0],.57),([-half[0],0],.53),
                             ([0,half[1]],.58),([0,-half[1]],.52),([0,0],.55)):
                add('xy_with_slow_heave',np.r_[center+offset,0.,d]);add('xy_depth_hold',hold=30.)
        add('finish_hold',hold=10.)
        self.stage_starts=np.array([s.start for s in self.stages])
        self.endpoint=np.array([current[0],-current[3],current[1]])
        self._validate_planned_visibility()
        self.schedule_template=(list(self.stages),self.duration,depth_anchor)

    def _sample(self,t):
        if not np.isfinite(t):raise ValueError('Nonfinite trajectory time')
        t=float(np.clip(t,0.,self.duration))
        i=max(0,int(np.searchsorted(self.stage_starts,t,side='right'))-1)
        s=self.stages[i];u=float(np.clip((t-s.start)/s.duration,0.,1.))
        q,dq=smooth(u);ddq=60*u*(1-u)*(1-2*u)
        delta=s.b-s.a
        return s.a+q*delta,dq/s.duration*delta,ddq/s.duration**2*delta,i

    def local(self,t):
        p,v,_,i=self._sample(t)
        return p[:3],v[:3],i,self.stages[i].route

    def reference(self,t):
        p,v,_,_=self._sample(t)
        pose=np.array([p[0],-p[3],p[1],0.,self.yaw+p[2],0.])
        world_velocity=np.array([v[0],-v[3],v[1]])
        return np.r_[pose,rotation(pose[None])[0].T@world_velocity,0.,v[2],0.],world_velocity

    def _validate_planned_visibility(self):
        from camera_collection_region import inside_convex
        for stage in self.stages:
            for t in np.linspace(stage.start,stage.start+stage.duration,9):
                p,_,_,_=self._sample(t)
                tag_plane=self.region.center_plane_z+self.region.depth-p[3]
                pixels=self.region.world_to_pixel(np.array([[p[0],p[1],tag_plane]]))
                if not inside_convex(pixels,self.region.roi).all():
                    raise ValueError('慢速升沉路线在部分深度超出白框，请重新选区')
                if p[:2]@self.region.bottom_normal<self.region.bottom_offset-1e-8:
                    raise ValueError('慢速升沉路线超出已内缩的白框底边')

    def build(self,state,command):
        if self.vision_paused:raise ValueError('Vision is paused; depth mission clock must remain frozen')
        result=super().build(state,command)
        self.depth=float(-self.reference(max(0.,self.elapsed-self.control_period))[0][1])
        return result

    def on_visual_loss(self):
        self.vision_paused=True

    def on_visual_recovery(self,state):
        """Replace the interrupted remainder, starting at observed depth at rest.

        Never catch up wall time, jump back to the old reference, or resume a
        nonzero endpoint derivative. Subsequent stage order is unchanged.
        """
        state=np.asarray(state,dtype=float)
        if state.shape!=(12,) or not np.isfinite(state).all():raise ValueError('Invalid recovery state')
        if not .05<=-state[1]<=.80:raise ValueError('Recovery depth outside operating envelope')
        p,_,_,i=self._sample(self.elapsed);old=self.stages[i]
        start=np.array([state[0],state[2],0.,-state[1]])
        # Heading is retained; there is no yaw alignment stage.
        duration=max(self._duration(start,old.b),old.start+old.duration-self.elapsed)
        bridge=Stage('vision_recovery_slow_bridge',.02,duration,self.elapsed,start,old.b.copy(),
            condition=dict(profile=self.profile,heave_force_amplitude_n=0.,interrupted_route=old.route))
        following=[];clock=self.elapsed+duration
        for s in self.stages[i+1:]:
            following.append(replace(s,start=clock));clock+=s.duration
        self.stages=self.stages[:i]+[bridge]+following
        self.stage_starts=np.array([s.start for s in self.stages]);self.duration=clock
        self.recoveries+=1;self.vision_paused=False;self._description_cache=None
        self.depth=float(-state[1])

    def description(self):
        if self.anchor is None:return None
        if self._description_cache is not None:return self._description_cache
        times=np.unique(np.r_[np.linspace(0,self.duration,801),self.stage_starts,self.duration])
        # Vectorize preview/provenance generation: planning also runs once at
        # the deep anchor and on recovery, inside the 50 ms control cycle.
        indices=np.maximum(0,np.searchsorted(self.stage_starts,times,side='right')-1)
        starts=self.stage_starts[indices];durations=np.array([s.duration for s in self.stages])[indices]
        a=np.array([s.a for s in self.stages])[indices];b=np.array([s.b for s in self.stages])[indices]
        u=np.clip((times-starts)/durations,0.,1.);q=u**3*(10-15*u+6*u*u)
        p=a+q[:,None]*(b-a)
        v=30*u*u*(1-u)**2/durations*(b[:,3]-a[:,3])
        acc=60*u*(1-u)*(1-2*u)/durations**2*(b[:,3]-a[:,3])
        amplitudes=np.array([s.condition['heave_force_amplitude_n'] for s in self.stages])[indices]
        force=amplitudes*np.sin(2*np.pi*(times-starts)/40.)*np.sin(np.pi*u)**2
        path=np.c_[p[:,0],-p[:,3],p[:,1]].tolist()
        bounds=[[p[0],-.55,p[1]] for p in self.region.boundary_world]
        self.path_unity=path;self.description_bounds=bounds
        result=dict(kind='slow_depth_identification',profile=self.profile,
            anchor_unity=self.anchor.tolist(),endpoint_unity=self.endpoint.tolist(),
            path_unity=path,bounds_unity=bounds,camera_region=self.region.describe(),
            distance_m=self.distance,maximum_reference_speed_mps=max(s.speed for s in self.stages),
            vertical_block_position_policy='hold_fresh_XY_acquired_at_target_depth; no_initial_center_transit',
            duration_sec=self.duration,continuous=False,loop_start_sec=self.loop_start,
            loop_duration_sec=self.duration-self.loop_start,completion_policy='stop_at_end',
            tracking_depth_error_stop_m=None,control_period_sec=self.control_period,
            mpc_prediction_boundary_check=False,actual_center_boundary_check=False,
            stages=[dict(index=i,route=s.route,speed_mps=s.speed,start_sec=s.start,duration_sec=s.duration,
                         start_depth_m=float(s.a[3]),end_depth_m=float(s.b[3]),condition=s.condition)
                    for i,s in enumerate(self.stages)],
            depth_band_m=[.40,.70],initial_depth_m=.55,
            maximum_depth_reference_speed_mps=self.vertical_speed,
            maximum_depth_reference_acceleration_mps2=self.vertical_acceleration,
            depth_target_policy=self.depth_policy,heave_force_amplitude_n=self.heave_force_n,
            force_direction='positive Unity heave = ROS upward; N after calibrated force mapping',
            vision_recovery='freeze clock; replace interrupted remainder with slow observed-depth bridge',
            visual_recoveries=self.recoveries,
            depth_trace=[dict(t_sec=float(t),depth_m=float(d),depth_rate_mps=float(dv),
                depth_acceleration_mps2=float(da),requested_heave_force_n=float(f))
                for t,d,dv,da,f in zip(times,p[:,3],v,acc,force)])
        self._description_cache=result
        return result

    def stage_description(self):
        t=max(0.,self.elapsed-self.control_period);p,v,a,i=self._sample(t);s=self.stages[i]
        return dict(index=i,route=s.route,cycle=0,continuous=False,condition=s.condition,
            reference_depth_m=float(p[3]),reference_depth_rate_mps=float(v[3]),
            reference_depth_acceleration_mps2=float(a[3]),visual_recoveries=self.recoveries,
            progress_sec=self.elapsed,total_sec=self.duration)

    def excitation_request(self,observation):
        t=max(0.,self.elapsed-self.control_period);p,_,_,i=self._sample(t);s=self.stages[i]
        amplitude=s.condition['heave_force_amplitude_n']
        u=np.clip((t-s.start)/s.duration,0.,1.)
        requested=amplitude*np.sin(2*np.pi*(t-s.start)/40.)*np.sin(np.pi*u)**2
        permitted=(not self.vision_paused and abs(observation['depth_m']-p[3])<=.025
                   and abs(observation['depth_rate_mps'])<=.008
                   and max(abs(observation[k]) for k in ('roll_rad','pitch_rad'))<=np.deg2rad(10))
        return float(requested),bool(permitted)


class DepthCollectionPreparation(DivePreparation):
    """Direct pressure/IMU entry, fresh visual acquisition, then slow sampling."""
    def __init__(self,line,hold,stable_sec=2.,*,depth_tolerance=.02):
        super().__init__(line,hold,.55,stable_sec,60.,depth_tolerance=depth_tolerance)
        self.depth_policy='direct_setpoint'

    def prepare(self,state):
        plan=super().prepare(state)
        plan.update(depth_target_policy=self.depth_policy,
                    collection_depth_target_policy=self.line.depth_policy,
                    entry_horizontal_output='zero',collection_start_position='fresh_XY_at_target_depth')
        return plan

    def update(self,observation,state,now):
        result=super().update(observation,state,now)
        self.message=(f'入场目标 {self.target_depth:.2f} m：压力/IMU 控制、水平输出为零；'+
                      (' / '.join(self.blocking_reasons) if self.active else '定位已恢复，原地开始慢速升沉采集'))
        return result


def apply_heave_excitation(mpc,state,references,info,previous,requested,permitted):
    """Add pure heave in force space with one common scale, preserving torques.

    Physical and first-move slew bounds apply to the COMBINED output. The
    prediction is recomputed, and warm start tracks the command actually sent.
    Actual MCU telemetry remains the only training input authority.
    """
    base=np.asarray(info['force_n'],dtype=float);fmap=mpc.force_map
    ids=np.flatnonzero(np.abs(fmap.estimator.axes[:,2])>.99)
    desired=np.array([0.,1.,0.,0.,0.,0.])
    direction=np.zeros(8);direction[ids]=np.linalg.lstsq(fmap.matrix[:,ids],desired,rcond=None)[0]
    if not np.allclose(fmap.matrix@direction,desired,atol=1e-8):raise ValueError('Cannot allocate pure heave excitation')
    delta=direction*(requested if permitted else 0.)
    lower=np.maximum(fmap.lower,previous-mpc.force_slew)
    upper=np.minimum(fmap.upper,previous+mpc.force_slew)
    scale=1.
    for j in np.flatnonzero(abs(delta)>1e-12):
        scale=min(scale,(upper[j]-base[j])/delta[j] if delta[j]>0 else (lower[j]-base[j])/delta[j])
    scale=float(np.clip(scale,0.,1.));applied=base+scale*delta
    throttle=fmap.throttle(applied)
    info['heave_excitation']=dict(requested_upward_force_n=requested,permitted=permitted,
        effective_upward_force_n=float((fmap.matrix@(applied-base))[1]),scale=scale,
        base_mpc_force_n=base.tolist(),combined_force_n=applied.tolist(),
        gate='fresh_visual_MPC; depth_error<=.025m; rate<=.008m/s; tilt<=10deg')
    info['force_n']=applied.tolist();info['throttle']=throttle.tolist()
    if np.any(abs(applied-base)>1e-12):
        info['mpc_prediction_before_excitation']=info['prediction']
        info['mpc_cost_before_excitation']=info.pop('cost')
        mpc.sequence[0]=applied
        prediction=mpc.plant.rollout(state,mpc.sequence)
        info['prediction']=prediction.tolist()
        mpc.previous=np.asarray(previous).copy()
        info['cost']=mpc.cost(prediction,references,mpc.sequence)
        info['post_excitation_cost_descent_guaranteed']=False
    mpc.previous=applied.copy()
    return throttle,info
