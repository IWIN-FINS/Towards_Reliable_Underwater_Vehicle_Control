"""Smooth, fixed pool-world excitation paths inside the overhead camera ROI."""
from __future__ import annotations

from dataclasses import dataclass,replace
import numpy as np

from fossen_mpc import DT,H,LineTrajectory,rotation,wrapped,control_period_seconds,check_linear_speed

ROUTES=('world_x','world_y','diagonals','rectangle','ellipse','figure8','raster','yaw','boundary','excitation')
DEFAULT_ROUTES=tuple(route for route in ROUTES if route not in ('boundary','excitation'))


def smooth(t):
    t=min(1.,max(0.,float(t)))
    return t**3*(10.-15.*t+6.*t*t),30.*t*t*(1.-t)**2


@dataclass
class Stage:
    route:str
    speed:float
    duration:float
    start:float
    a:np.ndarray|None=None
    b:np.ndarray|None=None
    edge_points:np.ndarray|None=None
    edge_lengths:np.ndarray|None=None
    condition:dict|None=None


class CollectionTrajectory(LineTrajectory):
    """Geometry is fixed in pool-world XY; body yaw only affects attitude.

    The first leg moves from the observed deep-water position to the region
    center. All subsequent routes cover the same fixed region, returning to its
    center. Visual fallback pauses time and never moves the region or endpoints.
    """
    def __init__(self,region,routes=DEFAULT_ROUTES,speeds=(.03,.05),repeats=1,
                 yaw_amplitude=.20,seed=281,*,control_period=.05,
                 route_margin=.10,boundary_tolerance=.05,continuous=False,coverage=None):
        if (not routes or any(r not in ROUTES for r in routes) or not speeds
                or not np.isfinite([*speeds,yaw_amplitude]).all()
                or not all(.01<=v<=.08 for v in speeds)
                or not isinstance(repeats,int) or not 1<=repeats<=5
                or not .05<=yaw_amplitude<=.30):
            raise ValueError('Invalid collection routes, speeds, repeats or yaw amplitude')
        if not isinstance(continuous,bool):raise ValueError('Continuous must be a boolean')
        self.continuous=continuous
        self.region=region;self.routes=tuple(routes);self.speeds=tuple(speeds);self.repeats=repeats
        if 'boundary' in routes and not region.center_roi:
            raise ValueError('Boundary lap requires the white center ROI')
        if (not np.isfinite([route_margin,boundary_tolerance]).all()
                or not .05<=route_margin<=.25 or not 0<=boundary_tolerance<=.05):
            raise ValueError('Invalid route margin or boundary tolerance')
        self.route_margin=float(route_margin);self.boundary_tolerance=float(boundary_tolerance)
        span=region.upper-region.lower
        self.route_inset=np.maximum(self.route_margin,.10*span)
        self.route_half=.5*span-self.route_inset
        if np.any(self.route_half<.025):raise ValueError('Camera region too narrow for route margin')
        self.guard_lower=region.lower-self.boundary_tolerance
        self.guard_upper=region.upper+self.boundary_tolerance
        if region.center_roi:
            self.route_margin=self.boundary_tolerance=0.
            self.route_inset=np.zeros(2);self.route_half=.5*span
            self.guard_lower=region.guard_lower;self.guard_upper=region.guard_upper
        self.yaw_amplitude=yaw_amplitude;self.seed=int(seed)
        self.coverage=dict(heading_offsets_deg=[0.,90.,180.,-90.],block_seconds=600.)
        if coverage is not None:self.coverage.update(coverage)
        headings=np.asarray(self.coverage['heading_offsets_deg'],dtype=float)
        block=self.coverage['block_seconds']
        if (headings.ndim!=1 or not 1<=len(headings)<=8 or not np.isfinite(headings).all()
                or np.any(np.abs(headings)>180) or not np.isfinite(block) or not 60<=block<=1200):
            raise ValueError('Invalid excitation headings or block duration')
        self.active_condition=None
        self.schedule_template=None;self._description_cache=None
        self.control_period=control_period_seconds(control_period)
        self.depth_min,self.depth_max=.20,.65
        self.anchor=None;self.elapsed=0.;self.depth=None;self.yaw=None;self.segment=0
        self.direction=np.array([1.,0.,0.]);self.endpoint=None
        self.distance=float(max(region.upper-region.lower));self.speed=max(speeds)
        self.stages=[];self.duration=0.

    def _add(self,route,speed,duration,a=None,b=None,edge_points=None,edge_lengths=None):
        self.stages.append(Stage(route,speed,float(duration),self.duration,a,b,edge_points,edge_lengths,
                                 None if self.active_condition is None else dict(self.active_condition)))
        self.duration+=float(duration)

    def _schedule(self,start):
        self.stages=[];self.duration=0.
        center=(self.region.lower+self.region.upper)/2
        # Keep a metric braking band even along the narrow camera dimension.
        half=self.route_half
        zero=np.r_[center,0.]
        def dwell(point):self._add('dwell',0.,2.,point,point)
        def leg(route,speed,a,b):
            a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
            duration=max(2.,1.875*np.linalg.norm(b[:2]-a[:2])/speed,
                         1.875*abs(b[2]-a[2])/.08)
            self._add(route,speed,duration,a,b)
        dwell(start);leg('approach_center',min(self.speeds),start,zero);dwell(zero)
        self.loop_start=self.duration
        if self.schedule_template is not None:
            stages,duration=self.schedule_template
            self.stages.extend(replace(s,start=self.loop_start+s.start) for s in stages)
            self.duration=self.loop_start+duration
            self.stage_starts=np.array([s.start for s in self.stages])
            return
        rng=np.random.default_rng(self.seed)
        for _ in range(self.repeats):
            for speed in self.speeds:
                for route in self.routes:
                    # Randomize travel direction per session, reproducibly;
                    # world geometry remains independent of the vehicle yaw.
                    sign=float(rng.choice([-1,1]));x,y=half
                    if route=='excitation':
                        self._excitation(speed,zero,half,rng,leg)
                        continue
                    if route=='boundary':
                        polygon=np.array(self.region.boundary_world)
                        polygon=polygon[np.r_[True,np.linalg.norm(np.diff(polygon,axis=0),axis=1)>1e-7]]
                        if np.linalg.norm(polygon[0]-polygon[-1])<1e-7:polygon=polygon[:-1]
                        previous=polygon-np.roll(polygon,1,axis=0)
                        following=np.roll(polygon,-1,axis=0)-polygon
                        cosine=np.sum(previous*following,axis=1)/(
                            np.linalg.norm(previous,axis=1)*np.linalg.norm(following,axis=1))
                        corners=np.flatnonzero(cosine<.8)
                        if len(corners)!=4:raise ValueError('White boundary lap requires four distinct corners')
                        # One millimeter numerical inset prevents projection
                        # roundoff/chord interpolation from lying outside an
                        # exact image edge. It is not a board-radius margin.
                        toward=center-polygon
                        polygon+=.001*toward/np.linalg.norm(toward,axis=1)[:,None]
                        first=int(corners[0]);points=np.r_[polygon[first:],polygon[:first+1]]
                        corners=(corners-first)%len(polygon)
                        corners=np.r_[np.sort(corners),len(polygon)]
                        entrance=np.r_[points[0],0.]
                        leg('approach_boundary',speed,zero,entrance)
                        for first,last in zip(corners,corners[1:]):
                            edge=points[first:last+1]
                            lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(edge,axis=0),axis=1))]
                            self._add('boundary',speed,max(2.,1.875*lengths[-1]/speed),
                                      edge_points=edge,edge_lengths=lengths)
                        leg('return_center',speed,entrance,zero);dwell(zero)
                        continue
                    positions={'world_x':[[x,0,0],[-x,0,0]],
                        'world_y':[[0,y,0],[0,-y,0]],
                        'diagonals':[[x,y,0],[-x,-y,0],[-x,y,0],[x,-y,0]],
                        'rectangle':[[-x,-y,0],[x,-y,0],[x,y,0],[-x,y,0],[-x,-y,0]],
                        'raster':[[-x,-y,0],[x,-y,0],[x,-y/3,0],[-x,-y/3,0],
                                  [-x,y/3,0],[x,y/3,0],[x,y,0],[-x,y,0]],
                        'yaw':[[0,0,self.yaw_amplitude],[0,0,-self.yaw_amplitude]]}
                    if route in ('ellipse','figure8'):
                        # Begin at the left/right end, then traverse with an
                        # eased phase and zero endpoint velocity/acceleration.
                        edge=zero+np.array([sign*x,0,0])
                        leg(route,speed,zero,edge)
                        derivative=np.hypot(x,y*(2 if route=='figure8' else 1))
                        self._add(route,speed,1.875*2*np.pi*derivative/speed,
                                  np.array([sign,0.,0.]),None)
                        leg(route,speed,edge,zero)
                    else:
                        previous=zero
                        for offset in [*positions[route],[0,0,0]]:
                            point=zero+sign*np.asarray(offset)
                            leg(route,speed,previous,point);previous=point
                    dwell(zero)
        self.stage_starts=np.array([s.start for s in self.stages])
        if 'excitation' in self.routes:
            # World routes are fixed. Reanchoring at depth changes only the
            # entrance and heading origin, without regenerating hundreds of
            # randomized stages inside a 20 Hz actuator cycle.
            self.schedule_template=([replace(s,start=s.start-self.loop_start)
                                     for s in self.stages if s.start>=self.loop_start],
                                    self.duration-self.loop_start)

    def _excitation(self,speed,zero,half,rng,leg):
        """Time-balanced conditions, world-fixed geometry, bounded C2 transitions."""
        previous=zero.copy()
        for heading_deg in self.coverage['heading_offsets_deg']:
            heading=float(np.deg2rad(heading_deg))
            # Choose the nearest equivalent heading; the reference remains
            # continuous at +/-pi while physical attitude uses periodic errors.
            heading=previous[2]+wrapped(heading-previous[2])
            home=zero+np.array([0.,0.,heading])
            self.active_condition=dict(speed_mps=speed,heading_offset_deg=float(heading_deg),
                                       block_seconds=float(self.coverage['block_seconds']))
            leg('heading_transition',speed,previous,home)
            block_end=self.duration+self.coverage['block_seconds']
            # Explicit 15% yaw excitation; heading changes add further yaw data.
            yaw_end=self.duration+.15*self.coverage['block_seconds']
            point=home.copy()
            while self.duration<yaw_end:
                for offset in (self.yaw_amplitude,-self.yaw_amplitude,0.):
                    target=home+np.array([0.,0.,offset])
                    leg('yaw_excitation',speed,point,target);point=target
            count=0
            while self.duration<block_end-12.:
                kind=count%5
                axis=(np.array([1.,0.]) if kind==0 else np.array([0.,1.]) if kind==1
                      else np.array([1.,rng.choice([-1.,1.])]) if kind in (2,3)
                      else rng.uniform(-1.,1.,2))
                if np.linalg.norm(axis)<.2:axis=np.array([1.,.5])
                axis=axis/max(1.,np.max(np.abs(axis)))
                delta=half*axis*float(rng.choice([.25,.50,.85,1.]))*rng.choice([-1.,1.])
                pause=float(rng.uniform(2.,6.))
                # A complete out/back/reversal fits the remaining block.
                remaining=block_end-self.duration
                distance_budget=max(0.,remaining-pause-3.)*speed/(1.875*4.)
                delta*=min(1.,distance_budget/max(np.linalg.norm(delta),1e-12))
                if np.linalg.norm(delta)<.04:break
                twist=float(rng.uniform(-self.yaw_amplitude,self.yaw_amplitude)) if kind in (3,4) else 0.
                a=home+np.r_[delta,twist];b=home+np.r_[-delta,-twist]
                # Shrink coupled yaw until the rate-limited round trip also fits.
                def total():
                    return sum(max(2.,1.875*np.linalg.norm(q[:2]-p[:2])/speed,
                                   1.875*abs(q[2]-p[2])/.08)
                               for p,q in ((home,a),(a,b),(b,home)))+pause
                if total()>remaining:
                    a[2]=b[2]=home[2]
                if total()>remaining:break
                name=('world_x_excitation','world_y_excitation','diagonal_excitation',
                      'coupled_excitation','random_excitation')[kind]
                leg(name,speed,home,a)
                self._add('dwell',0.,pause,a,a)
                leg(name,speed,a,b);leg(name,speed,b,home)
                count+=1
            if self.duration<block_end:
                self._add('dwell',0.,block_end-self.duration,home,home)
            previous=home
        leg('heading_transition',speed,previous,zero)
        self._add('dwell',0.,2.,zero,zero)
        self.active_condition=None

    def local(self,t):
        t=max(0.,float(t))
        if self.continuous and t>=self.duration:
            t=self.loop_start+(t-self.duration)%(self.duration-self.loop_start)
        else:t=min(self.duration,t)
        index=max(0,int(np.searchsorted(self.stage_starts,t,side='right'))-1)
        stage=self.stages[index]
        phase,rate=smooth((t-stage.start)/stage.duration);rate/=stage.duration
        if stage.edge_points is not None:
            length=stage.edge_lengths[-1];distance=phase*length
            i=min(len(stage.edge_lengths)-2,max(0,int(np.searchsorted(stage.edge_lengths,distance,side='right'))-1))
            ds=stage.edge_lengths[i+1]-stage.edge_lengths[i]
            vector=stage.edge_points[i+1]-stage.edge_points[i]
            value=np.r_[stage.edge_points[i]+vector*(distance-stage.edge_lengths[i])/ds,0.]
            velocity=np.r_[vector/ds*rate*length,0.]
        elif stage.b is not None:
            value=stage.a+phase*(stage.b-stage.a);velocity=rate*(stage.b-stage.a)
        else:
            center=(self.region.lower+self.region.upper)/2;half=self.route_half
            theta=2*np.pi*phase;omega=2*np.pi*rate;sign=stage.a[0]
            mult=2 if stage.route=='figure8' else 1
            value=np.r_[center+sign*half*np.array([np.cos(theta),np.sin(mult*theta)]),0.]
            velocity=sign*np.r_[half*np.array([-np.sin(theta),mult*np.cos(mult*theta)])*omega,0.]
        return value,velocity,index,stage.route

    def plan(self,state,*,from_preparation=False):
        state=np.asarray(state,dtype=float)
        if state.shape!=(12,) or not np.isfinite(state).all():raise ValueError('Invalid trajectory anchor')
        if abs(-state[1]-self.region.depth)>.04:raise ValueError('采集路线固定在 0.6 m 目标深度附近规划')
        if max(abs(state[[3,5]]))>np.deg2rad(20 if from_preparation else 15):
            raise ValueError('采集规划倾角过大')
        if not self.region.center_roi and not self.region.contains(state[[0,2]]):
            raise ValueError('请先将潜器移入预览中的相机安全区域')
        self.anchor=state[:6].copy();self.anchor[[3,5]]=0.;self.anchor[1]=-self.region.depth
        self._description_cache=None
        self.yaw=float(state[4]);self.depth=self.region.depth;self.elapsed=0.;self.segment=0
        center=(self.region.lower+self.region.upper)/2
        self.endpoint=np.array([center[0],-self.depth,center[1]])
        self._schedule(np.r_[state[[0,2]],0.])
        return self.description()

    def reference(self,t):
        world,velocity,_,_=self.local(t)
        pose=np.array([world[0],-self.depth,world[1],0.,self.yaw+world[2],0.])
        world_velocity=np.array([velocity[0],0.,velocity[1]])
        body_velocity=rotation(pose[None])[0].T@world_velocity
        return np.r_[pose,body_velocity,0.,velocity[2],0.],world_velocity

    def point(self,t):
        ref,velocity=self.reference(t);return ref[:3],velocity

    def description(self):
        if self.anchor is None:return None
        if self._description_cache is not None:return self._description_cache
        times=sorted(set(np.linspace(0,self.duration,201).tolist()+[s.start for s in self.stages]))
        path=[[self.local(t)[0][0],-self.depth,self.local(t)[0][1]] for t in times]
        self.path_unity=path
        lo,hi=self.guard_lower,self.guard_upper
        bounds=[[lo[0],-self.depth,lo[1]],[hi[0],-self.depth,lo[1]],
                [hi[0],-self.depth,hi[1]],[lo[0],-self.depth,hi[1]]]
        if self.region.center_roi:
            bounds=[[p[0],-self.depth,p[1]] for p in self.region.boundary_world]
        self.description_bounds=bounds
        result=dict(kind='camera_world_training_routes',anchor_unity=self.anchor.tolist(),
            endpoint_unity=self.endpoint.tolist(),path_unity=path,bounds_unity=bounds,
            camera_region=self.region.describe(),distance_m=self.distance,
            route_inset_xy_m=self.route_inset.tolist(),
            boundary_tolerance_m=self.boundary_tolerance,
            guard_lower_xy_m=self.guard_lower.tolist(),guard_upper_xy_m=self.guard_upper.tolist(),
            mpc_prediction_boundary_check=False,
            actual_center_boundary_check=not self.region.center_roi,
            predicted_tag_corners_must_remain_inside_roi=False,
            boundary_lap_numeric_inset_m=.001 if 'boundary' in self.routes else None,
            maximum_reference_speed_mps=self.speed,duration_sec=self.duration,
            continuous=self.continuous,loop_start_sec=self.loop_start,
            loop_duration_sec=self.duration-self.loop_start,
            completion_policy='repeat_until_manual_stop_or_fault' if self.continuous else 'stop_at_end',
            routes=list(self.routes),speeds_mps=list(self.speeds),repeats=self.repeats,
            seed=self.seed,yaw_amplitude_rad=self.yaw_amplitude,
            coverage=self.coverage if 'excitation' in self.routes else None,
            heading_policy=('multiple_heading_conditions; path_fixed_in_world' if 'excitation' in self.routes
                            else 'hold_initial_yaw_except_explicit_yaw_sweep; path_fixed_in_world'),
            tracking_depth_error_stop_m=None,control_period_sec=self.control_period,prediction_dt_sec=DT,
            stages=[dict(index=i,route=s.route,speed_mps=s.speed,start_sec=s.start,duration_sec=s.duration,
                         condition=s.condition)
                    for i,s in enumerate(self.stages)])
        self._description_cache=result
        return result

    def reset(self,state,*,require_stationary=True):
        # DivePreparation acquires this anchor only after reaching depth.
        super().reset(state,require_stationary=require_stationary)

    def check(self,state):
        if self.anchor is None:raise ValueError('停用时按 R 预览采集路线')
        state=np.asarray(state,dtype=float)
        if state.shape!=(12,) or not np.isfinite(state).all():raise ValueError('Invalid trajectory state')
        if max(abs(state[[3,5]]))>np.deg2rad(20):raise ValueError('轨迹倾角超过 20°，已停用')
        expected=self.reference(self.elapsed)[0]
        if abs(wrapped(state[4]-expected[4]))>.45:raise ValueError('轨迹航向偏差过大，已停用')
        # In white-ROI experiments the polygon constrains reference planning
        # only. Crossing it must not disarm or prevent acquiring a deep anchor.
        if not self.region.center_roi and (
                np.any(state[[0,2]]<self.guard_lower) or np.any(state[[0,2]]>self.guard_upper)):
            raise ValueError('接近相机可见区域边界，已停用')
        check_linear_speed(state)

    def _tag_points(self,state):
        from dynamics_thrust import C
        rr=C@rotation(np.asarray(state)[None,:6])[0]@C.T
        roll=np.arctan2(rr[2,1],rr[2,2]);pitch=np.arcsin(np.clip(-rr[2,0],-1,1))
        yaw=np.arctan2(rr[1,0],rr[0,0])
        return self.region.tag_corners(np.asarray(state)[[0,2]],yaw,
            self.region.surface+state[1],roll,pitch)

    def check_visibility(self,state):
        if self.region.center_roi:return  # White boundary applies to the center only.
        # The operator's image ROI is never expanded by the world tolerance.
        points=self._tag_points(state)
        from camera_collection_region import inside_convex
        if not inside_convex(self.region.world_to_pixel(points),self.region.roi).all():
            raise ValueError('标签板接近画面边界，已停用')

    def build(self,state,command):
        if not command.neutral():raise ValueError('手柄运动输入，采集路线已停用')
        self.check(state);self.check_visibility(state)
        if not self.continuous and self.elapsed>=self.duration:raise RuntimeError('轨迹完成，已停用')
        current,_=self.point(self.elapsed)
        if np.linalg.norm((np.asarray(state)[:3]-current)[[0,2]])>.20:
            raise ValueError('轨迹水平跟踪误差超过 0.20 m，已停用')
        refs=np.array([self.reference(self.elapsed+(j+1)*DT)[0] for j in range(H)])
        self.elapsed+=self.control_period
        return refs

    def stage_description(self):
        _,_,i,name=self.local(max(0.,self.elapsed-self.control_period))
        clock=max(0.,self.elapsed-self.control_period)
        cycle=(1+int((clock-self.duration)//(self.duration-self.loop_start))
               if self.continuous and clock>=self.duration else 0)
        return dict(index=i,route=name,speed_mps=self.stages[i].speed,cycle=cycle,
                    continuous=self.continuous,condition=self.stages[i].condition)

