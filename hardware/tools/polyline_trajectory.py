"""A frozen world-coordinate polyline shared by all closed-loop methods."""
from __future__ import annotations

import hashlib
import json
import numpy as np

from fossen_mpc import DT, H, LineTrajectory, rotation, wrapped, check_linear_speed
from collection_trajectory import smooth


class PolylineTrajectory(LineTrajectory):
    def __init__(self, config, *, control_period=.05):
        self.config = json.loads(json.dumps(config, allow_nan=False))
        points = np.asarray(config['waypoints_unity_xz_m'], dtype=float)
        self.fixed_yaw = float(config['yaw_unity_rad'])
        self.fixed_depth = float(config['depth_m'])
        speed = float(config['peak_speed_mps'])
        if (points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 20
                or not np.isfinite(points).all() or not np.isfinite(self.fixed_yaw)
                or self.fixed_depth != .6 or not .01 <= speed <= .05
                or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) < .02)):
            raise ValueError('Invalid fixed-world polyline')
        from camera_collection_region import inside_convex
        self.boundary = np.asarray(config['boundary_world_ros_xy_m'], dtype=float)
        if not inside_convex(points, self.boundary).all():
            raise ValueError('Planned reference leaves the reviewed white ROI')
        super().__init__(.3, speed, 1, .2, .65, control_period=control_period)
        self.points = points
        self.fixed_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
        self.fixed_durations = 1.875*self.fixed_lengths/speed
        self.path_duration = float(self.fixed_durations.sum()+4.)
        self.path_sha256 = hashlib.sha256(json.dumps(self.config, sort_keys=True,
                                                  separators=(',', ':')).encode()).hexdigest()
        self.distance = float(self.fixed_lengths.sum())
        self.stages = []

    def plan(self, state, *, from_preparation=False):
        state = np.asarray(state, dtype=float)
        if state.shape != (12,) or not np.isfinite(state).all():
            raise ValueError('Invalid polyline preview state')
        if abs(-state[1]-self.fixed_depth) > .04:
            raise ValueError('折线任务固定目标深度 0.60 m')
        if max(abs(state[[3,5]])) > np.deg2rad(20 if from_preparation else 15):
            raise ValueError('折线规划倾角过大')
        self.depth, self.yaw = self.fixed_depth, self.fixed_yaw
        self.anchor = np.array([self.points[0,0], -self.depth, self.points[0,1], 0., self.yaw, 0.])
        self.endpoint = np.array([self.points[-1,0], -self.depth, self.points[-1,1]])
        self.direction = np.array([1.,0.,0.])
        self.elapsed = 0.; self.segment = 0
        start = state[[0,2]].copy()
        distance = float(np.linalg.norm(start-self.points[0]))
        approach = max(2., 1.875*distance/self.speed)
        self.scoring_start = 2.+approach
        self.duration = self.scoring_start+self.path_duration
        # Approach varies with actual deep-water arrival; scored route does not.
        self.stages = [(0.,2.,start,start,'initial_hold'),
                       (2.,approach,start,self.points[0],'approach')]
        clock = self.scoring_start
        self.stages.append((clock,2.,self.points[0],self.points[0],'start_hold')); clock += 2.
        for i,(a,b,duration) in enumerate(zip(self.points[:-1],self.points[1:],self.fixed_durations)):
            self.stages.append((clock,float(duration),a,b,f'leg_{i+1}')); clock += float(duration)
        self.stages.append((clock,2.,self.points[-1],self.points[-1],'finish_hold'))
        self.stage_starts = np.array([s[0] for s in self.stages])
        return self.description()

    def _stage(self, t):
        return self.stages[int(np.clip(np.searchsorted(self.stage_starts,t,side='right')-1,
                                      0,len(self.stages)-1))]

    def point(self, t):
        start,duration,a,b,_ = self._stage(float(t))
        q,dq = smooth((t-start)/duration)
        p = a+(b-a)*q
        v = (b-a)*dq/duration
        return np.array([p[0],-self.depth,p[1]]), np.array([v[0],0.,v[1]])

    def reference(self, t):
        position,velocity = self.point(t)
        pose = np.r_[position,0.,self.yaw,0.]
        return np.r_[pose, rotation(pose[None])[0].T@velocity,0.,0.,0.],velocity

    def description(self):
        if self.anchor is None:return None
        self.path_unity = [self.point(t)[0].tolist() for t in np.linspace(0,self.duration,301)]
        self.description_bounds = [[p[0],-self.depth,p[1]] for p in self.boundary]
        return dict(kind='fixed_world_polyline_comparison', path_sha256=self.path_sha256,
            anchor_unity=self.anchor.tolist(),endpoint_unity=self.endpoint.tolist(),
            path_unity=self.path_unity,bounds_unity=self.description_bounds,
            waypoints_unity_xz_m=self.points.tolist(),yaw_unity_rad=self.yaw,
            depth_m=self.depth,maximum_reference_speed_mps=self.speed,distance_m=self.distance,
            duration_sec=self.duration,scoring_start_sec=self.scoring_start,
            scoring_duration_sec=self.path_duration,control_period_sec=self.control_period,
            prediction_dt_sec=DT,mpc_prediction_boundary_check=False,
            actual_center_boundary_check=False,tracking_depth_error_stop_m=None,
            approach_excluded_from_paired_metrics=True,
            heading_alignment_before_approach=False,heading_error_stop=False,
            stages=[dict(start_sec=s[0],duration_sec=s[1],name=s[4]) for s in self.stages])

    def check(self, state):
        if self.anchor is None:raise ValueError('请先在停用时按 R 核对固定折线')
        state = np.asarray(state,dtype=float)
        if state.shape != (12,) or not np.isfinite(state).all():raise ValueError('Invalid tracking state')
        if max(abs(state[[3,5]])) > np.deg2rad(20):raise ValueError('轨迹倾角超过 20°，已停用')
        check_linear_speed(state)

    def build(self, state, command):
        if not command.neutral():raise ValueError('手柄运动输入，折线任务已停用')
        self.check(state)
        if self.elapsed >= self.duration:raise RuntimeError('轨迹完成，已停用')
        if np.linalg.norm((np.asarray(state)[:3]-self.point(self.elapsed)[0])[[0,2]]) > .20:
            raise ValueError('轨迹水平跟踪误差超过 0.20 m，已停用')
        refs = np.array([self.reference(self.elapsed+(j+1)*DT)[0] for j in range(H)])
        self.elapsed += self.control_period
        return refs

    def stage_description(self):
        clock = max(0.,self.elapsed-self.control_period)
        return dict(route=self._stage(clock)[4],scored=clock>=self.scoring_start,
                    scoring_elapsed_sec=max(0.,clock-self.scoring_start),path_sha256=self.path_sha256)

    def capture_heading(self,yaw):
        if not np.isfinite(yaw):raise ValueError('Invalid initial heading')
        self.fixed_yaw=float(wrapped(yaw));self.config['yaw_unity_rad']=self.fixed_yaw
        self.path_sha256=hashlib.sha256(json.dumps(self.config,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.yaw=self.fixed_yaw
        if self.anchor is not None:self.anchor[4]=self.yaw
