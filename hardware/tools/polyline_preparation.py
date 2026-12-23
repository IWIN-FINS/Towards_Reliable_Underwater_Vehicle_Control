"""Common descent with initial-heading hold; no yaw alignment stage or gate."""
from __future__ import annotations

import time
import numpy as np

from fossen_mpc import DivePreparation,vertical_box_qp,wrapped


class PolylinePreparation(DivePreparation):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        axes=self.hold.force_map.estimator.axes
        self.horizontal=np.flatnonzero(np.abs(axes[:,2])<1e-8)
        self.matrix=self.hold.force_map.estimator.matrix[np.ix_([0,1,5],self.horizontal)]
        if len(self.horizontal)!=4 or np.linalg.matrix_rank(self.matrix)!=3:
            raise ValueError('Heading hold requires four independent horizontal thrusters')
        self.yaw_forces=np.zeros(4)
        self.settings=dict(controller='pressure_IMU_PD_with_initial_heading_hold',
            maximum_yaw_rate_rps=.12,yaw_error_to_rate_gain=.6,yaw_rate_gain_nms=1.2,
            maximum_yaw_torque_nm=.15,alignment_stage=False,heading_completion_gate=False,
            horizontal_force_target_ros_xy_n=[0.,0.],vision_loss_horizontal='immediate_zero',
            scoring='excluded; same preparation for every dynamics method')

    def prepare(self,state):
        plan=super().prepare(state)
        return dict(plan,heading_preparation=self.settings,
                    anchor_policy='common_fixed_world_anchor_after_depth_and_fresh_vision')

    def validate_start(self,state):
        self.yaw_forces.fill(0.)

    def start(self,state,observation,now):
        super().start(state,observation,now)
        self.message=f'调整至 {self.target_depth:.2f} m：保持深度/姿态及初始航向，水平平移目标为零'

    def solve(self,observation,state=None):
        started=time.perf_counter()
        _,info=self.hold.solve(observation,observation_depth_max=self.acquisition_depth_max)
        force=np.asarray(info['force_n'],dtype=float)
        desired=np.zeros(3)
        if state is None:
            # Never rotate on a retained or predicted absolute heading.
            self.yaw_forces.fill(0.)
            qp=None
        else:
            state=np.asarray(state,dtype=float)
            if state.shape!=(12,) or not np.isfinite(state).all():raise ValueError('Invalid heading hold state')
            error=wrapped(self.line.fixed_yaw-state[4])
            rate=np.clip(self.settings['yaw_error_to_rate_gain']*error,
                         -self.settings['maximum_yaw_rate_rps'],self.settings['maximum_yaw_rate_rps'])
            # Unity yaw/rate have the opposite sign to ROS FLU yaw torque.
            desired[2]=np.clip(-self.settings['yaw_rate_gain_nms']*(rate-state[10]),
                               -self.settings['maximum_yaw_torque_nm'],self.settings['maximum_yaw_torque_nm'])
            ids=self.horizontal;mapping=self.hold.force_map
            slew=self.hold.settings['force_slew_n_per_cycle']
            lo=np.maximum(mapping.lower[ids],self.yaw_forces-slew)
            hi=np.minimum(mapping.upper[ids],self.yaw_forces+slew)
            weighted=np.array([4.,4.,8.])[:,None]*self.matrix
            target=desired*np.array([4.,4.,8.])
            self.yaw_forces,qp=vertical_box_qp(2*(weighted.T@weighted+1e-4*np.eye(4)),
                                            -2*weighted.T@target,lo,hi)
            if not qp['converged']:raise RuntimeError('Heading hold allocation did not converge')
        force[self.horizontal]=self.yaw_forces
        throttle=self.hold.force_map.throttle(force)
        self.hold.previous=force.copy()
        if time.perf_counter()-started>.85*self.line.control_period:
            raise TimeoutError('Depth/heading hold control deadline exceeded')
        return throttle,dict(info,controller=self.settings['controller'],
            force_n=force.tolist(),throttle=throttle.tolist(),
            requested_wrench_x_y_yaw_ros=desired.tolist(),
            allocated_wrench_x_y_yaw_ros=(self.matrix@self.yaw_forces).tolist(),
            heading_target_unity_rad=self.line.fixed_yaw,
            heading_error_unity_rad=None if state is None else float(wrapped(self.line.fixed_yaw-state[4])),
            heading_allocation=qp,elapsed_sec=time.perf_counter()-started)
