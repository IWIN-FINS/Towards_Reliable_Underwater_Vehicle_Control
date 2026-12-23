"""SMC hardware adapter. Offline math only; no ROS or actuator transport."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

from fossen_mpc import FossenMPC, box_qp, rotation

HANDOFF=Path(__file__).resolve().parents[2]/'hardware-smc-krbf-handoff'
ALGORITHM=HANDOFF/'algorithms.py'
_manifest=json.loads((HANDOFF/'MANIFEST.json').read_text())
if hashlib.sha256(ALGORITHM.read_bytes()).hexdigest()!=_manifest['algorithms.py']:
    raise ValueError('SMC handoff algorithm hash mismatch')
_spec=importlib.util.spec_from_file_location('hardware_smc_algorithm',ALGORITHM)
_core=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_core)
smc_world=_core.smc_world


def rotation_vector(matrix):
    """Principal SO(3) logarithm, with stable zero and pi branches."""
    r=np.asarray(matrix,float)
    if r.shape!=(3,3) or not np.isfinite(r).all():raise ValueError('Expected finite rotation3x3')
    sine_axis=.5*np.array([r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1]])
    sine=float(np.linalg.norm(sine_axis));cosine=float(np.clip((np.trace(r)-1)*.5,-1.,1.))
    angle=float(np.arctan2(sine,cosine))
    if angle<1e-7:return sine_axis*(1+angle*angle/6)
    if np.pi-angle<1e-5:
        # Largest diagonal selects a well-conditioned column of I+R near pi.
        symmetric=(r+r.T+2*np.eye(3))*.25
        axis=symmetric[:,int(np.argmax(np.diag(symmetric)))].copy()
        axis/=np.linalg.norm(axis)
        if sine>1e-12 and axis@sine_axis<0:axis=-axis
        return angle*axis
    return angle/sine*sine_axis


class SMCController(FossenMPC):
    """Reuse only the common force reset, DShot rounding and slew interface.

    solve() keeps the handoff sliding gains with a body SO(3) attitude frame,
    body-axis inertia and reference-velocity drag feedforward. Its only QP is
    an eight-force static constrained allocator, never a prediction/MPC solve.
    Hardware
    force envelopes replace simulation wrench limits; calibration, throttle
    limits and first-move slew are shared with the hardware MPC experiments.
    """
    def __init__(self,plant,force_map,*,control_period=.05,heading=0.):
        super().__init__(plant,force_map,control_period=control_period)
        self.nominal=plant.nominal
        if np.any(np.asarray(self.nominal['spring'])!=0):
            raise ValueError('SMC uses the commissioned zero-stiffness hardware profile')
        self.allocator_regularization=.04
        matrix=force_map.matrix
        self.allocator=matrix.T@np.linalg.solve(matrix@matrix.T+self.allocator_regularization*np.eye(6),np.eye(6))
        r=rotation(np.array([[0.,0.,0.,0.,heading,0.]]))[0]
        world_matrix=np.r_[r@matrix[:3],r@matrix[3:]]
        self.world_wrench_limits=np.abs(world_matrix)@np.maximum(-force_map.lower,force_map.upper)
        self.body_wrench_limits=np.abs(matrix)@np.maximum(-force_map.lower,force_map.upper)
        self.wrench_limits=self.body_wrench_limits.copy()
        self.force_scale=np.maximum(-force_map.lower,force_map.upper)
        self.normalized_matrix=matrix/self.body_wrench_limits[:,None]
        self.allocation_penalty=self.allocator_regularization/self.force_scale**2
        self.allocation_hessian=2*(self.normalized_matrix.T@self.normalized_matrix+
            np.diag(self.allocation_penalty))
        self.settings=dict(algorithm='SMC hardware adaptation: archived sliding gains; body SO(3) attitude, body inertia, reference drag',
            lambda_diagonal=[1.,1.,1.,2.,2.,2.],switching_gain=[.3,.3,.3,.6,.6,.6],
            boundary_layer=[.03,.03,.03,.05,.05,.05],
            feedforward='same nominal body-axis mass/drag coefficients; drag at transported reference velocity, never measured-rate cancellation',
            inertia='rotate world translational virtual acceleration to body before applying diagonal effective mass',
            state='world position and COM linear velocity; body rotation-vector error, angular velocity and moment',
            attitude_error='Log(R_current.T @ R_reference); encoded as reference=0, p=-error in original SMC algebra',
            attitude_reference_rate='R_current.T @ R_reference @ omega_reference_body',
            attitude_reference_acceleration='R_current.T @ alpha_reference_world - omega_body cross omega_reference_in_current_body',
            reference='current same-tick analytic trajectory; central difference of known reference velocity at +/-10 ms',
            allocation='eight-force static box QP; normalized body-wrench tracking plus normalized force-change penalty; bounds and slew inside solve',
            allocation_objective='||(B f - tau_body)/body_envelope||^2 + 0.04 ||(f - f_previous)/force_envelope||^2',
            allocation_regularization=self.allocator_regularization,
            allocation_kkt_tolerance=2e-5,
            method_change='hardware SMC variant; not identical to archived measured-velocity drag cancellation or unconstrained allocation',
            wrench_limits_body=self.body_wrench_limits.tolist(),
            reference_heading_world_envelope=self.world_wrench_limits.tolist(),
            wrench_limit_source='absolute calibrated hardware body force/moment envelope; all actual per-channel bounds remain inside allocator',
            force_slew_n_per_sec=self.force_slew/control_period,control_period_sec=control_period,
            prediction_model=False,online_learning=False)

    def inputs(self,state,reference,reference_acceleration):
        state=np.asarray(state,float);reference=np.asarray(reference,float)
        acceleration=np.asarray(reference_acceleration,float)
        if (state.shape!=(12,) or reference.shape!=(12,) or acceleration.shape!=(6,)
                or not np.isfinite(np.r_[state,reference,acceleration]).all()):
            raise ValueError('Expected finite state12, current reference12 and world acceleration6')
        r=rotation(state[None,:6])[0];rr=rotation(reference[None,:6])[0]
        attitude_error=rotation_vector(r.T@rr)
        velocity=np.r_[r@state[6:9],state[9:12]]
        reference_omega=r.T@rr@reference[9:12]
        rv=np.r_[rr@reference[6:9],reference_omega]
        ra=np.r_[acceleration[:3],r.T@acceleration[3:]-np.cross(state[9:12],reference_omega)]
        return dict(p=np.r_[state[:3],-attitude_error],v=velocity,
            reference=np.r_[reference[:3],np.zeros(3)],referenceVelocity=rv,
            referenceAcceleration=ra,mass=self.nominal['mass'],linear=self.nominal['linearDrag'],
            quadratic=self.nominal['quadraticDrag'],spring=self.nominal['spring'],
            bias=self.nominal['bias'],limits=self.wrench_limits)

    def solve_current(self,state,reference,reference_acceleration,*,reference_time=None):
        started=time.perf_counter();cpu_started=time.process_time()
        q=self.inputs(state,reference,reference_acceleration)
        # Evaluate only the archived virtual-acceleration sliding law here.
        # The archive's diagonal coefficients cannot multiply world-axis
        # accelerations when the hardware coefficients are defined in body.
        virtual_q=dict(q,mass=np.ones(6),linear=np.zeros(6),quadratic=np.zeros(6),
            spring=np.zeros(6),bias=np.zeros(6),limits=np.full(6,np.finfo(float).max))
        acceleration,_=smc_world(virtual_q)
        r=rotation(np.asarray(state)[None,:6])[0]
        body_acceleration=np.r_[r.T@acceleration[:3],acceleration[3:]]
        reference_velocity=np.r_[r.T@q['referenceVelocity'][:3],q['referenceVelocity'][3:]]
        inertia_request=np.asarray(q['mass'])*body_acceleration
        drag_feedforward=np.asarray(q['linear'])*reference_velocity+np.asarray(q['quadratic'])*reference_velocity*abs(reference_velocity)
        # Constant buoyancy is world vertical; moment bias is already body.
        bias=np.r_[r.T@np.asarray(q['bias'])[:3],np.asarray(q['bias'])[3:]]
        raw_request=inertia_request+drag_feedforward-bias
        body_request=np.clip(raw_request,-self.body_wrench_limits,self.body_wrench_limits)
        world_request=np.r_[r@body_request[:3],r@body_request[3:]]
        component_request=np.r_[world_request[:3],body_request[3:]]
        requested=self.allocator@body_request  # Diagnostic old unconstrained allocator only.
        lower=np.maximum(self.force_map.lower,self.previous-self.force_slew)
        upper=np.minimum(self.force_map.upper,self.previous+self.force_slew)
        target=body_request/self.body_wrench_limits
        gradient=-2*(self.normalized_matrix.T@target+self.allocation_penalty*self.previous)
        force,allocation=box_qp(self.allocation_hessian,gradient,lower,upper,
            np.clip(self.previous,lower,upper),iterations=400,tolerance=2e-5)
        if not allocation['converged']:raise RuntimeError('SMC static allocation did not satisfy KKT tolerance')
        throttle=self.force_map.throttle(force)
        elapsed=time.perf_counter()-started
        if elapsed>self.budget:raise TimeoutError(f'SMC deadline exceeded: {elapsed:.3f}s')
        self.previous=force.copy();self.sequence=np.repeat(force[None],8,axis=0)
        return throttle,dict(controller='smc',elapsed_sec=elapsed,cpu_elapsed_sec=time.process_time()-cpu_started,
            control_period_sec=self.control_period,prediction_dt_sec=None,
            reference_time_sec=reference_time,reference_state_unity=np.asarray(reference).tolist(),
            reference_acceleration_world=np.asarray(reference_acceleration).tolist(),
            smc_inputs={k:np.asarray(v).tolist() for k,v in q.items()},
            smc_component_frames=['world_translation','body_attitude'],
            virtual_acceleration_world_translation_body_attitude=acceleration.tolist(),
            body_virtual_acceleration=body_acceleration.tolist(),
            reference_velocity_body=reference_velocity.tolist(),
            inertia_body_wrench=inertia_request.tolist(),drag_feedforward_body_wrench=drag_feedforward.tolist(),
            bias_body_wrench=bias.tolist(),unclamped_requested_body_wrench=raw_request.tolist(),
            smc_component_wrench=component_request.tolist(),
            requested_world_wrench=world_request.tolist(),requested_body_wrench=body_request.tolist(),
            allocated_body_wrench=(self.force_map.matrix@force).tolist(),
            allocation_error_body_wrench=(self.force_map.matrix@force-body_request).tolist(),
            unconstrained_force_n=requested.tolist(),force_n=force.tolist(),throttle=throttle.tolist(),
            allocation=allocation,
            wrench_saturated=bool(np.any(abs(raw_request)>self.body_wrench_limits)),
            force_or_slew_limited=bool(np.any((force-lower<1e-6)|(upper-force<1e-6))),
            prediction=None)

    def solve(self,state,references):
        """Offline/warmup hold interface; live routes use solve_trajectory()."""
        references=np.asarray(references,float)
        if references.ndim!=2 or references.shape[1]!=12 or not len(references):
            raise ValueError('Expected reference array Nx12')
        return self.solve_current(state,references[0],np.zeros(6))

    def solve_trajectory(self,state,trajectory,reference_time):
        # Differentiate only a known reference function, never observations.
        reference,_=trajectory.reference(reference_time)
        eps=.01
        _,vp=trajectory.point(reference_time+eps)
        _,vm=trajectory.point(reference_time-eps)
        acceleration=np.r_[(vp-vm)/(2*eps),np.zeros(3)]
        return self.solve_current(state,reference,acceleration,reference_time=reference_time)
