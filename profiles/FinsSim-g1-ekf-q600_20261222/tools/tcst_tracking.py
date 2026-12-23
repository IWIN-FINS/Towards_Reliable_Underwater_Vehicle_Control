"""TCST 7b on the fixed real-vehicle G1 predictor. No simulation weights."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from finshybrid.predictor import Model
from finshybrid.scales import VS
from run_line_comparison import ROOT, WORKSPACE, MODEL, EXPECTED_MODEL, digest
from tcst_calibrated_bias import BiasCalibration


XBOX = dict(yaw_axis=0,forward_axis=4,lateral_axis=3,up_axis=2,down_axis=5,start_button=7)
ORIGINAL = WORKSPACE/'FinsSim-private'
REFERENCE = ORIGINAL/'ros2_ws/runtime/fossen_mpc/g1_multistep_bias_no_extra_mass_20261109_0150'
VALIDATION = ROOT/'assets/validation.npz'
FUSION = ROOT/'assets/vertical_candidate.yaml'
VERTICAL = dict(vertical_process_model='continuous_white_acceleration',
                vertical_acceleration_noise=3.0,vertical_position_noise=.0001)
FIRMWARE = WORKSPACE/'FineSUB-v4pro1'
BUILD = FIRMWARE/'cmake-build-external-mpc'
IMAGE = BUILD/'bin/Robomaster_A.bin'
ESTIMATOR = Path(__file__).with_name('tcst_calibrated_bias.py')
PINNED = {
    MODEL: EXPECTED_MODEL,
    ESTIMATOR: '1803da98a6b05d991122d60b2b333078760bd4b8b60b10a3da5d61f7bf9f5e5b',
    VALIDATION: 'f3b126aca9332a9a957276dda1396098e75885489c3da4103bb6b94df5649ec1',
    FUSION: 'a66d0d8f3d9125f81e3d4dc39764f9fb7366273f2bfeaa0e049030e2fc7a0d7e',
    ROOT/'ros2_ws/src/state_estimation/state_estimation/filters.py': '7dc5b1e9a8cfb4073b43f33c064caeed909df7898e14c771c2c29bbea66530b1',
    ROOT/'ros2_ws/src/state_estimation/state_estimation/state_fusion_node.py': '47af1a1820644e29404dde62a570a2db3af32a36650db12ff4637778592fba5a',
    ROOT/'tools/g1_mpc.py': '0425b1a1172eed4df561629e4c039405ebd3dc5dbf0afa374e4194e7711989fc',
    ROOT/'tools/fossen_mpc_kernel.cpp': 'd34009528b3b97a444dc1a5421495c355105e6bfd8226dbe455070f95290174d',
    IMAGE: 'd101a20bed9eb51f22e6a4842462e4013e1986c84a99cf3af951755c88157c29',
    REFERENCE/'tracking_config.json': 'aa52480d3c178fb609e9c812c9183776a0b8d37382b463777afa3268d735f3ce',
    REFERENCE/'state_fusion.yaml': '90219922a4eda100683e112493f39bb3bf45e6013829fcdb290ede623ccb323a',
    REFERENCE/'region.json': 'a86b4933f1cc6a8f657fd4ac0d509c4b46942db7ee25ba05afcdb6b2dfb8bf39',
}


def sources():
    bridge = ROOT/'ros2_ws/src/hardware_bridge/hardware_bridge'
    return [*PINNED, Path(__file__), BUILD/'CMakeCache.txt', FIRMWARE/'CMakeLists.txt',
            FIRMWARE/'Components/SUB/V5_SUB.hpp', FIRMWARE/'Interface/Examples/TaskSUB.cpp',
            FIRMWARE/'Services/V5Streamer/Streamer.hpp',
            *(bridge/name for name in ('hardware_bridge_node.py','protocol.py','time_sync.py','transports.py')),
            *(Path(__file__).with_name(name) for name in ('multistep_bias.py','multistep_bias_kernel.cpp'))]


def policy():
    from g1_mpc import TCST_HORIZON_BETA
    if TCST_HORIZON_BETA != (.85, 1., .40, .70, .70, .70):
        raise ValueError('Unexpected channel-wise TCST profile')
    for path, expected in PINNED.items():
        if digest(path) != expected:
            raise ValueError(f'TCST frozen input changed: {path}')
    cache = (BUILD/'CMakeCache.txt').read_text().splitlines()
    if 'FINEMOTE_EXTERNAL_MPC:BOOL=ON' not in cache or 'FINEMOTE_THRUSTER_CHANNEL_TEST:BOOL=OFF' not in cache:
        raise ValueError('Expected external MPC build without channel test')
    # Validate the historical solver, actuator conversion and observer, while
    # freezing the current scheduler and safety checks equally across arms.
    historical = json.loads((REFERENCE/'comparison_plan.json').read_text())
    for name, expected in historical['source_sha256'].items():
        if Path(name).name in ('fossen_mpc.py','fossen_mpc_kernel.cpp','dynamics_thrust.py',
                               'pid_thrust_calibration.json','state_fusion_node.py','filters.py',
                               'run_fossen_mpc.sh','mpc_joystick_mapping.json','multistep_bias.py',
                               'multistep_bias_kernel.cpp') and digest(Path(name)) != expected:
            raise ValueError(f'Historical comparison input changed: {name}')
    model = Model(MODEL)
    with np.load(VALIDATION, allow_pickle=False) as data:
        # The exporter has already divided interval-mean wrench by US.
        states = np.c_[data['pose'],data['velocity']]
        predicted = model.step(model.lift(states),data['u'])
        innovations = data['next_velocity']/VS - predicted[:,7:13]
        if innovations.shape != (1690,6) or not np.isclose(data['dt'], .1):
            raise ValueError('Unexpected hardware validation split')
    calibration = BiasCalibration(tuple(innovations.std(axis=0,ddof=1)),
                                  lambda_max=.5,kappa=2.5,beta=.7)
    depth_q = {'FinsSim-g1-ekf-q450_20261222':450., 'FinsSim-g1-ekf-q600_20261222':600.}[ROOT.name]
    return dict(update_method='per_arm',window=40,minimum_samples=20,forgetting=.98,
                mpc_depth_position_weight=depth_q,
                period_ns=100_000_000, model_sha256=EXPECTED_MODEL,
                validation_sha256=PINNED[VALIDATION], samples=len(innovations), sigma_ddof=1,
                calibration=json.loads(json.dumps(asdict(calibration))),
                methods=dict(g1_online='single_step',g1_multistep='multistep_depth',g1_tcst='tcst'),
                depth_weight_multistep=.25, firmware_file_sha256=PINNED[IMAGE],
                bias_norm_bound=.25, per_update_norm_bound=.01,
                tcst_output='limit MPC input only; raw 7b recursion and diagnostics retained',
                tcst_horizon_beta=list(TCST_HORIZON_BETA),
                tcst_horizon_weights=[[b**j for b in TCST_HORIZON_BETA] for j in range(8)],
                firmware_readback_verified=False, control_period_sec=.05, horizon=8,
                maximum_compute_sec=.075, maximum_cycle_gap_sec=.120, throttle_limit=.18,
                state_gap_limit_ns=100_000_000, tracking_tilt_limit_deg=20.,
                solver='FossenMPC RTI, 4 input blocks, box QP 400 iterations max, tolerance 2e-5',
                cpu_threads_per_library=1,
                reset='zero per trial including transfer; fixed during solve',
                source='completed MCU output intervals; zero-bias innovation for TCST')


def validate(plan, session, control_period):
    expected = policy()
    command = plan['command']
    reference = json.loads((REFERENCE/'comparison_plan.json').read_text())
    # Preserve historical acquisition tolerance while keeping depth-stop protection.
    wanted = [part.replace(str(REFERENCE),str(session)).replace(str(ORIGINAL/'ros2_ws/scripts'),str(ROOT/'ros2_ws/scripts')) for part in reference['command']
              if part!='--disable-vision-hold-depth-stop']
    if plan.get('xbox'):
        mapping=session/'xbox.json'
        if json.loads(mapping.read_text())!=XBOX or digest(mapping)!=plan['source_sha256'][str(mapping)]:
            raise ValueError('Xbox mapping changed')
        wanted += ['--mapping',str(mapping)]
    if (command != wanted or plan['nominal']!=reference['nominal']
            or plan['required_observer']!={**reference['required_observer'],**VERTICAL}
            or plan.get('paper_pair') not in range(1,6) or plan['tcst']!='paired'
            or plan['linear_speed_guard_mps']!=.5):
        raise ValueError('TCST command or shared controller settings changed')
    for path in sources():
        if plan['source_sha256'].get(str(path)) != digest(path):
            raise ValueError(f'TCST source mismatch: {path}')
    if (plan['online_policy'] != expected or control_period != .05 or plan['control_hz'] != 20
            or plan['prediction_dt_sec'] != .1 or plan['depth_m'] != .6
            or plan['payload_condition'] not in ('no_extra_mass','unknown_added_mass')
            or plan['tcst'] not in ('paired','only') or not plan['core_logs_only']
            or plan.get('passive_recording') or not plan['online']
            or digest(session/'models/full_data.json') != EXPECTED_MODEL
            or plan['fixed_heading_unity_rad'] != 2.813977151977564
            or plan.get('resume',{}).get('heading_unity_rad',2.813977151977564) != 2.813977151977564):
        raise ValueError('TCST hardware contract mismatch')
    for name in ('tracking_config.json','state_fusion.yaml','region.json'):
        if digest(session/name) != PINNED[FUSION if name=='state_fusion.yaml' else REFERENCE/name]:
            raise ValueError('TCST reference mismatch: '+name)
    return BiasCalibration(**expected['calibration'])


def diagnostics(selected, scored):
    timing = {}
    for key in ('compute_to_dispatch_ms','online_update_ms','solver_ms'):
        values = [(r.get('solver') or {}).get('elapsed_sec') if key=='solver_ms'
                  else (r.get('runtime_timing') or {}).get(key) for r in scored]
        valid = [v*(1000 if key=='solver_ms' else 1) for v in values if v is not None]
        timing[key] = dict(available=len(valid),missing=len(values)-len(valid))
        if valid:
            timing[key].update(median=float(np.median(valid)),p95=float(np.percentile(valid,95)),
                               above_50ms=sum(v>50 for v in valid))
    updates = {}
    for row in selected:
        update = (row.get('online') or {}).get('last_update') or {}
        if update.get('update_method')=='tcst':
            updates[update['end_ns']]=update
    return dict(timing_ms=timing, solve_ms_median=timing['solver_ms'].get('median'),
                logged_tcst_intervals=len(updates),
                amplitude_limited=sum(u['amplitude_limited'] for u in updates.values()),
                slew_limited=sum(u['slew_limited'] for u in updates.values()))


def paired_differences(results):
    eligible = {(r['repeat'],r['route'],r['method']):r for r in results
                if r['completed'] and r['scored_samples']}
    return [dict(repeat=i,route=route,baseline=method,
                 **{k:eligible[i,route,'g1_tcst'][k]-row[k]
                    for k in ('horizontal_rmse_cm','depth_rmse_cm','yaw_rmse_deg')})
            for (i,route,method),row in eligible.items()
            if method!='g1_tcst' and (i,route,'g1_tcst') in eligible]
