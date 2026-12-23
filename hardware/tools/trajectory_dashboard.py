#!/usr/bin/env python3
"""Read-only trajectory diagnostics exported as one offline interactive HTML."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from dynamics_thrust import C, ThrustEstimator

WORKSPACE = Path(__file__).resolve().parents[2]


def rotations(state):
    """Unity ZXY orientation -> ROS FLU rotation; do not relabel Euler angles."""
    a, b, c = state[:, 3], state[:, 4], state[:, 5]
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)
    ru = np.stack([cb*cc+sb*sa*sc, -cb*sc+sb*sa*cc, sb*ca,
                   ca*sc, ca*cc, -sa,
                   -sb*cc+cb*sa*sc, sb*sc+cb*sa*cc, cb*ca], axis=-1).reshape(-1, 3, 3)
    return C.T @ ru @ C


def euler_ros(state):
    r = rotations(state)
    return np.stack([np.arctan2(r[:, 2, 1], r[:, 2, 2]),
                     np.arcsin(np.clip(-r[:, 2, 0], -1, 1)),
                     np.arctan2(r[:, 1, 0], r[:, 0, 0])], axis=1)


def contiguous_derivative(t, values, valid):
    """Differentiate only contiguous valid windows; never bridge vision gaps."""
    result = np.full_like(values, np.nan)
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b-a >= 3:
            result[a:b] = np.gradient(values[a:b], t[a:b], axis=0)
    return result


def finite_json(value):
    if isinstance(value, np.ndarray):return finite_json(value.tolist())
    if isinstance(value, dict):return {k:finite_json(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):return [finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 7) if np.isfinite(value) else None
    if isinstance(value, np.integer):return int(value)
    return value


def build_data(run, trial=-1):
    run = Path(run).resolve()
    source = (run/'control.jsonl').read_bytes()
    rows = []
    lines = source.splitlines()
    for i, line in enumerate(lines):
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines)-1:raise
    spans = []; begin = None
    for i, row in enumerate(rows):
        if row.get('armed') and begin is None:begin = i
        if not row.get('armed') and begin is not None:
            spans.append((begin, i)); begin = None
    if begin is not None:spans.append((begin, len(rows)-1))
    if not spans:raise ValueError('No armed trials in log')
    selected_trial = trial if trial >= 0 else len(spans)+trial
    begin, end = spans[selected_trial]
    start_ns, end_ns = rows[begin]['host_time_ns'], rows[end]['host_time_ns']
    selected = [r for r in rows if start_ns-2_000_000_000 <= r['host_time_ns'] <= end_ns+2_000_000_000]
    t = np.array([(r['host_time_ns']-start_ns)*1e-9 for r in selected])
    if np.any(np.diff(t) <= 0):raise ValueError('Non-monotonic host timestamps')
    n = len(t)
    manifest = json.loads((run/'manifest.json').read_text())
    state = np.array([r.get('state_unity') or [np.nan]*12 for r in selected], dtype=float)
    valid = np.array([bool(r.get('state_valid')) for r in selected]) & np.isfinite(state).all(axis=1)
    modes = [r.get('control_mode', 'disabled') for r in selected]
    armed = np.array([bool(r.get('armed')) for r in selected])
    tracking = armed & (np.array(modes) == 'mpc') & valid
    xyz = state[:, [0, 2, 1]].copy()  # z relative to the water surface.
    angle = np.rad2deg(euler_ros(state))
    angle[~valid] = np.nan
    body_velocity = state[:, [6, 8, 7]].copy()
    body_omega = -state[:, [9, 11, 10]].copy()
    body_velocity[~valid] = np.nan;body_omega[~valid] = np.nan
    xyz[~valid] = np.nan
    obs = [r.get('hold_observation') or {} for r in selected]
    field = lambda key: np.array([o.get(key, np.nan) for o in obs], dtype=float)
    sensor_valid = np.array([bool(r.get('sensor_state_valid')) for r in selected])
    pressure = field('depth_m');pressure[~sensor_valid] = np.nan
    pressure_rate = field('depth_rate_mps');pressure_rate[~sensor_valid] = np.nan
    imu_rp = np.rad2deg(np.stack([field('roll_rad'), field('pitch_rad')], axis=1))
    imu_rp[~sensor_valid] = np.nan
    # Current reference position is logged; reconstruct the velocity at the
    # SAME reference time (solver reference[0] is one horizon step in future).
    ref = np.array([r.get('trajectory_reference_unity') or [np.nan]*3 for r in selected], dtype=float)
    ref_yaw = np.full(n, np.nan);ref_velocity = np.full((n, 3), np.nan)
    along = np.full(n, np.nan);along_ref = np.full(n, np.nan);cross = np.full(n, np.nan)
    plans = {}
    plan_hashes = {}
    for i, row in enumerate(selected):
        if not np.isfinite(ref[i]).all():continue
        pid = str(row['trajectory_plan_id'])
        if pid not in plans:
            path = run/'trajectory_plans'/f'{pid}.json'
            raw = path.read_bytes();plan_hashes[pid] = hashlib.sha256(raw).hexdigest()
            plans[pid] = json.loads(raw)
        plan = plans[pid];anchor = np.array(plan['anchor_unity'])
        direction = (np.array(plan['endpoint_unity'])-anchor[:3])/plan['distance_m']
        depth = plan['distance_m'];speed = plan['maximum_reference_speed_mps']
        half = np.pi*depth/(2*speed);clock = max(0., row['trajectory_elapsed_sec']-manifest['dt_sec'])
        active = np.clip(clock-2., 0., 2*plan['cycles']*half)
        speed_now = .5*depth*np.pi/half*np.sin(np.pi*active/half)
        if clock <= 2 or clock >= plan['duration_sec']-2:speed_now = 0.
        ref_velocity[i] = [speed_now, 0., 0.]  # Body frame of fixed reference heading.
        ref_yaw[i] = np.rad2deg(-anchor[4])
        delta = state[i, :3]-anchor[:3]
        along[i] = delta@direction;along_ref[i] = (ref[i]-anchor[:3])@direction
        cross[i] = delta[0]*(-direction[2])+delta[2]*direction[0]
    ref_ros = ref[:, [0, 2, 1]]
    error = xyz-ref_ros
    horizontal = np.linalg.norm(error[:, :2], axis=1)*100
    horizontal[~tracking] = np.nan
    error[~tracking] = np.nan
    cross[~valid] = np.nan;along[~valid] = np.nan
    yaw_error = (angle[:, 2]-ref_yaw+180) % 360-180
    yaw_error[~tracking] = np.nan
    target_depth = np.array([r.get('target_depth_m') if r.get('target_depth_m') is not None else np.nan for r in selected])
    command = np.array([r.get('throttle') or [np.nan]*8 for r in selected])
    diagnostics = [r.get('input_diagnostics') or {} for r in selected]
    actuator = [d.get('actuator') or {} for d in diagnostics]
    driver = np.array([d.get('motor_throttle') or [np.nan]*8 for d in actuator], dtype=float)
    masks = np.array([d.get('motor_enabled_mask', np.nan) for d in actuator], dtype=float)
    actuator_fresh = np.array([0 <= d.get('receive_age_sec', float('inf')) <= .2 for d in actuator])
    driver[~actuator_fresh] = np.nan;masks[~actuator_fresh] = np.nan
    force_cmd = np.array([(r.get('solver') or {}).get('force_n') or [np.nan]*8 for r in selected])
    force_cmd[~armed] = np.nan
    force_driver = np.full((n, 8), np.nan);wrench = np.full((n, 6), np.nan)
    calibration_status = 'unavailable'
    calibration = Path(manifest['calibration'])
    if calibration.exists():
        calibration_hash = hashlib.sha256(calibration.read_bytes()).hexdigest()
        expected = manifest.get('source_sha256', {}).get(str(calibration))
        if expected and expected == calibration_hash:
            calibration_status = 'verified_against_run_manifest'
            model = json.loads(calibration.read_text());estimator = ThrustEstimator(model)
            com = np.array(model['center_of_mass_from_body_origin_ros_m'])
            # The pose belongs to the body origin, while EKF velocity is at COM.
            origin_velocity = body_velocity-np.cross(body_omega, com)
            world_velocity = np.einsum('nij,nj->ni', rotations(state), origin_velocity)
            for i in range(n):
                if not actuator_fresh[i] or not np.isfinite(driver[i]).all() or not np.isfinite(masks[i]):continue
                estimate = estimator.estimate(driver[i], int(masks[i]))
                if estimate['valid']:
                    force_driver[i] = estimate['force_along_positive_throttle_axis_n']
                    wrench[i] = estimate['wrench_body_com_ros']
        else:
            calibration_status = 'hash_mismatch_estimates_omitted'
            world_velocity = np.full((n, 3), np.nan)
    else:world_velocity = np.full((n, 3), np.nan)
    derivative = contiguous_derivative(t, xyz, valid)
    status = [d.get('status') or {} for d in diagnostics]
    vision = [d.get('vision') or {} for d in diagnostics]
    refraction = [d.get('refraction') or {} for d in diagnostics]
    age_vision = np.array([s.get('age_vision', np.nan) for s in status])
    vision_fresh = np.array([bool(s.get('vision_fresh')) and s.get('vision_mode') == 'fresh' and
                             d.get('status', {}).get('receive_age_sec', 99) <= .2 for s,d in zip(status, diagnostics)])
    detected = np.array([len(d.get('detected_ids') or []) if d.get('receive_age_sec', 99) <= .2 else np.nan for d in vision])
    events = []; intervals = []; start = 0
    for i in range(n):
        if i == 0 or modes[i] != modes[i-1]:
            events.append(dict(t=t[i], mode=modes[i], status=selected[i].get('status')))
            if i:intervals.append(dict(start=t[start], end=t[i], mode=modes[start]))
            start = i
    intervals.append(dict(start=t[start], end=t[-1], mode=modes[start]))
    metric = lambda value:float(value) if np.isfinite(value) else None
    has = tracking.any();depth_error = error[:, 2]
    summary = dict(completed='轨迹完成' in rows[end].get('status', ''),stop_reason=rows[end].get('status'),
                   duration_sec=(end_ns-start_ns)*1e-9,
                   preparation_sec=float(t[np.flatnonzero(tracking)[0]]) if has else None,
                   tracking_rmse_cm=metric(np.sqrt(np.nanmean(horizontal**2))) if has else None,
                   tracking_max_cm=metric(np.nanmax(horizontal)) if has else None,
                   tracking_p95_cm=metric(np.nanpercentile(horizontal, 95)) if has else None,
                   depth_rmse_cm=metric(np.sqrt(np.nanmean(depth_error**2))*100) if has else None,
                   yaw_rmse_deg=metric(np.sqrt(np.nanmean(yaw_error**2))) if has else None,
                   fallback_count=sum(v['mode']=='depth_attitude_hold' for v in intervals),
                   feedback_source='EKF; no independent ground truth',
                   valid_tracking_samples=int(tracking.sum()),total_samples=n)
    data = dict(meta=dict(run=str(run),trial_index=selected_trial,trial_count=len(spans),
                         source_sha256=hashlib.sha256(source).hexdigest(),plan_sha256=plan_hashes,
                         calibration_status=calibration_status,configuration=manifest['args'],
                         controller=manifest['controller'],method=manifest.get('method','fossen'),
                         control_hz=manifest.get('control_hz',1./manifest['dt_sec']),
                         prediction_dt_sec=manifest.get('prediction_dt_sec',.1),
                         runtime_policy=manifest.get('runtime_policy',dict(
                             maximum_cycle_gap_sec=1.6*manifest['dt_sec'],
                             maximum_compute_sec=.85*manifest['dt_sec'])),
                         log_snapshot_last_host_ns=rows[-1]['host_time_ns']),
                summary=summary,t=t,mode=modes,armed=armed.tolist(),valid=valid.tolist(),tracking=tracking.tolist(),
                xyz=xyz,ref=ref_ros,error_cm=error*100,horizontal_cm=horizontal,
                along=along,along_ref=along_ref,cross_cm=cross*100,angle_deg=angle,
                ref_yaw_deg=ref_yaw,yaw_error_deg=yaw_error,pressure_depth=pressure,
                pressure_rate=pressure_rate,imu_rp_deg=imu_rp,target_depth=target_depth,
                velocity_body=body_velocity,omega_body_deg=np.rad2deg(body_omega),
                velocity_reference=ref_velocity,world_velocity=world_velocity,
                position_derivative=derivative,command=command,driver=driver,force_command=force_cmd,
                force_driver=force_driver,wrench=wrench,masks=masks,
                clock=[r.get('trajectory_elapsed_sec') or 0 for r in selected],
                vision_fresh=vision_fresh.astype(int),vision_age=age_vision,tag_count=detected,
                imu_age=[s.get('age_imu') for s in status],depth_age=[s.get('age_depth') for s in status],
                telemetry_age=[d.get('receive_age_sec') for d in actuator],
                constrained_valid=[int(bool(s.get('constrained_valid'))) if s.get('receive_age_sec',99)<=.2 else None for s in refraction],
                solver_ms=[(r.get('solver') or {}).get('elapsed_sec', np.nan)*1000 if r.get('armed') else None for r in selected],
                qp_iterations=[(r.get('solver') or {}).get('iterations') if r.get('armed') else None for r in selected],
                kkt=[(r.get('solver') or {}).get('kkt_residual') if r.get('armed') else None for r in selected],
                online_bias=[(r.get('online') or {}).get('bias',[np.nan]*6) for r in selected],
                online_samples=[(r.get('online') or {}).get('samples') for r in selected],
                online_accepted=[(r.get('online') or {}).get('accepted_updates') for r in selected],
                control_dt_ms=np.r_[np.nan, np.diff(t)*1000],events=events,intervals=intervals)
    return finite_json(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New standalone HTML file')
    parser.add_argument('--trial', type=int, default=-1, help='Zero-based trial index; last by default')
    parser.add_argument('--plotly-js', type=Path, default=WORKSPACE/'.cache/plotly/plotly-2.35.2.min.js')
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(WORKSPACE):raise ValueError('Output must remain inside workspace')
    if output.exists():raise FileExistsError(output)
    data = build_data(args.run, args.trial)
    library = args.plotly_js.read_text()
    if 'plotly.js' not in library[:300]:raise ValueError('Expected local Plotly distribution')
    template = Path(__file__).with_suffix('.html').read_text()
    html = template.replace('__PLOTLY_LIBRARY__', library.replace('</script', '<\\/script'))
    html = html.replace('__RUN_DATA__', json.dumps(data, ensure_ascii=False, allow_nan=False).replace('</', '<\\/'))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html)
    print(json.dumps(dict(html=str(output),summary=data['summary']), ensure_ascii=False, indent=2))


if __name__ == '__main__':main()
