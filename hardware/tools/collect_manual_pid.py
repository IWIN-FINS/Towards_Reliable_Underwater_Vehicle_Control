#!/usr/bin/env python3
"""Manual gamepad -> onboard PID, synchronized passive capture; preview by default."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import fcntl
import hashlib
import json
import math
from pathlib import Path
import signal
import socket
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(WORKSPACE/'FineSUB-v4pro1/tools/joystick'))
from v5_joystick import Command, Mapping, make_frame, map_input
from collection_recording import ProcessRecorder, freeze_capture, postprocess_capture, write_json

BLOCKS = ('warmup', 'forward_lateral', 'yaw', 'heave', 'coupled', 'hold')
PID_WATCHDOG_FLAG = 1 << 9
PID_STREAM_FLAG = 1 << 10


def collection_plan():
    return dict(control='physical gamepad -> Jetson legacy joystick UDP -> MCU PID',
        automatic_motion=False, host_command_hz=20, onboard_pid_hz=1000,
        export_hz=[20, 10], export_dt_seconds=[.05, .1],
        target_depth_range_m=[.4, .7], default_depth_setpoint_rate_mps=.01,
        preparation_depth_setpoint_rate_mps=.03,
        guidance='Keep the original white ROI in view; operator owns motion and boundary decisions.',
        batches=[dict(split=split, label=label, duration_sec=seconds, instruction=instruction)
            for split,label,seconds,instruction in (
                ('train','forward_lateral',600,'At 0.5 and 0.6 m, vary forward/back/left/right amplitude; include releases and reversals.'),
                ('train','yaw',360,'Gentle left/right turns at several amplitudes, pause and reverse; retain camera visibility.'),
                ('train','heave',600,'Slow 0.4/0.5/0.6/0.7 m changes, varied ramp lengths, holds, releases and reversals.'),
                ('train','heave',600,'Repeat slow heave at different headings; vary transition order and hold duration.'),
                ('train','coupled',600,'Slow heave plus gentle planar/yaw motion; include straight, curved and figure-eight paths.'),
                ('train','hold',240,'Hold at 0.4/0.55/0.7 m; record settling and small corrections.'),
                ('validation','coupled',600,'Separate recording; different motion ordering and timing; do not copy training.'),
                ('test','coupled',600,'Separate held-out recording; cover all axes, slow heave and releases.'))],
        expected_motion_minutes=70,
        prediction_contract='20 Hz control does not force 50 ms model steps. Current G1 is 100 ms; '
            'retain 10 Hz exports for it. A future native 20 Hz model requires dt=0.05, '
            'updated integration, and 16 steps to retain a 0.8 s horizon.',
        labels='same-source-stamp EKF states and interval-integrated MCU final-output static thrust estimates',
        limitations=['PID feedback still correlates input/state; this is not open-loop identification.',
            'Target slew limits do not guarantee actual heave speed or correct learned input gains.',
            'Use independent captures for train/validation/test; no adjacent-window random split.'])


def snapshot_health(packet, received, now, ros_now):
    if not packet or received is None or not 0 <= now-received < .2:
        return False, '等待新鲜下位机遥测'
    if not 0 <= ros_now-packet.get('mapped_snapshot_time_ns',0) <= 200_000_000:
        return False, '下位机源时间戳过期／超前'
    flags=packet.get('valid_flags',0)
    if flags & (1 << 5):
        return False, '当前是外部 MPC 固件，需要先刷普通 PID 采集固件'
    if not flags & PID_WATCHDOG_FLAG:
        return False, 'PID 固件缺少 250 ms 超时保护标志，需要刷准备好的固件'
    if not flags & PID_STREAM_FLAG:
        return False, '需要刷入 DMA 接收／流式解析的 PID 固件'
    if flags & 31 != 31 or packet.get('control_state') not in (1,2):
        return False, 'PID 传感器初始化／输出尚未就绪'
    tick=packet['mcu_time_ms']
    if any((tick-packet.get(k,0)) & 0xffffffff > 200 for k in ('attitude_time_ms','gyro_time_ms')):
        return False, '下位机 IMU 缓存过期'
    if len(packet.get('pressure_time_ms',[]))!=2 or any(
        (tick-t) & 0xffffffff > 500 for t in packet['pressure_time_ms']):
        return False, '下位机压力缓存过期'
    if len(packet.get('output_age_ms',[]))!=8 or max(packet['output_age_ms'])>50:
        return False, '下位机最终输出缓存过期'
    return True, 'PID 遥测就绪'


def zero_outputs(packet):
    return bool(packet and packet.get('motor_enabled_mask')==0 and
        len(packet.get('motor_throttle',[]))==len(packet.get('dshot_value',[]))==8 and
        not any(packet['motor_throttle']) and not any(packet['dshot_value']))


class ManualGate:
    """One released physical Start edge per request; no automatic re-arming."""
    def __init__(self):
        self.released=False; self.last_start=False; self.pending=None
        self.stop_requested=False; self.epoch=0; self.message='回中、松开扳机和 Start'
        self.last_enabled=False

    def stop(self):
        self.stop_requested=True

    def step(self, command, packet, healthy, recording_ready, now):
        rising=bool(command.start) and not self.last_start
        self.last_start=bool(command.start)
        neutral=command==Command()
        if neutral:self.released=True
        if not healthy:
            self.released=False; self.pending=None
            self.message='遥测不健康：停止发送，由下位机 250 ms 超时停用'
            return None
        enabled=packet['motor_enabled_mask']!=0
        expected_stop=self.stop_requested or (self.pending is not None and not self.pending[0])
        if self.last_enabled and not enabled and not expected_stop:
            self.message=('下位机通信超时停用，请检查接收链路后按 Start' if
                packet.get('valid_flags',0)&(1<<11) else '下位机自行停用，请检查命令接收链路后按 Start')
        self.last_enabled=enabled
        if self.pending:
            desired,sent=self.pending
            if enabled==desired:
                self.pending=None
                self.message='PID 已启动，回中保持深度和航向' if enabled else 'PID 已停用'
            elif now-sent>1.:
                self.stop_requested=True; self.message='启停反馈超时：停止链路'
                return None
            else:return Command()
        if self.stop_requested:
            if enabled:
                self.pending=(False,now)
                return Command(start=1)
            return Command()
        if rising and self.released:
            moving=any((command.yaw,command.forward,command.lateral,command.up,command.down))
            if enabled or (not moving and recording_ready):
                self.pending=(not enabled,now); self.epoch+=1
                self.message='已请求停用' if enabled else '已请求启动 PID'
                return Command(start=1)
            self.message='不能启动：回中并等待录包就绪'
        if not self.released or not enabled:return Command()
        if not recording_ready:
            self.stop_requested=True; self.message='录包中断，已请求停用'
            return self.step(Command(),packet,healthy,True,now)
        return replace(command,start=0)


def limited_command(command, packet, horizontal_scale, yaw_scale, heave_rate, depth_min, depth_max):
    """Bound the onboard depth TARGET; log actual speed separately."""
    result=replace(command, forward=command.forward*horizontal_scale,
        lateral=command.lateral*horizontal_scale, yaw=command.yaw*yaw_scale,
        up=command.up*heave_rate/.5, down=command.down*heave_rate/.5)
    if packet:
        target=packet.get('target_depth_m',float('nan'))
        depth=packet.get('depth_m',float('nan'))
        if not math.isfinite(target) or not math.isfinite(depth):
            return replace(result,up=0.,down=0.)
        # Reserve one 50 ms command tick; permit descent from shallower water.
        if target<=depth_min+heave_rate*.05 or depth<=depth_min:result=replace(result,up=0.)
        if target>=depth_max-heave_rate*.05 or depth>=depth_max:result=replace(result,down=0.)
    return result


def manual_training_windows(records, period):
    windows=[]
    def good(r):
        return (r.get('armed') and r.get('send') and r.get('state_valid') and
            r.get('recording_ready') and r.get('control_mode')=='manual_pid' and
            r.get('collecting') and r.get('block')!='warmup')
    for a,b in zip(records,records[1:]):
        t0,t1=a.get('control_ros_time_ns'),b.get('control_ros_time_ns')
        if not good(a) or not good(b) or not isinstance(t0,int) or not isinstance(t1,int):continue
        if not 0<t1-t0<=int(1.6*period*1e9):continue
        key=[a.get('enable_epoch'),a.get('block'),a.get('clock_segment')]
        if key!=[b.get('enable_epoch'),b.get('block'),b.get('clock_segment')]:continue
        if windows and windows[-1]['end_ns']==t0 and windows[-1]['key']==key:windows[-1]['end_ns']=t1
        else:windows.append(dict(start_ns=t0,end_ns=t1,key=key))
    return windows


def process_session(run):
    run=Path(run).resolve()
    if not run.is_relative_to(WORKSPACE):raise ValueError('Processing must stay in workspace')
    manifest=json.loads((run/'manifest.json').read_text())
    if manifest.get('control_kind')!='manual_pid' or not manifest.get('send'):
        raise ValueError('Expected a recorded manual PID session')
    report=postprocess_capture(run/'capture',run)
    shutdown=json.loads((run/'shutdown.json').read_text())
    if not shutdown.get('logs_flushed') or not shutdown.get('recording_flushed'):
        print(json.dumps(report,ensure_ascii=False,indent=2));return report
    from export_dynamics_training import export
    audits={}
    for hz in (20,10):
        dest=run/('training' if hz==20 else 'training_10hz')
        if not dest.exists():
            try:export(run/'capture',dest,sample_hz=hz)
            except ValueError as exc:
                audits[str(hz)]=dict(export_error=str(exc));continue
        meta=json.loads((dest/'metadata.json').read_text())
        for source,key in ((dest/'transitions.npz','npz_sha256'),
                           (run/'capture/manifest.json','capture_manifest_sha256'),
                           (run/'capture/training_windows.json','training_windows_sha256'),
                           (ROOT/'tools/export_dynamics_training.py','exporter_code_sha256')):
            if hashlib.sha256(source.read_bytes()).hexdigest()!=meta.get(key):
                raise ValueError('Existing export changed; refusing to overwrite '+str(source))
        with np.load(dest/'transitions.npz') as d:
            if not np.isclose(float(d['dt']),1./hz):raise ValueError('Export rate mismatch')
            _,lengths=np.unique(d['seg'],return_counts=True)
            audits[str(hz)]=dict(transitions=len(d['x']),valid_seconds=len(d['x'])/hz,
                segments=len(lengths),windows_0_8s=int(np.maximum(lengths-int(.8*hz)+1,0).sum()),
                depth_p01_p50_p99_m=np.quantile(-d['pose'][:,1],[.01,.5,.99]).tolist(),
                upward_force_current_upward_velocity_correlation=float(np.corrcoef(d['u'][:,1],d['velocity'][:,1])[0,1])
                    if np.std(d['u'][:,1])>0 and np.std(d['velocity'][:,1])>0 else None,
                compatible_with_current_100ms_G1=hz==10)
    write_json(run/'dataset_audit.json',dict(exports=audits,supervision='EKF, not independent truth',
        input='estimated static thrust from actual MCU outputs; not desired joystick or PID setpoints',
        duplicate_rates_are_same_physical_data=True))
    print(json.dumps(audits,ensure_ascii=False,indent=2))
    return report


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--send',action='store_true',help='Enable command transport and bag recording; physical Start is still required')
    mode.add_argument('--plan',action='store_true',help='Print the sampling protocol without ROS/gamepad/network')
    mode.add_argument('--process-only',type=Path,help='Export an already closed session; no controller or transport')
    p.add_argument('--split',choices=('train','validation','test'),default='train')
    p.add_argument('--label',choices=BLOCKS,default='warmup')
    p.add_argument('--device',type=int,default=0)
    p.add_argument('--mapping',type=Path,default=ROOT/'ros2_ws/src/hardware_bridge/config/manual_pid_joystick_mapping.json')
    p.add_argument('--jetson-ip',default='192.168.0.2')
    p.add_argument('--port',type=int,default=12345)
    p.add_argument('--horizontal-scale',type=float,default=.3)
    p.add_argument('--yaw-scale',type=float,default=.2)
    p.add_argument('--heave-rate',type=float,default=.01,help='Training depth target rate m/s; default 1 cm/s')
    p.add_argument('--preparation-heave-rate',type=float,default=.03,help='F1 preparation depth target rate m/s; default 3 cm/s')
    p.add_argument('--depth-min',type=float,default=.4)
    p.add_argument('--depth-max',type=float,default=.7)
    p.add_argument('--duration',type=float,default=0.,help='Seconds of eligible capture, then stop; zero means operator Q')
    p.add_argument('--record-images',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--record',action=argparse.BooleanOptionalAction,default=True,
        help='Record training bags; --no-record runs the same PID gamepad and telemetry gates without bag capture')
    p.add_argument('--output',type=Path)
    return p


def run(args):
    import os
    os.environ['SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS']='1'
    os.environ['PYGAME_HIDE_SUPPORT_PROMPT']='1'
    import pygame
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String
    from mpc_runtime import ProcessJournal
    if (not 0<args.horizontal_scale<=.6 or not 0<args.yaw_scale<=.5 or
        not 0<args.heave_rate<=.01 or not 0<args.preparation_heave_rate<=.05 or
        not 0<=args.depth_min<args.depth_max<=.7 or
        not math.isfinite(args.duration) or args.duration<0 or not 1<=args.port<=65535 or args.device<0):
        raise ValueError('Invalid limits: training heave <=0.01 m/s, preparation <=0.05 m/s, depth <=0.7 m')
    mapping=replace(Mapping(),**json.loads(args.mapping.read_text()));mapping.validate()
    run_dir=(args.output or ROOT/'ros2_ws/runtime/manual_pid_collection'/time.strftime('%Y%m%d_%H%M%S')).resolve()
    if not run_dir.is_relative_to(WORKSPACE):raise ValueError('Output must stay in workspace')
    run_dir.mkdir(parents=True,exist_ok=False)
    manifest=dict(control_kind='manual_pid',send=args.send,dt_sec=.05,split=args.split,
        args=dict(training_hz=20,mapping=str(args.mapping.resolve())),
        calibration=str(ROOT/'ros2_ws/src/hardware_bridge/config/pid_thrust_calibration.json'),
        params=str(WORKSPACE/'Underwater-Adaptive-Dynamics/configs/finssim_fossen.json'),
        command_limits=dict(horizontal=args.horizontal_scale,yaw=args.yaw_scale,
            depth_target_rate_mps=args.heave_rate,preparation_depth_target_rate_mps=args.preparation_heave_rate,
            depth_min=args.depth_min,depth_max=args.depth_max),
        protocol=collection_plan(),record_training=bool(args.record),firmware_requirement='PID watchdog bit9; external MPC bit5 must be clear',
        prediction_dt_not_modified=True)
    write_json(run_dir/'manifest.json',manifest)
    lock_path=ROOT/'ros2_ws/runtime/fossen_mpc/controller.lock'
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    lockfile=lock_path.open('a');fcntl.flock(lockfile,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sock=recorder=journal=node=None
    packets={}; status={}; received=None; status_received=None; startup_zero=False
    block=args.label; collecting=False; eligible=0.; stopping=False; gate=ManualGate()
    reason='映射预览，不发送；Start 无效'; failure=None; clock_segment=None; zero_since=None
    rclpy.init(args=[])
    try:
        node=rclpy.create_node('manual_pid_collection')
        def snapshot(msg):
            nonlocal packets,received,clock_segment,failure
            value=json.loads(msg.data)
            if clock_segment is not None and clock_segment!=value.get('clock_segment'):
                failure='MCU 重启，需重新初始化并启动新采集';gate.stop()
            clock_segment=value.get('clock_segment');packets=value;received=time.monotonic()
        def state_status(msg):
            nonlocal status,status_received
            status=json.loads(msg.data);status_received=time.monotonic()
        node.create_subscription(String,'/finsrov/hardware/actuator_snapshot',snapshot,qos_profile_sensor_data)
        node.create_subscription(String,'/finsrov/state/status',state_status,qos_profile_sensor_data)
        pygame.display.init();pygame.font.init();pygame.joystick.init()
        screen=pygame.display.set_mode((1080,650));pygame.display.set_caption(
            ('手动 PID 采集 — 实际发送' if args.record else '下位机 PID 手柄控制 — 实际发送') if args.send else '手动 PID — 映射预览（不发送）')
        font=pygame.font.Font('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',23)
        if args.device>=pygame.joystick.get_count():raise ValueError('没有找到手柄，请检查 USB 或 --device')
        joystick=pygame.joystick.Joystick(args.device);joystick.init()
        mapping.validate_device(joystick.get_numaxes(),joystick.get_numbuttons(),joystick.get_numhats())
        write_json(run_dir/'joystick.json',dict(name=joystick.get_name(),guid=joystick.get_guid(),mapping=asdict(mapping)))
        if args.send:
            if args.record:
                topics=freeze_capture(run_dir/'capture',manifest,args.split,args.record_images)
                recorder=ProcessRecorder(run_dir/'capture',topics)
            journal=ProcessJournal(run_dir)
            sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        def request_stop(*_):
            nonlocal stopping
            stopping=True;gate.stop()
        signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
        deadline=time.monotonic();last_tick=deadline;last_print=0.;stop_since=None
        while True:
            now=time.monotonic()
            # There are >20 callbacks/s: draining only one per command tick
            # would accumulate stale state even with healthy publishers.
            spin_end=time.monotonic()+.004
            for _ in range(48):
                rclpy.spin_once(node,timeout_sec=0.)
                if time.monotonic()>=spin_end:break
            for event in pygame.event.get():
                if event.type==pygame.QUIT:request_stop()
                if event.type==pygame.JOYDEVICEREMOVED and event.instance_id==joystick.get_instance_id():
                    failure='手柄已断开';request_stop()
                if event.type==pygame.KEYDOWN:
                    if event.key in (pygame.K_q,pygame.K_ESCAPE):request_stop()
                    if event.key==pygame.K_SPACE and args.record:collecting=not collecting
                    if pygame.K_F1<=event.key<=pygame.K_F6:block=BLOCKS[event.key-pygame.K_F1]
            # pygame Joystick exposes get_init(); get_attached() belongs to
            # the SDL controller API. Physical unplug is handled above by
            # JOYDEVICEREMOVED, and failed axis reads also stop the link.
            if not joystick.get_init():failure='手柄已断开';request_stop()
            raw=map_input([joystick.get_axis(i) for i in range(joystick.get_numaxes())],
                [int(joystick.get_button(i)) for i in range(joystick.get_numbuttons())],
                [joystick.get_hat(i) for i in range(joystick.get_numhats())],mapping,.08,1.) if not stopping else Command()
            heave_rate=args.preparation_heave_rate if block=='warmup' else args.heave_rate
            command=limited_command(raw,packets,args.horizontal_scale,args.yaw_scale,heave_rate,args.depth_min,args.depth_max)
            # Callbacks stamp their receive time while spinning above. Sample
            # now afterwards, otherwise every newly received frame appears
            # to be from the future and is incorrectly rejected as stale.
            now=time.monotonic()
            ros_now=node.get_clock().now().nanoseconds
            healthy,health_reason=snapshot_health(packets,received,now,ros_now)
            if healthy and zero_outputs(packets):startup_zero=True
            recording_ready=recorder.check() if recorder else bool(args.send and not args.record)
            if args.send and args.record and shutil.disk_usage(run_dir).free < 3*1024**3:
                failure='剩余存储不足 3 GiB，停止采集';request_stop()
            if journal:journal.check()
            # A restart in an already-enabled vehicle must never inherit control.
            if args.send and not startup_zero and healthy and packets['motor_enabled_mask']:
                failure='启动时推进器已使能：先停用，再启动本程序';request_stop()
            if failure:request_stop()
            applied=gate.step(command,packets,healthy,recording_ready,now) if args.send else None
            if applied is not None and sock:
                sock.sendto(make_frame(applied,udp=True),(args.jetson_ip,args.port))
            state_valid=bool(status_received is not None and 0<=now-status_received<.2 and
                0<=ros_now-status.get('state_stamp_ns',0)<=200_000_000 and status.get('ready') and
                all(status.get(k+'_fresh') for k in ('vision','imu','depth')) and status.get('vision_mode')=='fresh')
            armed=bool(healthy and packets.get('motor_enabled_mask')==255)
            accepted=bool(args.send and startup_zero and applied is not None and healthy and armed and
                collecting and block!='warmup' and state_valid and recording_ready and not stopping)
            if accepted:eligible+=min(now-last_tick,.05)
            if journal:
                journal.put('control.jsonl',dict(host_time_ns=time.time_ns(),control_ros_time_ns=ros_now,
                    armed=armed,send=bool(args.send and applied is not None),state_valid=state_valid,
                    recording_ready=recording_ready,control_mode='manual_pid',collecting=bool(collecting and not stopping),
                    block=block,enable_epoch=gate.epoch,clock_segment=clock_segment,
                    heave_target_rate_mps=heave_rate,pid_health_reason=health_reason,gate_message=gate.message,
                    snapshot_valid_flags=packets.get('valid_flags'),control_state=packets.get('control_state'),
                    mcu_time_ms=packets.get('mcu_time_ms'),mcu_sequence=packets.get('mcu_sequence'),
                    joystick=asdict(command),sent_command=None if applied is None else asdict(applied),
                    motor_enabled_mask=packets.get('motor_enabled_mask'),state_stamp_ns=status.get('state_stamp_ns')))
            reason=health_reason if not healthy else gate.message
            if args.duration and eligible>=args.duration:request_stop()
            if stopping:
                if stop_since is None:stop_since=now
                if healthy and zero_outputs(packets):
                    if zero_since is None:zero_since=now
                    if now-zero_since>=.3:break
                else:zero_since=None
                if now-stop_since>3.:
                    failure=failure or '退出未收到持续零输出确认；下位机超时保护将停用'
                    break
            def number(key,unit='',factor=1.):
                value=packets.get(key)
                return f'{factor*value:.3f}{unit}' if isinstance(value,(int,float)) and math.isfinite(value) else '--'
            lines=[('实际发送 → 下位机 PID / 20 Hz 手柄输入' if args.send else '映射预览：不创建控制 socket、不录包'),
                f'{joystick.get_name()} | Start=button {mapping.start_button} [{"按下" if raw.start else "松开"}] | split={args.split}',
                f'深度 {number("depth_m"," m")}   期望深度 {number("target_depth_m"," m")}   yaw {number("yaw_rad","°",180/math.pi)}',
                f'使能位 {packets.get("motor_enabled_mask",0):#04x} | {reason}',
                f'前进 {command.forward:+.3f} 左移 {command.lateral:+.3f} 左转 {command.yaw:+.3f}',
                f'上浮目标速率 {command.up*.5:.4f} m/s  下潜目标速率 {command.down*.5:.4f} m/s',
                f'标签 {block} | 采样标记 {"开" if collecting else "关"} | 有效约 {eligible/60:.2f} min',
                f'录包 {("就绪" if recording_ready else "等待") if args.record else "关闭（仅手柄控制）"} | 视觉/EKF {"有效" if state_valid else "无效"}',
                'F1 入水准备（不训练） F2 前后横移 F3 偏航 F4 升沉 F5 组合 F6 保持',
                ('空格：训练区间标记开/关（原始录包持续）；实体 Start：整艇启停' if args.record else '实体 Start：整艇启停；右杆前后横移，左杆偏航，LT 上浮 / RT 下潜'),
                ('Q/关闭窗口：请求停用并退出，自动处理 20 Hz + 10 Hz 数据' if args.record else 'Q/关闭窗口：请求停用并退出；不采集训练数据'),
                f'输出：{run_dir.name}']
            screen.fill((17,25,38))
            for i,line in enumerate(lines):screen.blit(font.render(line,True,(220,230,240)),(20,20+47*i))
            pygame.display.flip()
            if now-last_print>=2.:
                print(f'PID send={args.send} enabled={packets.get("motor_enabled_mask")} block={block} '
                    f'capture={collecting} eligible={eligible:.1f}s | {reason}',flush=True);last_print=now
            last_tick=now;deadline+=.05
            if deadline<time.monotonic():deadline=time.monotonic()
            time.sleep(max(0,deadline-time.monotonic()))
    except BaseException as exc:
        failure=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        # Stop refreshing the link before potentially slow bag/log shutdown.
        # On exceptions or lost feedback, the firmware watchdog performs stop.
        if sock:sock.close()
        if args.send and node:
            end=time.monotonic()+.6
            while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.02)
        recording_flushed=recorder.close() if recorder else None
        logs_flushed=journal.close() if journal else None
        if node:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        pygame.quit();lockfile.close()
        write_json(run_dir/'shutdown.json',dict(logs_flushed=logs_flushed,recording_flushed=recording_flushed,
            last_fault=failure,final_outputs_disabled_zero=zero_outputs(packets),
            note='Only fresh telemetry verifies stop; the PID firmware independently times out after 250 ms'))
    if args.send and args.record:process_session(run_dir)
    print('Session:',run_dir)


def main(argv=None):
    args=parser().parse_args(argv)
    if args.plan:print(json.dumps(collection_plan(),ensure_ascii=False,indent=2));return
    if args.process_only:process_session(args.process_only);return
    run(args)


if __name__=='__main__':main()
