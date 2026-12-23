"""Subscription-only bag worker and exact-frame training export for MPC sessions.

The worker never opens an actuator transport. The controller checks its shared
heartbeat without disk I/O; postprocessing only runs after controller shutdown.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import queue
import signal
import sqlite3
import time
import traceback

from rosbag_batch_writer import BatchedBagWriter

ROOT=Path(__file__).resolve().parents[1]
WORKSPACE=ROOT.parent

TOPICS={
    '/finsrov/pose':'geometry_msgs/msg/PoseWithCovarianceStamped',
    '/finsrov/dvl_link':'geometry_msgs/msg/TwistWithCovarianceStamped',
    '/finsrov/imu_link':'sensor_msgs/msg/Imu',
    '/finsrov/state/status':'std_msgs/msg/String',
    '/finsrov/hardware/imu_raw':'sensor_msgs/msg/Imu',
    '/finsrov/hardware/depth_raw':'geometry_msgs/msg/PoseWithCovarianceStamped',
    '/finsrov/hardware/actuator_snapshot':'std_msgs/msg/String',
    '/finsrov/hardware/vofa_datagram':'std_msgs/msg/String',
    '/finsrov/hardware/vofa_status':'std_msgs/msg/String',
    '/finsrov/vision/tag_detections_2d':'msgs/msg/AprilTagDetection2DArray',
    '/finsrov/vision/tag_poses_3d_camera':'msgs/msg/AprilTagDetection3DArray',
    '/finsrov/vision/refracted_pose_6d':'geometry_msgs/msg/PoseWithCovarianceStamped',
    '/finsrov/vision/status':'std_msgs/msg/String',
    '/finsrov/vision/refracted/status':'std_msgs/msg/String',
    '/finsrov/camera/status':'std_msgs/msg/String',
    '/finsrov/mpc/status':'std_msgs/msg/String',
}
REQUIRED=tuple(TOPICS)[:7]
BAG_SPLIT_SECONDS=30
RECORDING_QUEUE_BYTES=64*1024*1024
RECORDING_QUEUE_MESSAGES=16384
WRITER_STALL_SECONDS=10.
SOURCE_FILES=(
    'ros2_ws/src/perception/src/direct_apriltag_node.cpp',
    'ros2_ws/src/perception/src/refractive_apriltag_pose_node.cpp',
    'ros2_ws/src/perception/config/direct_apriltag_rgb.yaml',
    'ros2_ws/src/perception/config/refractive_apriltag_rgb.yaml',
    'ros2_ws/src/perception/calibration/rgb_camera.yaml',
    'ros2_ws/src/state_estimation/config/state_fusion_extrinsics.yaml',
    'ros2_ws/src/state_estimation/config/pool_world.yaml',
    'ros2_ws/src/state_estimation/config/state_fusion.yaml',
    'ros2_ws/src/state_estimation/state_estimation/state_fusion_node.py',
    'ros2_ws/src/state_estimation/state_estimation/filters.py',
    'ros2_ws/src/state_estimation/state_estimation/history.py',
    'ros2_ws/src/state_estimation/state_estimation/runtime_diagnostics.py',
    'ros2_ws/src/state_estimation/state_estimation/sensor_dispatch.py',
    'ros2_ws/src/state_estimation/state_estimation/transforms.py',
    'ros2_ws/src/hardware_bridge/hardware_bridge/vofa_protocol.py',
    'ros2_ws/src/hardware_bridge/hardware_bridge/vofa_telemetry_node.py',
    'ros2_ws/src/hardware_bridge/hardware_bridge/time_sync.py',
    'ros2_ws/src/hardware_bridge/config/pid_thrust_calibration.json',
    'tools/dynamics_thrust.py','tools/export_dynamics_training.py',
    'tools/fossen_mpc.py','tools/fossen_mpc_kernel.cpp','tools/mpc_runtime.py',
    'tools/fossen_mpc_teleop.py','tools/collection_trajectory.py','tools/depth_collection.py','tools/camera_collection_region.py',
    'tools/collection_recording.py','tools/collect_fossen_training.py',
    'tools/rosbag_batch_writer.py',
)


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def write_json_atomic(path,value):
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    write_json(temporary,value)
    temporary.replace(path)


def recorder_storage_options(directory,split_seconds=BAG_SPLIT_SECONDS):
    """WAL readers do not block recording; bound other SQLite lock waits."""
    import rosbag2_py
    directory=Path(directory)
    config=directory/'sqlite_storage.yaml'
    config.write_text('write:\n  pragmas:\n'
        '    - "journal_mode = WAL"\n'
        '    - "synchronous = NORMAL"\n'
        '    - "busy_timeout = 250"\n')
    return rosbag2_py.StorageOptions(uri=str(directory/'rosbag2'),storage_id='sqlite3',
        # Our bounded IPC buffer owns backpressure. Native rosbag cache drops
        # messages when a rollover burst fills it, so leave that cache disabled.
        max_bagfile_duration=split_seconds,max_cache_size=0,
        storage_config_uri=str(config))


def freeze_capture(directory,controller_manifest,split,record_images=False,*,purpose='motion'):
    directory=Path(directory).resolve()
    if not directory.is_relative_to(WORKSPACE):raise ValueError('Capture must remain in workspace')
    if split not in ('train','validation','test'):raise ValueError('Choose a whole-session dataset split')
    if purpose not in ('motion','diagnostic'):raise ValueError('Invalid capture purpose')
    training_hz=controller_manifest['args'].get('training_hz',10)
    if isinstance(training_hz,bool) or training_hz not in (10,20):raise ValueError('Training rate must be 10 or 20 Hz')
    directory.mkdir(parents=True,exist_ok=False)
    provenance={}
    files={name:ROOT/name for name in SOURCE_FILES}
    manual=controller_manifest.get('control_kind')=='manual_pid'
    if manual:
        files.update({name:ROOT/name for name in ('tools/collect_manual_pid.py',)})
        firmware=WORKSPACE/'FineSUB-v4pro1'
        for name in ('Services/V5Streamer/Streamer.hpp','Services/V5Streamer/PidCommandGuard.hpp',
                     'Services/V5Streamer/JoystickFrameParser.hpp',
                     'BSP/Robomaster_A/FineMote_BSP/BSP_UART.h','BSP/Robomaster_A/FineMote_BSP/BSP_UART.cpp',
                     'Components/SUB/V5_SUB.hpp','Interface/Examples/TaskSUB.cpp',
                     'tools/joystick/v5_joystick.py'):
            files['external/FineSUB/'+name]=firmware/name
    # Exporter uses this exact frozen calibration, including custom CLI input.
    files['ros2_ws/src/hardware_bridge/config/pid_thrust_calibration.json']=Path(controller_manifest['calibration'])
    files['external/fossen_params.json']=Path(controller_manifest['params'])
    files['external/joystick_mapping.json']=Path(controller_manifest['args']['mapping'])
    for name,source in files.items():
        content=source.read_bytes();destination=directory/'sources'/name
        destination.parent.mkdir(parents=True,exist_ok=True);destination.write_bytes(content)
        provenance[name]=hashlib.sha256(content).hexdigest()
    topics=dict(TOPICS)
    if record_images:
        for name in ('raw','debug'):topics[f'/finsrov/camera/{name}/compressed']='sensor_msgs/msg/CompressedImage'
    manifest=dict(started_host_time_ns=time.time_ns(),topics=topics,required_topics=REQUIRED,
        split=split,purpose=purpose,source_sha256=provenance,publishes_commands=False,
        controller_manifest=controller_manifest,
        training_selection=('not_for_training_without_review' if purpose=='diagnostic' else
                            'manual_pid_windows' if manual else 'controller_mpc_windows'),
        supervision_state_source='EKF_estimate_not_independent_ground_truth',
        synchronization=dict(state='exact_source_stamp_pose_velocity_fused_IMU_status',
            actuator='MCU_mapped_time_sequence_and_clock_segment',
            training_dt_sec=1./training_hz,training_hz=training_hz,
            force='completed_actual_output_interval_integral',
            gap_policy='reject_and_split; no interpolation_across_invalid_quality'),
        images_recorded=record_images,
        recording_policy=dict(bag_split_seconds=BAG_SPLIT_SECONDS,
            split_does_not_pause_controller=True,receiver_and_writer='separate_processes',
            queue_bytes=RECORDING_QUEUE_BYTES,queue_messages=RECORDING_QUEUE_MESSAGES,
            writer_stall_timeout_seconds=WRITER_STALL_SECONDS,
            failure_policy=('stop_training_collection' if purpose=='motion' else
                'warn_after_preflight; control_sensor_protections_remain_active'),
            bag_timestamp='ROS_receipt_time_before_queue_not_disk_write_time',
            training_export='after_clean_shutdown'))
    write_json(directory/'manifest.json',manifest)
    return topics


class _RecordingBuffer:
    """Bound both IPC messages and payload bytes; never block a ROS callback."""
    def __init__(self,ctx,topic_count):
        self.queue=ctx.Queue(maxsize=RECORDING_QUEUE_MESSAGES)
        self.lock=ctx.Lock()
        self.pending_bytes=ctx.RawValue('Q',0);self.pending_messages=ctx.RawValue('Q',0)
        self.high_water_bytes=ctx.RawValue('Q',0)
        self.received=ctx.RawArray('Q',topic_count);self.written=ctx.RawArray('Q',topic_count)

    def put(self,index,payload,receipt_ns):
        size=len(payload)
        with self.lock:
            if self.pending_bytes.value+size>RECORDING_QUEUE_BYTES:
                raise RuntimeError('录包缓存字节上限已满，无法保证数据完整性')
            try:self.queue.put_nowait((index,payload,receipt_ns))
            except queue.Full as exc:
                raise RuntimeError('录包缓存消息上限已满，无法保证数据完整性') from exc
            self.pending_bytes.value+=size;self.pending_messages.value+=1
            self.high_water_bytes.value=max(self.high_water_bytes.value,self.pending_bytes.value)
        self.received[index]+=1

    def complete(self,index,size):
        self.written[index]+=1
        with self.lock:
            self.pending_bytes.value-=size;self.pending_messages.value-=1


def _recording_progress(directory,names,buffer,writer_state,writer_heartbeat,*,error=None,closed=False):
    # Called only by the disk process, or after the receiver has stopped. The
    # receiving loop and controller never perform file stats or progress writes.
    sizes={p.name:p.stat().st_size for p in (directory/'rosbag2').glob('*')
           if p.is_file() and not p.name.endswith('-shm')}
    return dict(counts={t:buffer.written[i] for i,t in enumerate(names)},
        received_counts={t:buffer.received[i] for i,t in enumerate(names)},
        pending_messages=buffer.pending_messages.value,pending_bytes=buffer.pending_bytes.value,
        queue_high_water_bytes=buffer.high_water_bytes.value,
        writer_heartbeat_age_sec=time.monotonic()-writer_heartbeat.value,
        writer_state=writer_state.value,bag_file_bytes=sizes,bag_bytes=sum(sizes.values()),
        updated_host_time_ns=time.time_ns(),closed=closed,error=error)


def _bag_writer(directory,topics,buffer,state,heartbeat,stop,split_seconds):
    """No DDS participant here: bag rollover/GIL/disk stalls cannot block reception."""
    # Only the receiver handles shutdown. Flush the complete queue on its stop flag.
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    directory=Path(directory);writer=None;error=None;names=list(topics)
    try:
        writer=BatchedBagWriter(directory/'rosbag2',topics,split_seconds=split_seconds)
        write_json_atomic(directory/'recording_progress.json',
                          _recording_progress(directory,names,buffer,state,heartbeat))
        state.value=1;next_progress=0.
        while True:
            heartbeat.value=time.monotonic()
            try:index,payload,receipt_ns=buffer.queue.get(timeout=.05)
            except queue.Empty:
                writer.flush_due()
                if stop.value and not buffer.pending_messages.value:break
                continue
            writer.write(names[index],payload,receipt_ns)
            buffer.complete(index,len(payload))
            if time.monotonic()>=next_progress:
                progress=_recording_progress(directory,names,buffer,state,heartbeat)
                progress['writer_io_timing']=writer.io_timing
                write_json_atomic(directory/'recording_progress.json',progress)
                next_progress=time.monotonic()+1.
        writer.close()
        write_json_atomic(directory/'writer_io_timing.json',writer.io_timing)
        writer=None
        stored=Counter()
        for db in (directory/'rosbag2').glob('*.db3'):
            with sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as connection:
                for topic,n in connection.execute('SELECT topics.name,COUNT(*) FROM messages '
                        'JOIN topics ON topics.id=messages.topic_id GROUP BY topics.name'):
                    stored[topic]+=n
        if any(stored[t]!=buffer.written[i] for i,t in enumerate(names)):
            raise RuntimeError('录包落盘计数不匹配，不能声明数据完整')
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'
        write_json_atomic(directory/'recording_writer_error.json',dict(error=error,traceback=traceback.format_exc()))
        state.value=-1;traceback.print_exc()
    finally:
        if writer is not None:
            try:writer.close()
            except Exception:
                state.value=-1
                if error is None:
                    error=traceback.format_exc()
                    write_json_atomic(directory/'recording_writer_error.json',dict(error=error))
        if error is None:state.value=2


def _record_worker(directory,topics,status,heartbeat,stop,required_counts,required_last,error_detail,
                   split_seconds,writer_target):
    import rclpy
    from rclpy.serialization import serialize_message
    from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
    from rosidl_runtime_py.utilities import get_message
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    directory=Path(directory);node=None;error=None;ctx=mp.get_context('spawn')
    buffer=_RecordingBuffer(ctx,len(topics));names=list(topics)
    writer_state=ctx.RawValue('i',0);writer_heartbeat=ctx.RawValue('d',time.monotonic())
    writer_stop=ctx.RawValue('i',0)
    writer=ctx.Process(target=writer_target,args=(str(directory),topics,buffer,
        writer_state,writer_heartbeat,writer_stop,split_seconds),name='training-bag-writer',daemon=True)
    writer_started=False
    def progress(closed=False):
        return _recording_progress(directory,names,buffer,writer_state,writer_heartbeat,error=error,closed=closed)
    try:
        rclpy.init(args=[]);node=rclpy.create_node('fossen_training_recorder')
        writer.start();writer_started=True
        # Do not accumulate images while the spawned writer is still importing
        # Python/ROS or creating its database on a slow volume. Subscription
        # readiness remains false, so the controller cannot arm in this phase.
        startup_deadline=time.monotonic()+60.
        while writer_state.value==0 and writer.is_alive() and not stop.value:
            heartbeat.value=time.monotonic()
            if time.monotonic()>startup_deadline:
                raise RuntimeError('录包写盘进程初始化超时')
            time.sleep(.01)
        if writer_state.value<0 or not writer.is_alive():
            detail=f'writer exitcode={writer.exitcode}'
            path=directory/'recording_writer_error.json'
            if path.exists():detail=json.loads(path.read_text())['error']
            raise RuntimeError('录包写盘进程异常：'+detail)
        # Best effort subscriber can connect to both reliable and sensor-data publishers.
        qos=QoSProfile(depth=256,reliability=ReliabilityPolicy.BEST_EFFORT,
                       durability=DurabilityPolicy.VOLATILE)
        def callback(topic,index):
            def record(msg):
                receipt_ns=node.get_clock().now().nanoseconds
                buffer.put(index,serialize_message(msg),receipt_ns)
                if topic in REQUIRED:
                    required_index=REQUIRED.index(topic)
                    required_last[required_index]=time.monotonic()
                    required_counts[required_index]=buffer.received[index]
            return record
        subscriptions=[]
        for index,(topic,typename) in enumerate(topics.items()):
            subscriptions.append(node.create_subscription(get_message(typename),topic,callback(topic,index),qos))
        while not stop.value:
            rclpy.spin_once(node,timeout_sec=.02)
            now=time.monotonic();heartbeat.value=now
            if writer_state.value<0 or not writer.is_alive():
                detail=f'writer exitcode={writer.exitcode}'
                path=directory/'recording_writer_error.json'
                if path.exists():detail=json.loads(path.read_text())['error']
                raise RuntimeError('录包写盘进程异常：'+detail)
            writer_age=now-writer_heartbeat.value
            if writer_age>(60. if writer_state.value==0 else WRITER_STALL_SECONDS):
                raise RuntimeError('录包写盘进程初始化超时' if writer_state.value==0 else '录包写盘进程卡死超过 10 秒')
            ready=all(required_counts[i]>=2 and now-required_last[i]<1. for i in range(len(REQUIRED)))
            status.value=1 if ready and writer_state.value==1 else 0
        # Keep the tail so the disable handshake can be audited after close.
        deadline=time.monotonic()+.5
        while time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.02)
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}'
        # Publish the bounded message before the failure flag. The actuator
        # process must never stat/read the filesystem, including error paths.
        encoded=error.encode('utf-8')[:len(error_detail)-1]
        error_detail[:len(encoded)]=encoded;error_detail[len(encoded)]=0
        status.value=-1;traceback.print_exc()
        write_json_atomic(directory/'recording_error.json',dict(error=error,traceback=traceback.format_exc()))
    finally:
        if node:node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        writer_stop.value=1
        if writer_started:
            writer.join(20.)
            if writer.is_alive():
                writer.terminate();writer.join(2.)
                if writer.is_alive():writer.kill();writer.join(2.)
                error=error or 'Writer drain timeout; incomplete bag'
            if writer.exitcode!=0 or writer_state.value!=2 or buffer.pending_messages.value:
                error=error or 'Writer failed to flush all received messages'
        else:error=error or 'Writer did not start'
        # An unconsumed multiprocessing feeder must never hang a failed receiver.
        buffer.queue.cancel_join_thread();buffer.queue.close()
        if error:
            status.value=-1
            if not (directory/'recording_error.json').exists():
                write_json_atomic(directory/'recording_error.json',dict(error=error))
        write_json_atomic(directory/'recording_progress.json',progress(closed=True))
        write_json(directory/'recording.json',dict(progress(closed=True),closed_cleanly=error is None,
                   ended_host_time_ns=time.time_ns(),storage='sqlite3_WAL'))
        if status.value>=0:status.value=2


class ProcessRecorder:
    def __init__(self,directory,topics,*,split_seconds=BAG_SPLIT_SECONDS,writer_target=_bag_writer):
        self.directory=Path(directory)
        ctx=mp.get_context('spawn')
        self.status=ctx.RawValue('i',0);self.heartbeat=ctx.RawValue('d',time.monotonic())
        self.stop=ctx.RawValue('i',0)
        self.required_counts=ctx.RawArray('Q',len(REQUIRED))
        self.required_last=ctx.RawArray('d',len(REQUIRED))
        self.error_detail=ctx.RawArray('B',4096)
        self.worker=ctx.Process(target=_record_worker,
            args=(str(directory),topics,self.status,self.heartbeat,self.stop,
                  self.required_counts,self.required_last,self.error_detail,split_seconds,writer_target),
            name='fossen-training-recorder')
        self.started=time.monotonic();self.ever_ready=False;self.worker.start()

    def check(self):
        now=time.monotonic()
        if self.status.value<0 or not self.worker.is_alive():
            detail=bytes(self.error_detail).split(b'\0',1)[0].decode('utf-8',errors='replace')
            if not detail:detail=f'worker exitcode={self.worker.exitcode}'
            raise RuntimeError('录包进程异常：'+detail)
        age=now-self.heartbeat.value
        self.ever_ready|=self.status.value==1
        # Disk-backed interpreter imports occur before the first heartbeat.
        # Keep arming blocked during startup, without applying the live 1 s
        # heartbeat limit to a process that has not initialized yet.
        if age>1. and (self.ever_ready or now-self.started>60.):
            raise RuntimeError('录包接收进程心跳超时')
        return self.status.value==1 and age<=1.

    def pending_topics(self):
        now=time.monotonic()
        return [topic for i,topic in enumerate(REQUIRED)
                if self.required_counts[i]<2 or now-self.required_last[i]>=1.]

    def close(self):
        self.stop.value=1;self.worker.join(30.)
        clean=not self.worker.is_alive() and self.worker.exitcode==0 and self.status.value==2
        if self.worker.is_alive():
            self.worker.terminate();self.worker.join(1.)
        if self.worker.is_alive():self.worker.kill();self.worker.join(1.)
        return clean


class RecordingMonitor:
    """Strict collection gate, or visible nonfatal diagnostics after preflight."""
    def __init__(self,recorder,*,required=True):
        self.recorder=recorder;self.required=required;self.ever_ready=False;self.failure=None

    def poll(self):
        ready=True
        if self.recorder is not None:
            if self.failure is not None:ready=False
            else:
                try:ready=self.recorder.check()
                except RuntimeError as exc:self.failure=str(exc);ready=False
        self.ever_ready|=ready
        message=None
        if not ready:
            message=self.failure or '等待话题：'+('、'.join(self.recorder.pending_topics()) or '录包初始化/心跳')
        # Every run must pass recording preflight first. Once underway, a
        # diagnostic bag is independent of the sensor/control safety gates.
        blocking=not ready and (self.required or not self.ever_ready)
        return ready,blocking,message


def training_windows(records,period):
    """Eligibility spans two adjacent real control ticks, never a fallback gap."""
    windows=[]
    def good(row):
        return (row.get('armed') and row.get('send') and row.get('state_valid')
                and row.get('recording_ready') and row.get('control_mode')=='mpc' and row.get('method')=='fossen')
    for a,b in zip(records,records[1:]):
        t0,t1=a.get('control_ros_time_ns'),b.get('control_ros_time_ns')
        if not good(a) or not good(b) or not isinstance(t0,int) or not isinstance(t1,int):continue
        if not 0<t1-t0<=int(1.6*period*1e9):continue
        # Smooth route transitions do not break physics continuity. Only a
        # re-anchor, restart or fallback creates a new training segment.
        key=(a.get('trajectory_plan_id'),a.get('trajectory_segment'))
        next_key=(b.get('trajectory_plan_id'),b.get('trajectory_segment'))
        if key!=next_key:continue
        if windows and windows[-1]['end_ns']==t0 and windows[-1]['key']==list(key):
            windows[-1]['end_ns']=t1
        else:windows.append(dict(start_ns=t0,end_ns=t1,key=list(key)))
    return windows


class TrainingWindows:
    def __init__(self,windows,reason='outside_continuous_Fossen_MPC'):
        self.windows=windows
        self.reason=reason
        if not windows:raise ValueError('No eligible actual control intervals')
        for i,w in enumerate(windows):
            if w['end_ns']<=w['start_ns'] or (i and w['start_ns']<windows[i-1]['end_ns']):
                raise ValueError('Nonmonotonic or overlapping training windows')
        import numpy as np
        self.starts=np.array([w['start_ns'] for w in windows],dtype=np.int64)

    def require(self,start,end):
        import numpy as np
        i=int(np.searchsorted(self.starts,start,side='right'))-1
        if i<0 or end>self.windows[i]['end_ns']:raise ValueError(self.reason)
        return i


def postprocess_capture(capture,controller_run):
    """Read bags immutably, preserving source timestamps and invalid frames."""
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    from export_dynamics_training import export
    import numpy as np
    capture,controller_run=Path(capture).resolve(),Path(controller_run).resolve()
    if not capture.is_relative_to(WORKSPACE) or not controller_run.is_relative_to(WORKSPACE):
        raise ValueError('Processing outputs must remain in workspace')
    manifest=json.loads((capture/'manifest.json').read_text())
    training_hz=manifest['synchronization'].get('training_hz',10)
    training_dt=1./training_hz
    for name,sha in manifest['source_sha256'].items():
        if hashlib.sha256((capture/'sources'/name).read_bytes()).hexdigest()!=sha:
            raise ValueError('Frozen capture source hash mismatch: '+name)
    fields={'/finsrov/pose':'pose','/finsrov/dvl_link':'velocity',
            '/finsrov/imu_link':'imu','/finsrov/state/status':'status'}
    frames={};actuators=[];counts=Counter()
    # Native rosbag chunks end in _0, _1, ...; lexical order puts _10 before _2
    # and can falsely mark an earlier enabled packet as the final output.
    for db in sorted((capture/'rosbag2').glob('*.db3'),key=lambda p:int(p.stem.rsplit('_',1)[-1])):
        with sqlite3.connect(db.resolve().as_uri()+'?mode=ro&immutable=1',uri=True) as connection:
            topics={i:(name,get_message(typ)) for i,name,typ in connection.execute('SELECT id,name,type FROM topics')
                    if name in fields or name=='/finsrov/hardware/actuator_snapshot'}
            for topic_id,blob in connection.execute('SELECT topic_id,data FROM messages ORDER BY timestamp,id'):
                if topic_id not in topics:continue
                topic,cls=topics[topic_id];msg=deserialize_message(blob,cls);counts[topic]+=1
                if topic.endswith('actuator_snapshot'):
                    actuators.append(json.loads(msg.data));continue
                field=fields[topic]
                value=json.loads(msg.data) if field=='status' else msg
                stamp=(value.get('state_stamp_ns') if field=='status' else
                       int(msg.header.stamp.sec)*10**9+int(msg.header.stamp.nanosec))
                if not isinstance(stamp,int) or stamp<=0:raise ValueError('Missing original state source timestamp')
                frame=frames.setdefault(stamp,{})
                if field in frame:raise ValueError('Duplicate state field at identical timestamp')
                frame[field]=value
    rows={name:[] for name in ('pose','velocity_body','imu_rates','state_flags')}
    headers=dict(pose=['stamp_ns','x_m','y_m','z_m','qx','qy','qz','qw'],
        velocity_body=['stamp_ns','vx_mps','vy_mps','vz_mps'],
        imu_rates=['stamp_ns','wx_rps','wy_rps','wz_rps'],
        state_flags=['state_stamp_ns','ready','vision_fresh','imu_fresh','depth_fresh','vision_mode'])
    incomplete=0
    with (capture/'state_status.jsonl').open('w') as stream:
        for stamp,frame in sorted(frames.items()):
            if len(frame)!=4:incomplete+=1;continue
            p=frame['pose'].pose.pose.position;q=frame['pose'].pose.pose.orientation
            v=frame['velocity'].twist.twist.linear;w=frame['imu'].angular_velocity
            s=frame['status']
            if frame['pose'].header.frame_id!='pool_world' or any(
                    frame[k].header.frame_id!='finsrov_base_link' for k in ('velocity','imu')):
                raise ValueError('Unexpected state coordinate frame')
            rows['pose'].append([stamp,p.x,p.y,p.z,q.x,q.y,q.z,q.w])
            rows['velocity_body'].append([stamp,v.x,v.y,v.z]);rows['imu_rates'].append([stamp,w.x,w.y,w.z])
            rows['state_flags'].append([stamp,*[int(bool(s.get(k))) for k in
                ('ready','vision_fresh','imu_fresh','depth_fresh')],s.get('vision_mode','unknown')])
            stream.write(json.dumps(s,allow_nan=False)+'\n')
    for name,values in rows.items():
        with (capture/(name+'.csv')).open('w',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(headers[name]);writer.writerows(values)
    with (capture/'actuator_snapshots.jsonl').open('w') as stream:
        for a in actuators:stream.write(json.dumps(a,allow_nan=False)+'\n')
    records=[json.loads(line) for line in (controller_run/'control.jsonl').read_text().splitlines()]
    manual=manifest.get('training_selection')=='manual_pid_windows'
    if manual:
        from collect_manual_pid import manual_training_windows
        windows=manual_training_windows(records,manifest['controller_manifest']['dt_sec'])
    else:
        windows=training_windows(records,manifest['controller_manifest']['dt_sec'])
    write_json(capture/'training_windows.json',windows)
    report=dict(complete_frames=len(rows['pose']),incomplete_frames=incomplete,
        topic_counts=dict(counts),eligible_MPC_windows=len(windows),
        eligible_duration_sec=sum(w['end_ns']-w['start_ns'] for w in windows)/1e9,
        final_outputs_disabled_zero=bool(actuators) and len(actuators)>=5 and all(
            a['motor_enabled_mask']==0 and not any(a['motor_throttle']) and not any(a['dshot_value'])
            for a in actuators[-5:]),
        supervision='EKF_feedback_not_independent_ground_truth')
    if manual:
        report['eligible_PID_windows']=report.pop('eligible_MPC_windows')
    shutdown=json.loads((controller_run/'shutdown.json').read_text())
    if not shutdown.get('logs_flushed') or not shutdown.get('recording_flushed'):
        report['export_error']='Capture/controller logs not cleanly flushed; raw files retained'
    else:
        try:
            training=controller_run/'training'
            if training.exists():
                metadata=json.loads((training/'metadata.json').read_text())
                for path,key in ((capture/'manifest.json','capture_manifest_sha256'),
                                 (capture/'training_windows.json','training_windows_sha256'),
                                 (training/'transitions.npz','npz_sha256'),
                                 (ROOT/'tools/export_dynamics_training.py','exporter_code_sha256')):
                    if hashlib.sha256(path.read_bytes()).hexdigest()!=metadata.get(key):
                        raise ValueError('Existing training export does not match source/hash; preserved without overwrite')
                if not np.isclose(metadata['dt_seconds'],training_dt,rtol=0,atol=1e-12):
                    raise ValueError('Existing training export has another sampling period; preserved without overwrite')
            else:metadata=export(capture,training,sample_hz=training_hz)
            with np.load(controller_run/'training/transitions.npz') as data:
                _,lengths=np.unique(data['seg'],return_counts=True)
            report['training']=dict(transitions=metadata['transitions'],segments=metadata['segments'],
                sample_rate_hz=training_hz,dt_seconds=training_dt,
                longest_contiguous_sec=float(lengths.max())*training_dt,
                window_duration_sec={str(n):n*training_dt for n in (8,20,40,80)},
                windows={str(n):int(np.maximum(lengths-n+1,0).sum()) for n in (8,20,40,80)})
        except ValueError as exc:report['export_error']=str(exc)
    write_json(capture/'quality.json',report)
    return report
