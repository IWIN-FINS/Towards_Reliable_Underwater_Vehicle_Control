#!/usr/bin/env python3
"""Collect fixed-world Fossen MPC trajectories, including slow depth identification."""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'Underwater-Adaptive-Dynamics/src'))

from camera_collection_region import CameraRegion
from collection_trajectory import CollectionTrajectory,ROUTES,DEFAULT_ROUTES
from collection_recording import write_json,postprocess_capture

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--send',action='store_true',help='Actual transport; operator R/Start still required')
    mode.add_argument('--preview-only',action='store_true',help='Write route HTML/JSON without ROS, joystick or actuator transport')
    p.add_argument('--split',choices=('train','validation','test'),default='train')
    p.add_argument('--profile',choices=('planar','depth-pilot','depth-full'),default='planar',
                   help='depth-pilot: ~10 min small heave; depth-full: .40–.70 m staged identification')
    p.add_argument('--vertical-speed',type=float,default=.005,help='Depth reference speed cap, <= .005 m/s')
    p.add_argument('--vertical-acceleration',type=float,default=.001,help='Depth reference acceleration cap, <= .001 m/s²')
    p.add_argument('--heave-force-n',type=float,default=.15,help='Full depth mission: independent upward force amplitude, 0–.3 N')
    p.add_argument('--routes',nargs='+',choices=ROUTES,default=list(DEFAULT_ROUTES))
    p.add_argument('--speeds',nargs='+',type=float,default=[.03,.05])
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--continuous',action='store_true',help='Loop routes after one descent until physical Start stops; faults never auto-rearm')
    p.add_argument('--seed',type=int,default=281)
    p.add_argument('--yaw-amplitude-deg',type=float,default=12.)
    p.add_argument('--heading-offsets-deg',nargs='+',type=float,default=[0.,90.,180.,-90.],
                   help='Excitation route: attitude offsets only; position paths stay in world coordinates')
    p.add_argument('--condition-seconds',type=float,default=600.,
                   help='Excitation route: active trajectory time per speed/heading condition')
    p.add_argument('--pixel-margin',type=float,default=40.)
    p.add_argument('--bottom-inset',type=float,default=.10,help='Translate bottom white boundary inward by world +Y meters')
    roi=p.add_mutually_exclusive_group()
    roi.add_argument('--roi-file',type=Path,help='JSON with convex roi_pixels in calibrated image coordinates')
    roi.add_argument('--select-region',action='store_true',help='Select a water-only polygon on a live camera frame first')
    p.add_argument('--params',type=Path,default=ROOT.parent/'Underwater-Adaptive-Dynamics/configs/finssim_fossen.json')
    p.add_argument('--calibration',type=Path,default=ROOT/'ros2_ws/src/hardware_bridge/config/pid_thrust_calibration.json')
    p.add_argument('--control-hz',type=int,choices=(10,20),default=20)
    p.add_argument('--training-hz',type=int,choices=(10,20),default=10,help='Export transition rate; independent of control and sensor rates')
    p.add_argument('--throttle-limit',type=float,default=.18)
    p.add_argument('--record-images',action='store_true',help='Include compressed raw/debug images; default records measurements only')
    p.add_argument('--output',type=Path)
    p.add_argument('--max-wall-seconds',type=float,default=0.,help='Optional session timeout, includes waiting for operator')
    p.add_argument('--process-only',type=Path,help='Read/export an already closed collection run; never starts a controller')
    return p


def select_region():
    """Read-only camera subscription; window owns no control transport."""
    import cv2
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage
    rclpy.init(args=[]);node=rclpy.create_node('collection_region_selection');frames=[]
    def receive(msg):
        frame=cv2.imdecode(np.frombuffer(bytes(msg.data),np.uint8),cv2.IMREAD_COLOR)
        if frame is not None:frames[:]=[frame]
    sub=node.create_subscription(CompressedImage,'/finsrov/camera/raw/compressed',receive,qos_profile_sensor_data)
    try:
        deadline=time.monotonic()+12
        while not frames and time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.1)
        if not frames:raise ValueError('No raw camera image; enable raw compressed publication or supply --roi-file')
    finally:
        node.destroy_node();rclpy.shutdown()
    frame=frames[0]
    if frame.shape[:2]!=(720,1280):raise ValueError('Camera image dimensions differ from calibration')
    points=[];name='Select water ROI: click convex corners; S save; R reset; Q cancel'
    cv2.namedWindow(name,cv2.WINDOW_AUTOSIZE)
    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN:points.append([x,y])
    cv2.setMouseCallback(name,click)
    try:
        while True:
            view=frame.copy()
            if points:
                cv2.polylines(view,[np.array(points,np.int32)],len(points)>=3,(0,220,255),2)
                for p in points:cv2.circle(view,tuple(p),5,(0,255,0),-1)
            cv2.imshow(name,view);key=cv2.waitKey(20)&255
            if key==ord('r'):points=[]
            if key in (ord('q'),27) or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1:
                raise ValueError('Region selection cancelled')
            if key==ord('s') and len(points)>=4:return points
    finally:cv2.destroyWindow(name)


def write_preview(output,trajectory):
    """Standalone world map, with a second map in calibrated camera pixels."""
    plan=trajectory.description();region=trajectory.region
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    write_json(output/'plan.json',plan)
    write_json(output/'region.json',region.describe())
    groups=[]
    for stage in trajectory.stages:
        points=np.array([trajectory.point(t)[0] for t in np.linspace(stage.start,stage.start+stage.duration,35)])
        groups.append((stage.route,points))
    lower,upper=trajectory.guard_lower,trajectory.guard_upper
    span=upper-lower
    colors=['#36c9ad','#79a7ff','#eea14a','#f06f9e','#bc94f6','#e2dd6c','#72d4f5','#b0c1cd']
    world=[];camera=[]
    for i,route in enumerate(dict.fromkeys(s.route for s in trajectory.stages)):
        color=colors[i%len(colors)]
        for name,points in groups:
            if name!=route:continue
            xy=points[:,[0,2]]
            uv=(xy-lower)/span*np.array([840,420])+[40,40];uv[:,1]=500-uv[:,1]
            pixels=region.world_to_pixel(np.c_[xy,region.center_plane_z+region.depth+points[:,1]])
            for target,array in ((world,uv),(camera,pixels)):
                target.append(f'<polyline data-route="{name}" points="'+
                    ' '.join(f'{x:.2f},{y:.2f}' for x,y in array)+
                    f'" fill="none" stroke="{color}" stroke-width="2"/>')
    options=''.join(f'<label><input type="checkbox" checked onchange="document.querySelectorAll(\'[data-route={r}]\').forEach(x=>x.style.display=this.checked?\'\':\'none\')">{r}</label> '
                    for r in dict.fromkeys(s.route for s in trajectory.stages))
    boundary=region.describe().get('center_boundary_pixels',region.roi)
    roi=' '.join(f'{x},{y}' for x,y in boundary)
    bounds=np.array(plan['bounds_unity'])[:,[0,2]]
    world_boundary=(bounds-lower)/span*np.array([840,420])+[40,40]
    world_boundary[:,1]=500-world_boundary[:,1]
    world_polygon=' '.join(f'{x},{y}' for x,y in world_boundary)
    depth_mode=hasattr(trajectory,'profile')
    depth_label=('深度 0.40–0.70 m；参考升沉速度 ≤ 0.5 cm/s' if depth_mode else '定深 0.60 m')
    traces=''
    if depth_mode:
        trace=plan['depth_trace']
        def chart(key,lo,hi,label):
            pts=' '.join(f'{50+850*r["t_sec"]/trajectory.duration:.2f},{170-140*(r[key]-lo)/(hi-lo):.2f}' for r in trace)
            return f'<h2>{label}</h2><svg viewBox="0 0 940 210"><text x="8" y="25" fill="white">{hi:g}</text><text x="8" y="175" fill="white">{lo:g}</text><path d="M50 30V170H900" fill="none" stroke="#aaa"/><polyline points="{pts}" fill="none" stroke="#36c9ad" stroke-width="2"/><text x="50" y="200" fill="white">0 min</text><text x="810" y="200" fill="white">{trajectory.duration/60:.1f} min</text></svg>'
        traces=chart('depth_m',.4,.7,'目标深度—时间 / m')+chart('depth_rate_mps',-.005,.005,'目标深度变化率—时间 / m/s')
        traces+=chart('depth_acceleration_mps2',-.001,.001,'目标深度加速度—时间 / m/s²')
        if trajectory.profile=='full':
            limit=max(.01,trajectory.heave_force_n)
            traces+=chart('requested_heave_force_n',-limit,limit,'预设附加推力—时间 / N（向上为正，实机另有门控和分配限幅）')
        traces+='<p>初次入场直接发送 0.55 m 深度目标，由压力/IMU 控制并保留推力和输出变化率限制，等待深度误差 ≤2 cm、视觉/EKF 连续正常 2 s 后原地开始慢速升沉；准备最长 60 s。采集中的参考升沉速度仍限制为 0.5 cm/s，实际速度由闭环和水动力决定。失视暂停任务时钟、撤回激励，视觉恢复后从实测深度平滑接续；长时间失视仍会停用。八路真实输出以 MCU 遥测为准。</p>'
        traces+='<table><tr><th>阶段</th><th>开始/min</th><th>时长/s</th><th>目标深度/m</th></tr>'+''.join(
            f'<tr><td>{s.route}</td><td>{s.start/60:.1f}</td><td>{s.duration:.1f}</td><td>{s.b[3]:.3f}</td></tr>' for s in trajectory.stages)+'</table>'
    text=f'''<!doctype html><meta charset="utf-8"><title>Fossen MPC 数据采集路线</title>
<style>body{{background:#101c29;color:#e4edf5;font:16px sans-serif;max-width:1100px;margin:28px auto}}svg{{background:#162b3b;width:100%;border:1px solid #456}}label{{white-space:nowrap}}pre{{white-space:pre-wrap}}</style>
<h1>Fossen MPC：固定世界坐标采集路线</h1><p>{depth_label}；纯 Fossen；{1/trajectory.control_period:.0f} Hz；首轮路线有效时长 {trajectory.duration/60:.1f} 分钟（不含下潜及视觉暂停）。{'连续循环：首轮后从区域中心重复路线，直到手动停用或控制保护触发。' if trajectory.continuous else '完成后自动停用。'}</p>
<p>区域固定在 pool_world 的 X/Y 坐标；不随艇首转动。显示的是标定模型可见范围，水面扰动仍可能导致识别丢失。相机移动后需要重新生成。</p>
<p>{options}</p><h2>世界 XY 地图</h2><svg viewBox="0 0 920 520"><polygon points="{world_polygon}" fill="none" stroke="#fff"/>{''.join(world)}</svg>
<p>X: {lower[0]:.3f}–{upper[0]:.3f} m；Y: {lower[1]:.3f}–{upper[1]:.3f} m。白框用于路线规划和显示，实际中心及 MPC 预测越界均不触发停用。最下边沿世界 +Y 内缩 {region.bottom_inset:.2f} m。路线留在白框内，不按标签板半径、角点或端点余量额外收缩。</p>
<h2>相机像素投影（包含水面折射）</h2><svg viewBox="0 0 {region.width} {region.height}"><polygon points="{roi}" fill="none" stroke="white"/>{''.join(camera)}</svg>
<p>可用 --select-region 在实时图像中限定水池区域。R 核对路线，实体 Start 启停；不会自动使能。下潜后重新获取当前位置作为入场段起点，世界采集区域保持固定。</p>
{traces}
<details><summary>完整配置</summary><pre>{html.escape(json.dumps(plan,ensure_ascii=False,indent=2))}</pre></details>'''
    (output/'index.html').write_text(text)


def main(argv=None):
    args=parser().parse_args(argv)
    if args.process_only:
        run=args.process_only.resolve()
        if not run.is_relative_to(ROOT.parent):raise ValueError('Outputs must remain in workspace')
        print(json.dumps(postprocess_capture(run/'capture',run),ensure_ascii=False,indent=2));return
    if not 0<args.throttle_limit<=.18:raise ValueError('Collection throttle must be in (0, .18]')
    depth_mode=args.profile!='planar'
    if depth_mode and args.continuous:raise ValueError('Depth missions run once; inspect pilot before a full mission')
    if depth_mode and not (args.roi_file or args.select_region):
        raise ValueError('Slow depth collection requires --roi-file for the reviewed white ROI, or --select-region')
    run=(args.output or ROOT/'ros2_ws/runtime/fossen_collection'/time.strftime('%Y%m%d_%H%M%S')).resolve()
    if not run.is_relative_to(ROOT.parent) or run.exists():raise ValueError('Output must be a new workspace directory')
    roi=json.loads(args.roi_file.read_text())['roi_pixels'] if args.roi_file else None
    if args.select_region:roi=select_region()
    initial_depth=.55 if depth_mode else .60
    region=CameraRegion(depth=initial_depth,pixel_margin=args.pixel_margin,roi_pixels=roi,
                        center_roi=True,bottom_inset=args.bottom_inset)
    mission=dict(routes=args.routes,speeds=args.speeds,repeats=args.repeats,
                 continuous=args.continuous,
                 coverage=dict(heading_offsets_deg=args.heading_offsets_deg,block_seconds=args.condition_seconds),
                 yaw_amplitude=float(np.deg2rad(args.yaw_amplitude_deg)),seed=args.seed,
                 roi_pixels=region.roi.tolist(),pixel_margin=args.pixel_margin,
                 boundary_mode='center_roi',bottom_inset=args.bottom_inset)
    if depth_mode:
        from depth_collection import DepthCollectionTrajectory
        mission.update(profile=args.profile,initial_depth_m=initial_depth,
            vertical_speed=args.vertical_speed,vertical_acceleration=args.vertical_acceleration,
            heave_force_n=args.heave_force_n)
        trajectory=DepthCollectionTrajectory(region,profile=args.profile.removeprefix('depth-'),seed=args.seed,
            control_period=1/args.control_hz,vertical_speed=args.vertical_speed,
            vertical_acceleration=args.vertical_acceleration,heave_force_n=args.heave_force_n)
    else:trajectory=CollectionTrajectory(region,args.routes,args.speeds,args.repeats,
                                   mission['yaw_amplitude'],args.seed,control_period=1/args.control_hz,
                                   continuous=args.continuous,coverage=mission['coverage'])
    center=(region.lower+region.upper)/2
    trajectory.plan(np.array([center[0],-initial_depth,center[1],0,0,0,0,0,0,0,0,0]))
    if args.preview_only:
        write_preview(run,trajectory);write_json(run/'collection_config.json',mission)
        print(f'预览已生成，无 ROS/推进器连接：{run}/index.html');return
    # Pass the configuration as data; the established controller retains sole
    # ownership of joystick input, all safety gates and the actuator socket.
    from fossen_mpc_teleop import main as controller
    arguments=['--send' if args.send else '--shadow','--method','fossen','--trajectory','collection',
        '--collection-config',json.dumps(mission),'--collection-split',args.split,
        '--params',str(args.params),'--calibration',str(args.calibration),
        '--control-hz',str(args.control_hz),'--training-hz',str(args.training_hz),
        '--dive-depth',str(initial_depth),'--throttle-limit',str(args.throttle_limit),
        '--duration',str(args.max_wall_seconds),'--output',str(run)]
    if depth_mode:arguments+=['--depth-max','.80']
    if args.record_images:arguments.append('--record-images')
    print(f'纯 Fossen；固定世界区域；profile={args.profile}；控制 {args.control_hz} Hz；训练导出 {args.training_hz} Hz；split={args.split}。',flush=True)
    print('R 规划；实体 Start 启停；'+('路线连续循环，故障停用后不会自动重启；' if args.continuous else '路线自动完成后保持停用；')+
          '原始录包每 5 分钟分文件，关闭窗口后整理训练数据。',flush=True)
    try:
        controller(arguments)
    finally:
        if (run/'shutdown.json').exists():
            report=postprocess_capture(run/'capture',run)
            print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
