from pathlib import Path
import argparse,json,os,sys,time,inspect,subprocess
from collections import Counter
import run_tracking_comparison as r
import tcst_tracking as tc
from state_estimation.state_fusion_node import StateFusionNode
B=Path(__file__).resolve().parent
assert Path(inspect.getfile(StateFusionNode)).resolve()==B/'ros2_ws/src/state_estimation/state_estimation/state_fusion_node.py'
if not (B/'ros2_ws/runtime/fossen_mpc/controller.lock').samefile(tc.ORIGINAL/'ros2_ws/runtime/fossen_mpc/controller.lock'):
    raise RuntimeError('Controller lock mismatch')
conditions=['no_extra_mass']
p=argparse.ArgumentParser()
p.add_argument('action',choices=['prepare','check','fusion','status','run','summarize'])
p.add_argument('condition',choices=conditions,nargs='?',default=conditions[0])
p.add_argument('batch',choices=range(1,2),type=int,nargs='?',default=1)
a=p.parse_args()
def path(c,i):return B/'sessions'/c/f'batch{i}'
def verify(s):
    plan=json.loads((s/'comparison_plan.json').read_text())
    if plan['payload_condition']!=s.parent.name or 'batch'+str(plan['paper_pair'])!=s.name:raise ValueError('Batch mismatch')
    if len(plan['arms'])!=6 or Counter((t['method'],t['route']) for t in plan['arms'])!={(m,k):3 for m in ('g1_tcst',) for k in ('line','figure8')}:raise ValueError('Unpaired')
    for name,h in plan['source_sha256'].items():
        if tc.digest(Path(name))!=h:raise ValueError('Changed source '+name)
    tc.validate(plan,s,.05)
    if plan['online_policy']['tcst_vertical_alpha'] != 4.00: raise ValueError('Incorrect alpha')
    print('TCST vertical alpha=4.00 | Qy=300 |',s,flush=True)
    return plan
if a.action=='prepare':
    rows=[]
    for c in conditions:
        for i in range(1,2):
            s=path(c,i)
            if not s.exists():r.prepare(s,3,tcst='paired',paper_pair=i,xbox=True,payload_condition=c)
            plan=verify(s)
            if (s/'continuous').exists():raise RuntimeError('Used batch')
            check=r.check(s)
            assert check['status']=='offline_checks_passed' and not check['hardware_dispatch'] and check['trials']==6
            rows.append(dict(payload=c,batch=i,plan=check['plan_sha256'],trials=6,status=check['status'],minutes=plan['estimated_wall_minutes']))
            print(c,i,check['status'],flush=True)
    (B/'campaign.json').write_text(json.dumps(rows,indent=2))
    sys.exit()
s=path(a.condition,a.batch)
plan=verify(s)
if a.action=='summarize':
    r.summarize(s);sys.exit()
if a.action=='check':
    print(r.check(s)['status']);sys.exit()
def guard():
    import rclpy
    from std_msgs.msg import String
    rclpy.init(args=[])
    n=rclpy.create_node('g1_observer_check')
    topic='/finsrov/state/status'
    frames=[]
    sub=n.create_subscription(String,topic,lambda msg:frames.append(json.loads(msg.data)),10)
    try:
        end=time.monotonic()+3.
        while time.monotonic()<end:rclpy.spin_once(n,timeout_sec=.1)
        publishers=n.get_publishers_info_by_topic(topic)
        if a.action=='fusion':
            if publishers or frames or any(name=='state_fusion' for name,ns in n.get_node_names_and_namespaces()) or subprocess.run(['pgrep','-x','state_fusion'],stdout=subprocess.DEVNULL).returncode==0:
                raise SystemExit('已有融合节点，请在停桨并确认控制器退出后先正常关闭原融合节点。')
            return
        print('publishers',len(publishers),'frames',len(frames),'observer',{k:frames[-1].get(k) for k in plan['required_observer']} if frames else {})
        if len(publishers)!=1 or len(frames)<20:raise SystemExit('需要唯一且在线的状态发布节点')
        for f in frames[-20:]:
            if any(f.get(k)!=v for k,v in plan['required_observer'].items()):raise SystemExit('EKF 配置不匹配')
            if not all(f.get(k) for k in ('ready','vision_fresh','depth_fresh','imu_fresh')) or f.get('vision_mode')!='fresh':raise SystemExit('状态未就绪')
        if not 0<=n.get_clock().now().nanoseconds-frames[-1]['state_stamp_ns']<200000000:raise SystemExit('状态过期')
    finally:
        n.destroy_node();rclpy.shutdown()
guard()
if a.action=='fusion':
    os.execv(sys.executable,[sys.executable,'-m','state_estimation.state_fusion_node','--ros-args','--params-file',str(s/'state_fusion.yaml'),'--params-file',str(B/'ros2_ws/src/state_estimation/config/pool_world.yaml')])
if a.action=='run':
    if (s/'continuous').exists():raise SystemExit('本批次已使用')
    print('请核对实际负载、固件、现场安全及急停。启动后仍需手柄确认。',s)
    raise SystemExit(r.run(s))
print('EKF status OK')
