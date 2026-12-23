from pathlib import Path
import sys,yaml,json,shutil,inspect
from contextlib import ExitStack
from state_estimation.state_fusion_node import StateFusionNode
from reprocess_dynamics_capture import OfflineFusion,FrameWriter,read_events,digest,write_json,export
D=Path(__file__).resolve().parent
R=D.parents[1]/'FinsSim-private/ros2_ws/runtime'
split=sys.argv[1]
cap=R/('manual_pid_collection/20261105_154305/capture' if split=='train' else 'dynamics_collection/20261101_023125/'+split+'_mixed')
if split=='depth':cap=R/'fossen_collection/20261103_221239/capture'
out=D/split
orig=json.loads((cap/'manifest.json').read_text())
assert orig['split']==('train' if split=='depth' else split)
for f,h in orig['source_sha256'].items():assert digest(cap/'sources'/f)==h,f
c=cap/'sources/ros2_ws/src/state_estimation/config'
params=yaml.safe_load((c/'state_fusion.yaml').read_text())['state_fusion']['ros__parameters']
params.update(yaml.safe_load((c/'pool_world.yaml').read_text())['/**']['ros__parameters'])
params['extrinsics_file']=str(c/'state_fusion_extrinsics.yaml')
params.update(ekf_vertical_acceleration_noise=3.,ekf_vertical_position_noise=.0001)
dbs=sorted((cap/'rosbag2').glob('*.db3'),key=lambda f:int(f.stem.split('_')[-1]))
assert len(dbs)=={'train':7,'depth':13}.get(split,1)
out.mkdir()
shutil.copytree(cap/'sources',out/'sources')
if (cap/'training_windows.json').exists():shutil.copy2(cap/'training_windows.json',out)
write_json(out/'manifest.json',dict(orig,source_capture_path=str(cap),source_capture_manifest_sha256=digest(cap/'manifest.json'),reprocessing=dict(model='vertical CWA',source=digest(D.parent/'state_estimation/filters.py'),parameters=params)))
with ExitStack() as stack:
 w=FrameWriter(out,stack)
 node=OfflineFusion(params,w.accept)
 assert node._position_ekf.vertical_acceleration_noise==3.
 assert Path(inspect.getfile(StateFusionNode)).resolve().is_relative_to(D.parent)
 stream=stack.enter_context((out/'actuator_snapshots.jsonl').open('w'))
 tail=[]
 for i,db in enumerate(dbs):
    events,packets,counts=read_events(db,params)
    print(db.name,counts,flush=True)
    for x in packets:stream.write(json.dumps(x,allow_nan=False)+'\n')
    events=sorted(tail+events,key=lambda x:x[0])
    limit=events[-1][0]-(1000000000 if i<len(dbs)-1 else 0)
    tail=[]
    for t,_,method,msg in events:
        if t>limit:tail.append((t,_,method,msg));continue
        assert t>=node.clock_ns
        node.clock_ns=t
        if method=='_publish':node._publish()
        else:getattr(node,method)(msg)
    print(w.counts,flush=True)
 assert not tail
 write_json(out/'replay.json',dict(counts=dict(w.counts),rejections=node._timestamp_rejections))
meta=export(out,D/(split+'_export'))
print(meta['rejected_intervals'],flush=True)
