from pathlib import Path
import json,numpy as np,sys,importlib.util
import run_tracking_comparison as r
import g1_mpc as g
base=Path.cwd().parent/'FinsSim-g1-ekf-channel-beta_20261222'
spec=importlib.util.spec_from_file_location('baseline',base/'tools/g1_mpc.py')
old=importlib.util.module_from_spec(spec);sys.modules['baseline']=old;spec.loader.exec_module(old)
s=Path('sessions/no_extra_mass/batch1')
plan,fm,seq,_=r.load(s.resolve())
prev=json.loads((base/s/'comparison_plan.json').read_text().replace(str(base),str(Path.cwd())))
assert {k for k in plan if plan[k]!=prev[k]}=={'online_policy','source_sha256'}
a=g.TCST_VERTICAL_ALPHA
assert plan['online_policy']==dict(prev['online_policy'],tcst_vertical_alpha=a,alpha_stage='raw Y before norm and slew limits')
for f in ('state_fusion.yaml','models/full_data.json','xbox.json','tracking_config.json','region.json'):
 assert (base/s/f).read_bytes()==(s/f).read_bytes()
for arm in seq.arms:
 np.testing.assert_array_equal(arm['mpc'].weights,[350,300,350,80,60,80,120,160,120,12,20,12])
 assert arm['plant'].horizon_beta==[.85,1.,.4,.7,.7,.7]
n=0;mx=ds=0
files=list((base/'offline_alpha').glob('*k2p5*.npz'))
assert len(files)==12
for f in files:
 d=dict(np.load(f));_,ii=np.unique(d['end'],return_index=True)
 v=np.zeros(6);ref=v.copy()
 for i in ii[d['end'][ii]>0]:
  b=d['raw'][i].copy();q=d['samples'][i]
  x,c,h=g.tcst_mpc_bias(dict(b=b,samples=q),v)
  assert np.array_equal(b,d['raw'][i])
  b[1]*=a
  ref,c0,h0=old.tcst_mpc_bias(dict(b=b,samples=q),ref)
  assert np.array_equal(x,ref) and (c,h)==(c0,h0)
  mx=max(mx,np.linalg.norm(x));ds=max(ds,np.linalg.norm(x-v));v=x;n+=1
assert mx<=.2500000001 and ds<=.0100000001 and not (s/'continuous').exists()
print('PASS',a,n,mx,ds)
