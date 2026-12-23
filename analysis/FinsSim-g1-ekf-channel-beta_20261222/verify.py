from pathlib import Path
import sys, csv,json,numpy as np
from multiprocessing import Pool
B=Path(__file__).resolve().parent
S=B.parent/'FinsSim-g1-ekf-decay-kappa2p5_20261221'
sys.path.insert(0,str(B/'tools'))
import run_tracking_comparison as r
from fossen_mpc import FossenMPC
from finshybrid.scales import US
sess=Path('sessions/no_extra_mass/batch1')
plan,fm,seq,_=r.load(B/sess)
prev=json.loads((S/sess/'comparison_plan.json').read_text().replace(str(S),str(B)))
assert {k for k in plan if plan[k]!=prev[k]}=={'online_policy','source_sha256'}
assert {k for k in plan['online_policy'] if plan['online_policy'][k]!=prev['online_policy'][k]}=={'tcst_horizon_beta','tcst_horizon_weights'}
for f in ('state_fusion.yaml','models/full_data.json','xbox.json','tracking_config.json','region.json'):
 assert (S/sess/f).read_bytes()==(B/sess/f).read_bytes()
beta=[.85,1.,.4,.7,.7,.7]
assert all(a['plant'].horizon_beta==beta for a in seq.arms)
p=seq.current['plant']
cases={(v['trial'],int(v['index'])):v for v in csv.DictReader(open(S/'beta_scan/action.csv')) if [float(v[k]) for k in ['forward','vertical','lateral','angular']]==beta[:4]}
def check(f):
 d=dict(np.load(f));m=FossenMPC(p,fm,control_period=.05);m.weights[[0,2]]=350
 m.reset(d['f'][0]);out=[]
 forces=np.random.default_rng(33).uniform(-.06,.06,(64,8,8))
 state=d['x'][200];b=np.array([.01,-.03,.02,.04,-.015,.06])
 pred=p.rollout_batch(state,forces,b)
 z=p.model.lift(np.tile(state,(64,1)))
 for j in range(8):
  z=p.model.step(z,forces[:,j]@fm.matrix.T/US,b*np.array(beta)**j)
  np.testing.assert_allclose(pred[:,j],p.model.physical(z),rtol=0,atol=1e-10)
 for i in range(1,len(d['x'])):
  p.bias=d['bias'][i].copy();seq0=m.sequence.copy();prev0=m.previous.copy()
  p.horizon_beta=.7
  m.solve(d['x'][i],d['refs'][i])
  if (f.stem,i) not in cases:continue
  record=cases[f.stem,i]
  base=m.sequence.copy()
  m.sequence=seq0;m.previous=prev0;p.horizon_beta=beta
  m.solve(d['x'][i],d['refs'][i])
  out.append([abs(base[0]-d['f'][i]).max(),abs(m.previous@fm.matrix[1]-float(record['up_N'])),abs(np.linalg.norm(m.previous-base[0])-float(record['force_change_L2_N'])),abs(abs(m.previous).max()-float(record['max_abs_N']))])
  m.sequence=base;m.previous=base[0].copy()
 p.horizon_beta=beta
 return out
if __name__=='__main__':
 with Pool(6) as pool:results=np.array(sum(pool.map(check,sorted((S/'depth_diagnosis').glob('*k2p5*.npz'))),[]))
 print(results.shape,results.max(0))
 assert len(results)==len(cases)==246 and results.max()<1e-5
 print('PASS')
