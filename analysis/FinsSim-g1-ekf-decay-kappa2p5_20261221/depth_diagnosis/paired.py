from analyze import *
from tcst_calibrated_bias import CalibratedBiasUpdater,BiasCalibration
from g1_mpc import tcst_mpc_bias
from collections import defaultdict
import inspect, textwrap, fossen_mpc
# Compile isolated variants of the MPC objective for offline diagnostics only.
class HalfEffort(FossenMPC):pass
for func in (FossenMPC.solve,FossenMPC.cost):
 source=textwrap.dedent(inspect.getsource(func))
 assert source.count('.025*')==1
 ns={};exec(source.replace('.025*','.0125*'),vars(fossen_mpc),ns)
 setattr(HalfEffort,func.__name__,ns[func.__name__])
cfg=json.load(open(S/'comparison_plan.json'))['online_policy']['calibration']
logs=defaultdict(dict)
for line in open(S/'continuous/control.jsonl'):
 r=json.loads(line);o=r.get('online') or {};v=o.get('last_update')
 if r['armed'] and r['control_mode']=='mpc' and v:logs[r['comparison_sequence']['arm_id']][v['end_ns']]=(v,o['bias'])
out=[]
for row,d in trials():
 if not row['method'].endswith('k2p5'):continue
 key='r0'+row['trial']+'_g1_tcst_'+row['route']
 estimates={}
 for k in [20,2.5]:
  est=CalibratedBiasUpdater(BiasCalibration(**dict(cfg,kappa=k)));b=np.zeros(6)
  for end,(u,applied) in logs[key].items():
   upd=est.update(u['innovation']);b=tcst_mpc_bias(upd,b)[0]
   if k==2.5:assert np.max(abs(b-applied))<1e-12
   else: estimates[end]=b.copy()
 plant=G1Plant(model,nom,fm.matrix);plant.horizon_beta=.7
 m=FossenMPC(plant,fm,control_period=.05)
 alt=HalfEffort(plant,fm,control_period=.05)
 for q in [m,alt]:q.weights[[0,2]]=350
 m.reset(d['f'][0]);M=fm.matrix[1]
 for i in range(1,len(d['x'])):
  x=d['x'][i];cur=d['bias'][i];refs=d['refs'][i];plant.bias=cur.copy()
  seq=m.sequence.copy();prev=m.previous.copy();m.solve(x,refs)
  if i<200 or i%25:continue
  err=np.max(abs(m.previous-d['f'][i]));assert err<1e-5
  base=m.sequence.copy();old=estimates[d['end'][i]]
  for name,b,q in [('actual',cur,m),('k20',old,m),('half_effort',cur,alt),('k20_no_angles',np.r_[old[:3],np.zeros(3)],m),('k2p5_no_angles',np.r_[cur[:3],np.zeros(3)],m)]:
   plant.bias=b;q.sequence=seq.copy();q.previous=prev.copy()
   _,info=q.solve(x,refs)
   out.append(dict(**row,index=i,variant=name,up_N=float(q.previous@M),rise_mm=(info['prediction'][-1][1]-x[1])*1000,b_y=b[1],error_N=err))
  m.sequence=base;m.previous=base[0].copy()
 print(key)
save('paired.csv',out)
for key in sorted(set(q['variant'] for q in out)):
 v=[q for q in out if q['variant']==key]
 print(key,len(v),np.mean([[a['up_N'],a['rise_mm'],a['b_y']] for a in v],0),max(q['error_N'] for q in v))
