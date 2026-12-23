from analyze import *
from tcst_calibrated_bias import BiasCalibration,CalibratedBiasUpdater
from g1_mpc import tcst_mpc_bias
def replay(row,d):
 plant=G1Plant(model,nom,fm.matrix);plant.horizon_beta=.7
 m=FossenMPC(plant,fm,control_period=.05)
 m.weights[[0,2]]=350
 m.reset(d['f'][0]);M=fm.matrix[1]
 # Recover prior MPC warm starts from successive logged states. Verify every probe against the recorded move.
 result=[]
 for i in range(1,len(d['x'])):
  x=d['x'][i];b=d['bias'][i];refs=d['refs'][i];plant.bias=b.copy()
  seq=m.sequence.copy();prev=m.previous.copy()
  m.solve(x,refs)
  if i<200 or i%25:continue
  err=np.max(abs(m.previous-d['f'][i]))
  if err>1e-5:print('miss',i,err);continue
  base=m.sequence.copy();cases={}
  def solve(key,bias=b,weight=300,state=x):
   plant.bias=bias.copy();m.sequence=seq.copy();m.previous=prev.copy();m.weights[1]=weight
   _,p=m.solve(state,refs)
   cases[key]=[float(m.previous@M),float((p['prediction'][-1][1]-x[1])*1000)]
  cases['actual']=[float(base[0]@M),float((d['pred'][i,-1,1]-x[1])*1000)]
  z=np.zeros(6);z[1]=b[1]
  solve('no_heave',b-z);solve('no_bias',np.zeros(6));solve('only_heave',z)
  solve('no_angular',np.r_[b[:3],np.zeros(3)])
  solve('double_depth_weight',weight=600)
  x0=x.copy();x0[1]=-.60;solve('at_target',state=x0)
  solve('at_target_no_bias',np.zeros(6),state=x0)
  plant.horizon_beta=1.;solve('only_heave_constant',z);plant.horizon_beta=.7
  for name,(force,shift) in cases.items():result.append(dict(**row,index=i,variant=name,up_N=force,shift_mm=shift,baseline_max_N=err))
  m.sequence=base;m.previous=base[0].copy();m.weights[1]=300
 return result
out=[]
for row,d in trials():
 if row['method'].endswith('k2p5'):
  rows=replay(row,d);print(row,len(rows));out+=rows
save('counterfactual.csv',out)
for k in sorted(set(q['variant'] for q in out)):
 print(k,np.mean([[a['up_N'],a['shift_mm']] for a in out if a['variant']==k],0))
