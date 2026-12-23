import numpy as np,json,csv
from pathlib import Path
from fossen_mpc import ForceMap,FossenMPC,FossenPlant
from g1_mpc import G1Plant
S=Path('../sessions/no_extra_mass/batch1')
fm=ForceMap(json.load(open(S/'frozen_sources/08_pid_thrust_calibration.json')),.18)
nom=json.load(open(S/'comparison_plan.json'))['nominal']
model=S/'models/full_data.json'
def save(name,a):
 with open(name,'w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
def summary(a,keys):
 print('method',*keys)
 for m in sorted(set(q['method'] for q in a)):
  print(m,*[round(np.mean([q[k] for q in a if q['method']==m]),4) for k in keys])
def trials():
 for f in sorted(Path('.').glob('*.npz')):
  m,r,i=f.stem.rsplit('_',2)
  yield dict(method=m,route=r,trial=i),dict(np.load(f))
if __name__=='__main__':
 print(fm.matrix[1],fm.lower,fm.upper)
 out=[]
 for row,d in trials():
  x=d['x'];b=d['bias'];f=d['f'];p=d['pred'];y=d['refs'];a=d['actual']
  assert np.max(abs(y[:,:,1]+.6))<1e-9
  e=(-x[:,1]-.6)*1000
  z=(d['depth']-.115*np.cos(d['roll'])*np.cos(d['pitch'])-.6)*1000
  fy=f@fm.matrix[1];sel=np.abs(fm.matrix[1])>.01
  act=np.array([fm.estimator.estimate(t,255)['wrench_body_com_unity'][1] for t in a])
  v=(d['end']>0)&np.r_[True,np.diff(d['end'])!=0]
  row.update(n=len(e),mm=e.mean(),rmse=np.mean(e**2)**.5,sd=e.std(),pressure=z.mean(),diff=(z-e).mean(),above=(e>0).mean(),steady=e[200:].mean(),speed=x[:,7].mean()*1000,shift1=(p[:,0,1]-x[:,1]).mean()*1000,shift8=(p[:,-1,1]-x[:,1]).mean()*1000,planned8=(-p[:,-1,1]-.6).mean()*1000,fy=fy.mean(),feedback=act.mean(),sat=np.any(abs(a[:,sel])>=.179,axis=1).mean(),slew=np.any(abs(np.diff(f[:,sel],axis=0))>=.3499,axis=1).mean(),bias=b[:,1].mean()*80,raw=d['raw'][:,1].mean()*80,innovation=d['inn'][v,1].mean()*80 if v.any() else 0,up_pct=(fy>0).mean(),pitch=x[:,5].mean()*57.2958,roll=x[:,3].mean()*57.2958)
  out.append(row)
 save('measurements.csv',out);summary(out,list(out[0])[4:])
