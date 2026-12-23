import csv,ctypes,json,itertools,sys,hashlib
from pathlib import Path
import numpy as np
from g1_mpc import G1Plant,tcst_mpc_bias
from fossen_mpc import ForceMap,FossenMPC
from finshybrid.scales import US,VS
from tcst_calibrated_bias import BiasCalibration,CalibratedBiasUpdater
S=Path('../sessions/no_extra_mass/batch1')
plan=json.load(open(S/'comparison_plan.json'));model=S/'models/full_data.json'
assert hashlib.sha256(model.read_bytes()).hexdigest()==plan['online_policy']['model_sha256']
cal=BiasCalibration(**plan['online_policy']['calibration'])
assert cal.kappa==2.5 and cal.beta==.7
fm=ForceMap(json.load(open(S/'frozen_sources/08_pid_thrust_calibration.json')),.18)
p=G1Plant(model,plan['nominal'],fm.matrix)
lib=ctypes.CDLL('./libscan.so').scan_rows
lib.argtypes=[ctypes.c_size_t]*2+[np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')]*13
def rollout(x,w,b,scale,z=None):
 if z is None:z=p.model.lift(x)[:,36:]
 out=np.empty((len(x),w.shape[1],12))
 assert not lib(len(x),w.shape[1],np.ascontiguousarray(x),np.ascontiguousarray(w),p.physics.parameters,np.ascontiguousarray(z),*p.operators,np.ascontiguousarray(b),US,VS,out,np.ascontiguousarray(scale))
 return out
def gain(key):
 if len(key)==4:
  u,v,l,a=key
  return np.array([u,v,l,a,a,a],float)[None,:]**np.arange(8)[:,None]
 h,v,a=key
 return np.zeros((8,6)) if h<0 else np.array([h,v,h,a,a,a],float)[None,:]**np.arange(8)[:,None]
def data(f):
 d=dict(np.load(f));_,i=np.unique(d['end'],return_index=True);i=i[d['end'][i]>0]
 t=d['end'][i];ts=d['t'];x=d['x'].copy();x[:,3:6]=np.unwrap(x[:,3:6],axis=0)
 k=np.searchsorted(ts,t).clip(1,len(ts)-1)
 X=x[k-1]+(x[k]-x[k-1])*((t-ts[k-1])/(ts[k]-ts[k-1]))[:,None]
 X[:,3:6]=(X[:,3:6]+np.pi)%(2*np.pi)-np.pi
 valid=(ts[k]-ts[k-1]<=100000000)&(t>ts[0])&(t<=ts[-1])
 ids=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(valid,9).all(axis=1)&(t[8:]-t[:-8]==800000000)&(t[:-8]-t[0]>10000000000))
 b=d['bias'][i].copy()
 if 'k2p5' not in f.stem:
  obs=CalibratedBiasUpdater(cal);applied=np.zeros(6)
  for j,inn in enumerate(d['inn'][i]):
   if j and t[j]-t[j-1]!=100000000:obs.history.clear();obs.tick=0
   applied=tcst_mpc_bias(obs.update(inn),applied)[0];b[j]=applied
 if 'multistep' in f.stem:
  exact=np.load('exact_'+f.name)
  idx=np.searchsorted(exact['t'],t)
  assert np.array_equal(exact['t'][idx],t)
  X=exact['x'][idx]
 r=ids[:,None]+np.arange(1,9)
 return X[ids],d['w'][i[r]],b[ids],X[r],t[ids]
def grid():
 g=set(itertools.product(range(0,101,10),repeat=3))
 g.update(itertools.product(range(0,101,5),range(0,101,5),[70]))
 for k in range(101):
  g.update([(k,k,k),(k,70,70),(70,k,70),(70,70,k),(k,100,70)])
 return np.array([(-100,)*3]+sorted(g))/100.
def err(pred,y):
 e=pred-y;e[:,:,3:6]=(e[:,:,3:6]+np.pi)%(2*np.pi)-np.pi
 return e
def metrics(e):
 q=(e**2).mean(0)
 xy=q[:,0]+q[:,2];v=q[:,1];r=xy+v
 return [np.sqrt(a)*1000 for a in [xy.mean(),v.mean(),r.mean(),xy[-1],v[-1],r[-1],q[-1,7],q[-1,8]]]+[np.sqrt(q[:,4].mean())*180/np.pi,np.sqrt(np.average(q@np.array([350,300,350,80,60,80,120,160,120,12,20,12]),weights=[1]*(len(q)-1)+[3]))]
header='source,route,trial,n,h,v,a,xy,z,pos,xy8,z8,pos8,heave8,sway8,yaw,weighted'.split(',')
def scan(f):
 x,w,b,y,t=data(f);z=p.model.lift(x)[:,36:]
 for val in [0.,.7,1.]:
  p.horizon_beta=val
  u=w[:3]@np.linalg.pinv(fm.matrix).T
  ref=np.array([p.rollout_batch(x[j],u[j:j+1],b[j])[0] for j in range(3)])
  np.testing.assert_allclose(rollout(x[:3],w[:3],b[:3],gain([val]*3)),ref,atol=1e-10,rtol=0)
 name,route,trial=f.stem.rsplit('_',2)
 with open('grid/'+f.stem+'.csv','w') as stream:
  writer=csv.writer(stream);writer.writerow(header)
  for key in grid():
   e=err(rollout(x,w,b,gain(key),z),y)
   writer.writerow([name,route,trial,len(t),*key,*metrics(e)])
 print(f.stem,len(t),len(grid()),flush=True)
if __name__=='__main__':
 from multiprocessing import Pool
 with Pool(8) as pool:pool.map(scan,[f for f in Path('../depth_diagnosis').glob('*.npz') if any(f.stem.startswith(k+'_') for k in sys.argv[1:])])
