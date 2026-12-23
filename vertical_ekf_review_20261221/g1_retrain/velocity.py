from fit import *
import csv
from finshybrid.predictor import Model
from finshybrid.geometry import rotation
from finshybrid.scales import PC,PS,VS
from evaluate_dynamics_predictions import continuous_starts
rows=[]
for group,oldfile in [('test',M/'dataset/test.npz'),('depth',M.parent/'depth_augmented_20261103/dataset/depth_test.npz')]:
 old=dict(np.load(oldfile));new=dict(np.load(D/(group+'_export')/'transitions.npz'))
 t,i,j=np.intersect1d(old['timestamp_ns'],new['timestamp_ns'],return_indices=True)
 seg=np.cumsum(np.r_[True,(np.diff(t)!=100000000)|(np.diff(old['seg'][i])!=0)|(np.diff(new['seg'][j])!=0)])
 ids=continuous_starts(seg)[::8]
 a=np.array([[r['mapped_snapshot_time_ns']/1e9,-r['depth_m']+.035*np.cos(r['roll_rad'])*np.cos(r['pitch_rad'])] for r in map(json.loads,open(D/group/'actuator_snapshots.jsonl'))])
 # Pressure sensor is 115 mm below origin. COM is 80 mm below origin.
 def world_vz(x):return (rotation(x)[:,1]*x[:,6:9]).sum(1)
 for ekf,d,idx in [('old',old,i),('new',new,j)]:
    start=idx[ids]
    x=d['x'][start]
    state=np.c_[x[:,1:7]*PS+PC,x[:,7:13]*VS]
    for name,folder in [('old',M),('new',D)]:
        model=Model(folder/'training/seed281/operator.json')
        z=model.lift(state)
        for h in range(9):
            if h:z=model.step(z,d['u'][start+h-1])
            if h not in (0,1,8):continue
            p=model.physical(z) if h else state
            ts=t[ids]/1e9+.1*h
            for width in (.1,.2,.3):
                l=np.searchsorted(a[:,0],ts-width)-1;r=np.searchsorted(a[:,0],ts+width)
                ok=np.array([u>=0 and v<len(a) and np.max(np.diff(a[u:v+1,0]))<=.1 for u,v in zip(l,r)])
                ref=(np.interp(ts+width,a[:,0],a[:,1])-np.interp(ts-width,a[:,0],a[:,1]))/(2*width)
                err=world_vz(p)[ok]-ref[ok]
                rows.append(dict(dataset=group,ekf=ekf,g1=name,h=h,width_s=2*width,n=len(err),speed_rmse_mm_s=np.sqrt(np.mean(err**2))*1000))
with open(D/'velocity.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for r in rows:
 if r['width_s']==.4 and r['h'] in (0,8):print(*r.values())
