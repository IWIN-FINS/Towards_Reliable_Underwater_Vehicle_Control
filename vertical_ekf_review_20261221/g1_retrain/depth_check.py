from fit import *
from finshybrid.scales import PC,PS,VS,US
from finshybrid.predictor import Model
from evaluate_dynamics_predictions import continuous_starts,metrics
import csv
old=dict(np.load(M.parent/'depth_augmented_20261103/dataset/depth_test.npz'))
new=dict(np.load(D/'depth_export/transitions.npz'))
t,i,j=np.intersect1d(old['timestamp_ns'],new['timestamp_ns'],return_indices=True)
np.testing.assert_array_equal(old['u'][i],new['u'][j])
assert np.max(t)<np.min(np.load(D/'train_export/transitions.npz')['timestamp_ns'])
seg=np.cumsum(np.r_[True,(np.diff(t)!=100000000)|(np.diff(old['seg'][i])!=0)|(np.diff(new['seg'][j])!=0)])
starts=continuous_starts(seg)[::8]
a=np.array([[r['mapped_snapshot_time_ns']/1e9,-r['depth_m']+.115*np.cos(r['roll_rad'])*np.cos(r['pitch_rad'])] for r in map(json.loads,open(D/'depth/actuator_snapshots.jsonl'))])
assert (np.diff(a[:,0])>0).all()
print('common',len(t),'out of',len(old['x']),len(starts),'windows')
rows=[]
for ekf,d,idx in [('old',old,i),('new',new,j)]:
 for kind,base in [('old',M),('new',D)]:
    for seed in [281,282,283]:
        model=Model(base/f'training/seed{seed}/operator.json')
        x=d['x'][idx[starts]]
        z=model.lift(np.c_[x[:,1:7]*PS+PC,x[:,7:13]*VS])
        for h in range(1,9):
            k=idx[starts+h-1]
            z=model.step(z,d['u'][k])
            p=model.physical(z)
            y=d['y'][k]
            truth=np.c_[y[:,1:7]*PS+PC,y[:,7:13]*VS]
            ts=t[starts+h-1]/1e9+.1
            ix=np.searchsorted(a[:,0],ts)
            valid=(ix>0)&(ix<len(a))&((a[np.minimum(ix,len(a)-1),0]-a[ix-1,0])<=.1)
            err=p[:,1]-np.interp(ts,a[:,0],a[:,1])
            for group in [0,7,13,24]:
                take=(old['seg'][i[starts]]==group) if group else np.ones(len(starts),dtype=bool)
                m=metrics(p[take],truth[take],np.r_[PS,VS])
                e=m['per_state_rmse_si']
                rows.append(dict(ekf=ekf,g1=kind,seed=seed,h=h,group=group,n=take.sum(),depth_mm=e[1]*1000,heave_mm_s=e[7]*1000,xy_mm=1000*np.hypot(e[0],e[2]),pos_mm=1000*m['position_rmse_m'],normalized=m['normalized_state_rmse'],pressure_n=(valid&take).sum(),pressure_mm=1000*np.mean(err[valid&take]**2)**.5))
with open(D/'depth_metrics.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for r in rows:
 if r['seed']==281 and r['h'] in (1,8) and not r['group']:print(*[round(v,5) if isinstance(v,float) else v for v in r.values()])
