from fit import *
import csv
from finshybrid.predictor import Model
from finshybrid.scales import PS,PC,VS,US
from evaluate_dynamics_predictions import continuous_starts,metrics
from audit_g1_identification import sensitivity
a=np.array([[r['mapped_snapshot_time_ns']/1e9,-r['depth_m']+.115*np.cos(r['roll_rad'])*np.cos(r['pitch_rad'])] for r in map(json.loads,open(D/'test/actuator_snapshots.jsonl'))])
assert np.all(np.diff(a[:,0])>0)
rows=[]; checks={}
for ekf,path in [('old',M/'dataset/test.npz'),('new',D/'test_export/transitions.npz')]:
 data=dict(np.load(path))
 def state(k):return np.c_[data[k][:,1:7]*PS+PC,data[k][:,7:13]*VS]
 x,y=state('x'),state('y')
 ids=continuous_starts(data['seg'])[::8]
 ref=np.load(M/'evaluation/seed281/predictions.npz')
 np.testing.assert_array_equal(ids,ref['starts'])
 for kind,base in [('old',M),('new',D)]:
    for seed in [281,282,283]:
        model=Model(base/f'training/seed{seed}/operator.json')
        z=model.lift(x[ids])
        for h in range(1,9):
            j=ids+h-1
            z=model.step(z,data['u'][j])
            p=model.physical(z)
            if ekf==kind=='old' and seed==281:np.testing.assert_allclose(p,ref['g1'][:,h-1],atol=1e-9)
            m=metrics(p,y[j],np.r_[PS,VS])
            e=m['per_state_rmse_si']
            t=data['timestamp_ns'][j]/1e9+.1
            ix=np.searchsorted(a[:,0],t)
            valid=(ix>0)&(ix<len(a))&((a[np.minimum(ix,len(a)-1),0]-a[ix-1,0])<=.1)
            err=p[valid,1]-np.interp(t[valid],a[:,0],a[:,1])
            rows.append(dict(ekf=ekf,g1=kind,seed=seed,h=h,n=len(j),depth_mm=e[1]*1000,heave_mm_s=e[7]*1000,xy_mm=1000*np.hypot(e[0],e[2]),pos_mm=1000*m['position_rmse_m'],normalized=m['normalized_state_rmse'],pressure_n=len(err),pressure_mm=1000*np.mean(err**2)**.5))
        if ekf=='new' and seed==281:
            for split in ['train','test']:
                d=dict(np.load(D/f'{split}_export/transitions.npz'))
                sel=np.linspace(0,len(d['x'])-1,256,dtype=int)
                r=sensitivity(model,np.c_[d['pose'][sel],d['velocity'][sel]],d['u'][sel]*US)
                checks[kind+'_'+split]=dict(negative=r['one_step_velocity_diagonal']['negative_fraction'][1],wrong_depth=r['heave_depth_last_wrong_fraction'],max_depth=max(r['heave_depth_by_step']['max']),min_speed=min(r['heave_velocity_by_step']['min']))
with open(D/'metrics.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(D/'response.json').write_text(json.dumps(checks,indent=2))
print(checks)
for r in rows:
 if r['seed']==281 and r['h'] in (1,8):print(*[round(v,5) if isinstance(v,float) else v for v in r.values()])
