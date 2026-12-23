"""Offline only. Run from this review directory after extract.py."""
import numpy as np,csv,yaml
from pathlib import Path
from state_estimation.filters import PositionVelocityEKF
cfg=yaml.safe_load(Path('config/vertical_candidate.yaml').read_text())['state_fusion']['ros__parameters']
def replay(t,y,enabled):
    k=PositionVelocityEKF(cfg['ekf_process_noise_position'],cfg['ekf_process_noise_velocity'],
        horizontal_acceleration_noise=cfg['ekf_horizontal_acceleration_noise'],
        horizontal_position_noise=cfg['ekf_horizontal_position_noise'],
        vertical_acceleration_noise=cfg['ekf_vertical_acceleration_noise'] if enabled else None,
        vertical_position_noise=cfg['ekf_vertical_position_noise'])
    out=[]; rejects=0
    for ts,z in zip(t,y):
        k.predict(ts)
        ok,_=k.update_indices([2],[z],[[cfg['depth_covariance']]],gate_mahalanobis=cfg['measurement_gate_mahalanobis'])
        rejects+=int(not ok)
        out.append((k.x[2],k.x[5]))
    assert np.isfinite(out).all() and np.linalg.eigvalsh(k.p).min()>0
    return np.array(out),rejects

def metrics(d,p):
 t=d['t'];h=d['height'];st=d['stamp'];offset=d['center']
 grid=np.arange(st[0]+1,st[-1]-1,.025)
 def ref(x):return np.interp(x,t,h)+np.interp(x,st,offset)
 if p is None:
  z=np.interp(grid,st,d['z']);v=np.interp(grid,st,d['vel'])
 else:
  j=np.searchsorted(t,grid,'right')-1
  z=p[j,0]+(grid-t[j])*p[j,1]+np.interp(grid,st,offset)
  v=p[j,1]+np.interp(grid,st,np.gradient(offset,st))
 der=(ref(grid+.2)-ref(grid-.2))/.4
 cs=[np.corrcoef(der[32:-32],np.roll(v,-s)[32:-32])[0,1] for s in range(-8,25)]
 rms=lambda r:np.sqrt(np.mean(r*r))*1000
 err=np.cumsum(np.r_[0,.0125*(v[1:]+v[:-1])])-z
 return [25*(np.argmax(cs)-8),cs[8],rms(v-der),rms(z-ref(grid)),rms(z+v*.1-ref(grid+.1)),rms(err[32:]-err[:-32]),rms(v[2:]-v[:-2]),np.percentile(abs(v),99)*1000]

# Central differences and interpolation of the pressure reference are for
# scoring only. The actual EKF has no access to the next sample.
with open('vertical_metrics.csv','w') as stream:
    w=csv.writer(stream)
    w.writerow(['trial','model','lag_ms','corr0','speed_vs_pressure_diff_mm_s','pressure_fit_mm',
                '100ms_pressure_prediction_mm','800ms_consistency_mm','50ms_speed_change_mm_s','p99_abs_mm_s','rejected'])
    for group in ['old','new']:
        a=[]
        for f in sorted(Path('.').glob(group+'_*.npz')):
            d=dict(np.load(f))
            row=[]
            for name in ['logged','legacy','candidate']:
                p,n=(None,'') if name=='logged' else replay(d['t'],d['height'],name=='candidate')
                v=metrics(d,p)
                row.append(v)
                w.writerow([f.stem,name,*v,n])
            a.append(row)
        assert len(a)==10
        a=np.array(a)
        print(group,'mean metrics, median lag',a.mean(0).round(3),np.median(a[:,:,0],0))
        print('improved lag, speed, 100ms, consistency',np.sum(a[:,2,:]<a[:,1,:],0)[[0,2,4,5]])
# Synthetic motion with exact velocity and repeated pressure packets.
t=np.arange(0,60,.025)
noise=np.random.default_rng(42).normal(0,.001,len(t)//3).repeat(3)
for amp in [0.,.025]:
    h=.36+amp*np.sin(2.5*t);true_v=amp*2.5*np.cos(2.5*t)
    measured=h[::3].repeat(3)+noise
    for enabled in (False,True):
        p,n=replay(t,measured,enabled)
        print('synthetic',amp,enabled,'speed RMSE mm/s',round(1000*np.sqrt(np.mean((p[120:,1]-true_v[120:])**2)),3),'rejects',n)
