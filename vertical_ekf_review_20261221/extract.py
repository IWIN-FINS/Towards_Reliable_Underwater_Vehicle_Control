import numpy as np,csv,json,sys
sys.dont_write_bytecode=True
import os
from pathlib import Path
out=Path.cwd()
os.chdir('../FinsSim-private/ros2_ws/runtime/paper_hardware_20261220')
sys.path.insert(0,'../../../../Underwater-Adaptive-Dynamics/src')
from finshybrid.geometry import rotation
from finshybrid.scales import CENTER
from collections import defaultdict
sel={(r['session'],r['id']):'old' for r in csv.DictReader(open('mpc_rounds1_5_trials.csv',encoding='utf-8-sig')) if r['method']=='g1_tcst'}
sel.update({(r['session'],r['id']):'new' for r in csv.DictReader(open('no_extra_mass/tcst_horizon_2244/horizon_attempts.csv',encoding='utf-8-sig')) if r['selected']=='True'})
D=defaultdict(list)
for f in sorted({s for s,i in sel}):
 for l in open('no_extra_mass/'+f+'/continuous/control.jsonl'):
  if 'g1_tcst' not in l:continue
  r=json.loads(l);s=r.get('comparison_stage') or {}; k=f,s.get('trial_id')
  if not s.get('scored') or k not in sel or r['control_mode']!='mpc':continue
  a=r['actuator_snapshot']
  D[k].append([r['state_stamp_ns']/1e9,*r['state_unity'],r['input_diagnostics']['status']['age_depth']*1000,(r['control_ros_time_ns']-r['state_stamp_ns'])/1e6,*[(a['mcu_time_ms']-t)%2**32 for t in a['pressure_time_ms']],a['mapped_snapshot_time_ns']/1e9,a['depth_m'],a['roll_rad'],a['pitch_rad']])

 t=np.array([[p['host_receive_time_ns']/1e9,p['depth_m'],p['roll_rad'],p['pitch_rad'],*p['pressure_time_ms']] for p in map(json.loads,open('no_extra_mass/'+f+'/continuous/actuator_snapshots.jsonl'))])
 for k in [k for k in D if k[0]==f]:
  a=np.array(D[k]);x=a[:,1:13];R=rotation(x[:,:6])[:,1]
  z=x[:,1]+R@CENTER
  v=(R*x[:,6:9]).sum(1)
  b=t[(t[:,0]>a[0,0]-2)&(t[:,0]<a[-1,0]+.5)]
  assert np.all(np.diff(b[:,0])>0)
  h=-b[:,1]+.115*np.cos(b[:,2])*np.cos(b[:,3])
  print(k[1],len(b),np.percentile(np.diff(b[:,0]),[50,100]).round(3))
  assert np.max(np.abs(a[:,1+1]-np.interp(a[:,0],b[:,0],h)))<.03
  np.savez(out/(sel[k]+'_'+f+'_'+k[1]+'.npz'),t=b[:,0],height=h,stamp=a[:,0],z=z,vel=v,center=R@CENTER,pressure=b[:,4:])
