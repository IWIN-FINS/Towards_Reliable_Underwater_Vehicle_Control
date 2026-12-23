from pathlib import Path
import json,csv,collections,numpy as np
S=Path('../sessions/no_extra_mass/batch1')
rows=list(csv.DictReader(open(S/'comparison_trials.csv',encoding='utf-8-sig')))
files=collections.defaultdict(dict)
for row in rows:
 d=Path(row['source'])
 if not d.is_absolute():d=Path('../..')/d.relative_to('..')
 files[d][row['id']]=row
for d,sel in files.items():
 data=collections.defaultdict(list)
 for l in open(d/'continuous/control.jsonl'):
  r=json.loads(l);s=r.get('comparison_stage') or {};k=s.get('trial_id')
  if k not in sel or not (s['scored'] and r['armed'] and r['state_valid'] and r['control_mode']=='mpc' and r['collection_reference_state_unity']):continue
  p=r['solver'];a=r['actuator_snapshot'];o=r.get('online') or {};u=o.get('last_update') or {}
  data[k].append(dict(t=r['state_stamp_ns'],x=r['state_unity'],ref=r['collection_reference_state_unity'],refs=p['reference_states_unity'],pred=p['prediction'],f=p['force_n'],th=p['throttle'],actual=a['motor_throttle'],depth=a['depth_m'],roll=a['roll_rad'],pitch=a['pitch_rad'],bias=o.get('bias',[0.]*6),raw=u.get('raw_bias',[0.]*6),inn=u.get('innovation',[0.]*6),w=u.get('mean_wrench_si',[0.]*6),end=u.get('end_ns',0),frac=p['line_search_fraction']))
 for k,row in sel.items():
  v=data[k];assert len(v)==int(row['scored_samples'])
  np.savez(row['method']+'_'+row['route']+'_'+row['repeat']+'.npz',**{i:np.array([a[i] for a in v]) for i in v[0]})
 print(d,len(sel))
