from scan import *
rows=list(csv.DictReader(open(S/'comparison_trials.csv',encoding='utf-8-sig')))
for src in {r['source'] for r in rows if r['method']=='g1_multistep'}:
 states={}
 for l in open(Path(src)/'continuous/control.jsonl'):
  if 'g1_multistep' not in l:continue
  r=json.loads(l);s=r.get('comparison_stage') or {};u=(r.get('online') or {}).get('last_update') or {}
  if s.get('method')=='g1_multistep' and s.get('scored') and u.get('end_ns'):
   states.setdefault(s['trial_id'],{})[u['end_ns']]=u['current_state_unity']
 for r in rows:
  if r['source']!=src or r['method']!='g1_multistep':continue
  v=states[r['id']];t=sorted(v)
  f=Path('../depth_diagnosis/g1_multistep_'+r['route']+'_'+r['repeat']+'.npz')
  np.savez('exact_'+f.name,t=t,x=[v[i] for i in t])
  x,w,b,y,ts=data(f);d=dict(np.load(f));_,i=np.unique(d['end'],return_index=True)
  j=np.searchsorted(d['end'][i],ts)+1
  z=p.model.step(p.model.lift(x),w[:,0]/US)
  np.testing.assert_allclose(y[:,0,6:]/VS-z[:,7:13],d['inn'][i[j]],atol=1e-10)
  print(f,len(x))
