from scan import *
import collections
beta=plan['online_policy']['tcst_horizon_beta'];p.horizon_beta=beta
scale=np.array(beta)[None,:]**np.arange(8)[:,None]
assert json.load(open(S/'continuous/manifest.json'))['state_cost_weights'][1]==300
db=collections.defaultdict(list)
for l in open('../../FinsSim-g1-ekf-decay-kappa2p5_20261221/sessions/no_extra_mass/batch1/continuous/control.jsonl'):
 r=json.loads(l);s=r.get('comparison_stage') or {}
 if not(s.get('scored') and r['armed'] and r['state_valid'] and r['control_mode']=='mpc' and r['collection_reference_state_unity']):continue
 o=r['online'];u=o.get('last_update') or {}
 db[s['trial_id']].append(dict(t=r['state_stamp_ns'],x=r['state_unity'],end=u.get('end_ns',0),bias=o['bias'],raw=u.get('raw_bias',[0]*6),samples=o['samples'],w=u.get('mean_wrench_si',[0]*6)))
rows=[]
for k,v in db.items():
 f=Path('prior_k2p5_'+k+'.npz');d={i:np.array([r[i] for r in v]) for i in v[0]};np.savez(f,**d)
 x,w,b,y,t=data(f);_,i=np.unique(d['end'],return_index=True);i=i[d['end'][i]>0];idx=np.searchsorted(d['end'][i],t)
 z=p.model.lift(x)[:,36:]
 print(k,len(t),d['samples'][i[0]],flush=True)
 for a in np.arange(0,3.01,.05).round(2):
  prev=np.zeros(6);out=[]
  for j in i:
   raw=d['raw'][j].copy();raw[1]*=a
   prev,c,h=tcst_mpc_bias(dict(b=raw,samples=d['samples'][j]),prev)
   out.append([*prev,c,h])
  q=np.array(out)[idx];bb=q[:,:6].copy()
  if a==1:
   print('diff',abs(bb-b).max())
   np.testing.assert_allclose(bb,b,atol=1e-10)
   u=w[:3]@np.linalg.pinv(fm.matrix).T
   ref=np.array([p.rollout_batch(x[j],u[j:j+1],b[j])[0] for j in range(3)])
   np.testing.assert_allclose(rollout(x[:3],w[:3],b[:3],scale),ref,atol=1e-10,rtol=0)
  e=err(rollout(x,w,bb,scale,z),y)
  for mode,sel in [('all',slice(None)),('stride8',slice(None,None,8))]:
   rows.append([k,a,mode,len(t[sel]),*metrics(e[sel]),*q[sel,6:].mean(0),np.mean(bb[sel,1])*VS[1]*1000,*np.sqrt((e[sel,:,1]**2).mean(0))*1000])
with open('prior_trials_alpha.csv','w') as f:
 wr=csv.writer(f);wr.writerow(['trial','alpha','mode','n',*header[7:],'clip','slew','bias',*['depth'+str(i) for i in range(1,9)]]);wr.writerows(rows)

