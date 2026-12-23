from analyze import *
plant=G1Plant(model,nom,fm.matrix)
out=[]
for row,d in trials():
 if row['method'] not in ('g1_tcst_decay','g1_multistep','g1_tcst_decay_k2p5'):continue
 _,i=np.unique(d['end'],return_index=True)
 i=i[d['end'][i]>0];t=d['end'][i];ts=d['t'];x=d['x'].copy();x[:,3:6]=np.unwrap(x[:,3:6],axis=0)
 k=np.searchsorted(ts,t).clip(1,len(ts)-1)
 X=x[k-1]+(x[k]-x[k-1])*((t-ts[k-1])/(ts[k]-ts[k-1]))[:,None]
 X[:,3:6]=(X[:,3:6]+np.pi)%(2*np.pi)-np.pi
 valid=(ts[k]-ts[k-1]<=100000000)&(t>ts[0])&(t<=ts[-1])
 ids=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(valid,9).all(axis=1)&(t[8:]-t[:-8]==800000000)&(t[:-8]-t[0]>10000000000))
 w=d['w'][i];F=w@np.linalg.pinv(fm.matrix).T
 assert abs(F@fm.matrix.T-w).max()<1e-9
 b=d['bias'][i];z=np.zeros_like(b);z[:,1]=b[:,1]
 modes={'none':(b*0,1),'use':(b,1 if 'multi' in row['method'] else .7),'no_heave':(b-z,.7),'only_heave':(z,.7),'only_heave_constant':(z,1)}
 if 'multi' in row['method']:modes={k:v for k,v in modes.items() if k in ['none','use','only_heave_constant']}
 for mode,(B,beta) in modes.items():
  plant.horizon_beta=beta
  p=np.array([plant.rollout_batch(X[j],F[None,j+1:j+9],B[j])[0] for j in ids])
  e=(p-X[ids[:,None]+np.arange(1,9)])*1000
  out.append(dict(**row,variant=mode,n=len(ids),rise_error_mm=e[:,-1,1].mean(),depth_rmse_mm=np.mean(e[:,-1,1]**2)**.5,heave_error_1_mm_s=e[:,0,7].mean(),heave_error_8_mm_s=e[:,-1,7].mean()))
save('rollout.csv',out)
for q in out:q['method']+=' '+q['variant']
summary(out,list(out[0])[5:])
