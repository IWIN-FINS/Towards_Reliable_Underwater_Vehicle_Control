import sys,json,hashlib,os,subprocess,shutil
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
M=D.parents[1]/'FinsSim-private/ros2_ws/runtime/g1_mpc/manual_pid_20261105'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def fit():
 plan=json.loads((M/'experiment_plan.json').read_text())
 assert all(sha(M/'research_sources'/k)==h for k,h in plan['source_sha256'].items())
 assert sha(M/'training/seed281/operator.json')=='e4150201652248eda3d6334863b13bb8068c7a1945bf22a1a087ba05d054606c'
 spans=[];audit={}
 for s in ('train','validation','test'):
    path=D/(s+'_export')/'transitions.npz'
    assert sha(path)==json.loads((path.parent/'metadata.json').read_text())['npz_sha256']
    assert sha(M/f'dataset/{s}.npz')==plan['dataset_sha256'][s]
    a=np.load(M/f'dataset/{s}.npz');b=np.load(path)
    t,i,j=np.intersect1d(a['timestamp_ns'],b['timestamp_ns'],return_indices=True)
    assert np.array_equal(a['u'][i],b['u'][j])
    assert np.isclose(b['dt'],.1) and np.all(np.diff(b['timestamp_ns'])[np.diff(b['seg'])==0]==100000000)
    if s!='train':assert len(i)==len(a['x'])==len(b['x'])
    spans.append((b['timestamp_ns'].min(),b['timestamp_ns'].max()+100000000))
    audit[s]=dict(old=len(a['x']),new=len(b['x']),paired=len(t),segments=len(np.unique(b['seg'])),sha256=sha(path))
 assert all(x[1]<y[0] for x,y in zip(sorted(spans),sorted(spans)[1:]))
 print(audit,flush=True)
 jobs=[]
 (D/'training').mkdir()
 for seed in [281,282,283]:
    cmd=[sys.executable,'-m','finshybrid.train','--train',str(D/'train_export/transitions.npz'),'--validation',str(D/'validation_export/transitions.npz'),'--output',str(D/f'training/seed{seed}'),'--seed',str(seed),'--steps','4800','--device','cuda','--cuda-graph','--nominal-params',str(M/'fossen_parameters.json')]
    with (D/f'fit{seed}.log').open('w') as f:jobs.append(subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT))
 assert [p.wait() for p in jobs]==[0,0,0]
 for seed in [281,282,283]:
    folder=D/f'training/seed{seed}'
    tr=json.loads((folder/'training.json').read_text())
    assert tr['steps']==4800 and tr['seed']==seed
    for s in ['train','validation']:assert tr['data_sha256'][s]==audit[s]['sha256']
    audit[str(seed)]={k:tr[k] for k in ('steps','accepted','best_step','validation8')}
    audit[str(seed)]['model_sha256']=sha(folder/'operator.json')
 (D/'audit.json').write_text(json.dumps(audit,indent=2))
if __name__=='__main__':fit()
