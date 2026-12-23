from scan import *
from multiprocessing import Pool
candidates=[(.7,.7,.7),(.56,)*3,(.7,1,.7),(.5,1,.7),(.1,1,0),(.5,1,.8),(1,1,1),(0,0,0)]
candidates=[(u,v,u,a) for u,v,a in candidates]+[(.85,1,.4,.7),(.85,1,.4,.8)]
class Probe(G1Plant):
 def rollout_batch(self,state,forces,bias=None):
  n=len(forces)
  return rollout(np.tile(state,(n,1)),forces@self.matrix.T,np.tile(self.bias if bias is None else bias,(n,1)),gain(self.key))
def probe(f):
 d=dict(np.load(f));pl=Probe(model,p.nominal,fm.matrix)
 m=FossenMPC(pl,fm,control_period=.05);m.weights[[0,2]]=350
 m.reset(d['f'][0]);out=[]
 for i in range(1,len(d['x'])):
  pl.bias=d['bias'][i].copy();seq=m.sequence.copy();prev=m.previous.copy()
  pl.key=candidates[0];m.solve(d['x'][i],d['refs'][i])
  if i<200 or i%25:continue
  base=m.sequence.copy();delta=abs(m.previous-d['f'][i]).max()
  if delta>1e-5:continue
  for key in candidates:
   pl.key=key;m.sequence=seq.copy();m.previous=prev.copy()
   m.solve(d['x'][i],d['refs'][i])
   wrench=fm.matrix@m.previous
   out.append([f.stem,i,*key,delta,wrench[1],np.linalg.norm(m.previous-base[0]),abs(m.previous).max()])
  m.sequence=base;m.previous=base[0].copy()
 print(f,len(out),flush=True)
 return out
if __name__=='__main__':
 with Pool(6) as pool:res=pool.map(probe,sorted(Path('../depth_diagnosis').glob('*k2p5*.npz')))
 with open('action.csv','w') as f:
  w=csv.writer(f);w.writerow(['trial','index','forward','vertical','lateral','angular','reproduction_max_N','up_N','force_change_L2_N','max_abs_N']);w.writerows(sum(res,[]))
