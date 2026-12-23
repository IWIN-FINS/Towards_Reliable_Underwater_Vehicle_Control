from scan import *
from multiprocessing import Pool
def run(f):
 x,w,b,y,t=data(f);z=p.model.lift(x)[:,36:]
 with open('split/'+f.stem+'.csv','w') as stream:
  wr=csv.writer(stream);wr.writerow(['trial','forward','lateral',*header[7:]])
  for u,l in itertools.product(np.linspace(0,1,21),repeat=2):
   g=np.array([u,1,l,.7,.7,.7])[None,:]**np.arange(8)[:,None]
   wr.writerow([f.stem,u,l,*metrics(err(rollout(x,w,b,g,z),y))])
if __name__=='__main__':
 with Pool(8) as pool:pool.map(run,[Path('../depth_diagnosis')/(f.stem+'.npz') for f in sorted(Path('grid').glob('*.csv'))])
