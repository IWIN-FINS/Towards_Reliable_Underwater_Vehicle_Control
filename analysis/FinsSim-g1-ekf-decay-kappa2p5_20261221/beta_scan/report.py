from scan import *
def load(src):
 files=sorted([f for f in Path('grid').glob('*.csv') if f.stem.rsplit('_',2)[0]==src])
 return np.array([np.loadtxt(f,delimiter=',',skiprows=1,usecols=range(4,17)) for f in files])
main=load('g1_tcst_decay_k2p5');keys=main[0,:,:3];h,v,a=keys.T
groups={'uniform':(h==v)&(v==a)&(a>=0),'hv':a==.7,'three':(h>=0)&(np.isclose(keys*10,np.round(keys*10)).all(1))}
def best(arr,sel,metric=5):
 m=arr.mean(0);return m[np.argmin(np.where(sel,m[:,metric],np.inf))]
train=[0,1,3,4];test=[2,5]

def write(name,head,rows):
 with open(name+'.csv','w') as stream:
  writer=csv.writer(stream);writer.writerow(head);writer.writerows(rows)
write('main_grid',header[4:],main.mean(0))
write('uniform',header[4:],main.mean(0)[groups['uniform']])
for name,sel in groups.items():
 print(name,'selected',best(main[train],sel)[:3])
sv=np.array([np.loadtxt(f,delimiter=',',skiprows=1,usecols=range(1,13)) for f in sorted(Path('split').glob('*k2p5*.csv'))])
write('split_mean',['forward','lateral',*header[7:]],sv.mean(0))
for k in range(3):
 m=sv[[j for j in range(6) if j%3!=k]].mean(0)
 print('omit round',k+1,m[m[:,4].argmin(),:2])
summary=[];horizons=[];angles=[]
probes=[(-1,-1,-1),(0,0,0),(.5,)*3,(.56,)*3,(.7,)*3,(1,)*3,(.7,1,.7),(.5,1,.7),(.1,1,0),(.85,1,.4,.7),(.85,1,.4,.8)]
for f in sorted(Path('grid').glob('*.csv')):
 source,route,rep=f.stem.rsplit('_',2)
 x,w,b,y,t=data(Path('../depth_diagnosis')/(f.stem+'.npz'))
 valid=[];last=-1
 for j,s in enumerate(t):
  if s-last>=800000000:valid.append(j);last=s
 for key in probes:
  e=err(rollout(x,w,b,gain(key)),y)
  label='/'.join(str(k) for k in key) if key[0]>=0 else 'none'
  for mode,arr in [('all',e),('nonoverlap',e[valid])]:
   summary.append([source,route,rep,label,mode,len(arr),*metrics(arr)])
  for j in range(8):
   horizons.append([source,route,rep,label,j+1,*metrics(e[:,j:j+1])[:3],np.sqrt((e[:,j,7:9]**2).mean(0))[0]*1000,np.sqrt((e[:,j,8]**2).mean())*1000])
 for a in np.linspace(0,1,21):
  e=err(rollout(x,w,b,gain((.85,1,.4,a))),y)
  angles.append([source,route,rep,a,*metrics(e)])
write('angular',['source','route','trial','angular',*header[7:]],angles)
write('trials',['source','route','trial','profile','mode','n',*header[7:]],summary)
write('steps',['source','route','trial','profile','step','xy','z','pos','heave','sway'],horizons)
for src in sorted(set(v[0] for v in summary)):
 print(src)
 for label in dict.fromkeys(r[3] for r in summary):
  rows=[r for r in summary if r[0]==src and r[3]==label]
  def agg(mode='all',rep='123'):return np.mean([r[6:] for r in rows if r[4]==mode and r[2] in rep],0)
  print(label,np.r_[agg()[[2,3,4,5,9]],agg(rep='3')[2],agg('nonoverlap')[2]].round(3))
 print('N',sum(r[5] for r in summary if r[0]==src and r[3]=='none' and r[4]=='all'))
for key in ['0.7/0.7/0.7','0.85/1/0.4/0.7']:
 print(key,[round(np.mean([r[7] for r in horizons if r[3]==key and r[4]==j and 'k2p5' in r[0]]),3) for j in range(1,9)])
