import csv,numpy as np
r=list(csv.DictReader(open('prior_trials_alpha.csv')))
keys='xy z pos xy8 z8 pos8 clip slew bias depth1 depth4'.split()
with open('prior_summary_alpha.csv','w') as f:
 w=csv.writer(f);w.writerow(['group','alpha',*keys])
 for g in ['all','stride8','line','figure8']+sorted(set(t['trial'] for t in r)):
  a=[t for t in r if t['mode']==('stride8' if g=='stride8' else 'all') and (g in ('all','stride8') or g in t['trial'])]
  x=np.array([[float(t[k]) for k in keys] for t in a]).reshape(-1,61,len(keys)).mean(0)
  for j,y in enumerate(x):w.writerow([g,j/20,*y])
  print(g,x[:,1].argmin()/20,x[:,2].argmin()/20,x[:,4].argmin()/20)
  if g=='all':
   for j in sorted(set([0,10,20,38,43,25,30,35,40,50,60,x[:,1].argmin(),x[:,2].argmin()])):print(j/20,x[j].round(3))
