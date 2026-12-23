from analyze import *
def read(path):return list(csv.DictReader(open(path+'.csv',encoding='utf-8-sig')))
A=read('paired');B=read('counterfactual')
rows=[]
for route in ['line','figure8','both']:
 def series(data,label):
  return np.array([float(q['up_N']) for q in data if (q['route']==route or route=='both') and q['variant']==label])
 a=series(A,'actual')
 for data,mode in [(A,'k20'),(B,'no_heave'),(B,'no_angular'),(B,'no_bias'),(B,'at_target'),(B,'double_depth_weight'),(A,'half_effort')]:
  b=series(data,mode)
  rows.append(dict(route=route,variant=mode,n=len(b),actual_up_N=a.mean(),variant_up_N=b.mean(),variant_minus_actual_N=(b-a).mean(),median_difference_N=np.median(b-a),share_higher=np.mean(b>a+1e-6)))
  print(route,mode,*np.round([a.mean(),b.mean(),(b-a).mean(),np.median(b-a),np.mean(b>a+1e-6)],4))
save('action_summary.csv',rows)
