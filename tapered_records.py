from drain_schema import read
import numpy as np
import requests
# Public sand column dataset metadata; check channel availability before any analysis
try:
    r=requests.get("https://data.mendeley.com/public-api/datasets/bj459ydwsn/files?folder_id=root&version=3",headers={"Accept":"application/vnd.mendeley-public-dataset.1+json"},timeout=20)
    print("LIQ column",r.status_code,[(e.get('filename'),e.get('size')) for e in r.json()][:10])
except Exception as e:print("LIQ metadata",type(e).__name__)
def statistic(z):
    t=(np.arange(len(z))+.5)/len(z)
    return (8*t-4)@z/len(z)
def study(id):
    for name,w in read([id]):
        rows=w['test data'].iter_rows(values_only=True)
        head=[next(rows) for _ in range(23)]
        labels=head[21]
        idx=[0,labels.index('acc1')]+[i for i,z in enumerate(labels) if str(z).lower().startswith('ppt')]
        a=np.asarray([[r[j] for j in idx] for r in rows if isinstance(r[0],(int,float))],float)
        assert np.all(np.isfinite(a)) and np.all(np.diff(a[:,0])>0)
        t=a[:,0]; x=a[:,1:]-np.median(a[:500,1:],axis=0)
        energy=np.cumsum(x[:,0]**2);energy/=energy[-1]
        start=np.searchsorted(energy,.99)
        n=min(8192,512*((len(t)-start)//512))
        assert n>=512 and len(idx)>2
        z=x[start:start+n,1:]
        ref=statistic(z)
        print('LIQ held',id,n,len(ref),'unit',str(head[22][idx[2]])[:15],'dt',np.quantile(np.diff(t),[0,.5,1]).tolist(),'range',np.round([ref.min(),ref.max()],4).tolist())
        for m in [16,64,256]:
            b=z.reshape(m,-1,len(ref))
            y=b[:,b.shape[1]//2]
            alt=statistic(y)
            print('LIQ err',id,m,'point,bin,offset',np.round([max(abs(alt-ref)),max(abs(statistic(b.mean(1))-ref)),max(abs(statistic(y+10)-alt))],9).tolist())
for id in ['02','04','05','06']:
    try:study(id)
    except Exception as e:print('LIQ failed',id,type(e).__name__,str(e)[:90])
