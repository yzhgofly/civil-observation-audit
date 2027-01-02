from drain_schema import read
import numpy as np
import requests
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
        # Four global moments via block-local moments; neither endpoints nor raw histories retained.
        t=(np.arange(n)+.5)/n
        X=np.array([t**j for j in range(4)])
        H=np.array([[-4,8,0,0],[0,4,-4,0],[0,-2,3,0],[0,0,1,-1]])
        exact=H@X@z/n
        for m in [16,64]:
            center=(np.arange(m)+.5)/m
            s=(np.arange(n//m)+.5)/n-.5/m
            U=np.einsum('ij,kjl->ikl',np.array([s**j for j in range(4)]),z.reshape(m,-1,len(ref)))/n
            import math
            moments=np.array([sum(math.comb(j,i)*center**(j-i)@U[i] for i in range(j+1)) for j in range(4)])
            plain=H@np.array([center**j@U[0] for j in range(4)])
            print("LIQ moments",id,m,'recovered,means',np.max(abs(H@moments-exact)),np.max(abs(plain-exact)))
for id in ['02','04','05','06','03','16','18']:
    try:study(id)
    except Exception as e:print("LIQ record failure",id,type(e).__name__)
