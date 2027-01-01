from drain_schema import read
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.special import ndtr,ndtri
def study(id):
    for name,w in read([id]):
        rows=w['test data'].iter_rows(values_only=True)
        head=[next(rows) for _ in range(23)]
        labels=head[21]
        idx=[0,labels.index('acc1')]+[i for i,z in enumerate(labels) if str(z).lower().startswith('ppt')]
        a=np.asarray([[r[j] for j in idx] for r in rows if isinstance(r[0],(int,float))],float)
        print('LIQ completeness',id,len(a),np.isfinite(a).sum(0).tolist())
        assert np.all(np.isfinite(a)) and np.all(np.diff(a[:,0])>0)
        t=a[:,0]; x=a[:,1:]-np.median(a[:500,1:],axis=0)
        energy=np.cumsum(x[:,0]**2);energy/=energy[-1]
        print('LIQ input',id,np.round(t[np.searchsorted(energy,[.05,.95,.99,.999])],4).tolist())
        ch=[labels[h] for h in idx[1:]]
        # compare opposite trends in a synchronized 0.1 second interval
        for width in [100,200]:
            a0,a1=np.searchsorted(energy,[.05,.95])
            count=(len(x)-a0)//width
            z=np.median(x[a0:a0+count*width,1:].reshape(count,width,-1),axis=1)
            lag=500//width
            diff=z[lag:]-z[:-lag]
            into=(np.arange(len(diff))+lag+1)*width<=a1-a0
            after=np.arange(len(diff))*width>=a1-a0
            for cut in [1.,3.]:
                good=(diff.min(1)<-cut)&(diff.max(1)>cut)
                print('LIQ opposing',id,width,cut,int((good&into).sum()),int(into.sum()),int((good&after).sum()),int(after.sum()))
        return {v:a[:,j+1] for j,v in enumerate(ch)}
with ThreadPoolExecutor(2) as pool:
    records=dict(zip(['03','16','17','18','19'],pool.map(study,['03','16','17','18','19'])))
for l,r in [('16','17'),('18','19')]:
    if records[l] and records[r]:
        print('LIQ identical',l,r,[k for k,v in records[l].items() if k in records[r] and np.array_equal(v,records[r][k])])
