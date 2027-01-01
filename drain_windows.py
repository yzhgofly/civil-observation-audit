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
        for q in [.95,.99,.999]:
            start=np.searchsorted(energy,q)
            for width in [100,200]:
                end=start+width*((len(t)-start)//width)
                z=np.median(x[start:end,1:].reshape(-1,width,len(idx)-2),axis=1)
                z=z[:min(len(z),10000//width)]
                gain=np.max(z-np.minimum.accumulate(z,axis=0),axis=0)
                print('LIQ gain',id,q,width,np.round(gain,3).tolist())
                if width!=100:continue
                # Sensitivity only. No assumed field bound or source truth.
                # Every non-overlapping median is a proxy for a point reading.
                T=np.arange(len(z))+.5
                l,r=np.triu_indices(len(z),1)
                Q=1+2*(T[r]-T[l])/T[l]
                for H in [100.,150.]:
                    eps=1.
                    valid=(z[l]>=-eps)&(z[l]<=H+eps)&(z[r]>=-eps)&(z[r]<=H+eps)
                    u=np.clip((z[l]+eps)/H,0,1)
                    upper=2*ndtr(ndtri(.5*u)/np.sqrt(Q[:,None]))*H
                    bad=valid&(z[r]-eps>upper)
                    print('LIQ probe',id,q,H,bad.any(0).astype(int).tolist(),((z < -eps)|(z>H+eps)).any(0).astype(int).tolist())
with ThreadPoolExecutor(2) as pool:list(pool.map(study,['03','16','18','17','19']))
