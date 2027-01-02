from tongji_inventory import get
import numpy as np
from itertools import combinations
data={}
for code,w in get():
    if code!='S1':continue
    for sh in w:
        rows=sh.iter_rows(values_only=True)
        names=list(next(rows))
        idx=[names.index(p+s) for p in ['RP','GP'] for s in ['1-1','2-2','3-1','3-2']]
        a=np.array([[float(r[j]) if isinstance(r[j],(float,int)) else np.nan for j in [0]+idx] for r in rows])[:8448]
        assert np.max(abs(a[:,0]-np.arange(len(a))/256))<.00002
        b=a[:,1:].reshape(132,64,8)
        keep=np.isfinite(b).all((1,2))
        data[sh.title]=b[keep].mean(1)
        print('LIQ blocks',sh.title,keep.sum(),'labels', [names[j] for j in idx])
# All 12 assignments per prefix. Only the two anchors and new point visible at prediction.
for group in ['RP','GP']:
    ix=slice(0,4) if group=='RP' else slice(4,8)
    cal=np.vstack([data['Case4'],data['Case9']])[:,ix]
    for case in ['Case14','Case19']:
        X=data[case][:,ix]
        result=[]
        for pair in combinations(range(4),2):
            for j in sorted(set(range(4))-set(pair)):
                i=6-sum(pair)-j
                def vals(P):
                    B=P[:,pair].mean(1)
                    return P[:,j]-B,P[:,i]-B
                dc,rc=vals(cal);d,r=vals(X)
                w=dc@rc/max(dc@dc,1e-12)
                E=max(abs(rc-w*dc))
                full=w*d
                q=abs(full)-E
                safe=np.sign(full)*np.clip(q+np.maximum(abs(q),abs(d)),0,abs(full))
                ok=(d>=dc.min())&(d<=dc.max())
                old=np.maximum(abs(r),abs(d))
                err=np.array([old,abs(r),abs(r-full),abs(r-safe),abs(r-np.where(ok,safe,0))])
                valid=abs(r-full)<=E+1e-8
                assert not ((err[3]>old+1e-7)&valid).any()
                result.append(np.vstack([err,valid,abs(safe)>1e-9,ok]))
        Y=np.hstack(result)
        print('LIQ independent',group,case,Y.shape[1],Y[:5].mean(1).round(6).tolist(),(Y[:5]>Y[0]+1e-7).sum(1).tolist(),Y[5:].sum(1).tolist())
