import os,itertools as it
import numpy as np
assert os.environ.get('GITHUB_ACTIONS')=='true'
rng=np.random.default_rng(110932)
def study(n,b,N):
    S=np.array(list(it.product((0,1),repeat=n)))
    A=list(it.combinations(range(n),b))
    combos=np.array(A)
    sets=np.array(list(it.combinations(range(n),b-1)))
    cols=np.concatenate([combos,np.zeros((len(A),1),int)],axis=1)
    full=list(it.combinations(range(n),b-1))
    sub=np.array([[full.index(t) for t in it.combinations(a,b-1)] for a in A])
    def risk(h,states,layout):
        w=states@h
        code=states[:,layout]@(2**np.arange(layout.shape[1]))
        ix=np.arange(len(layout))
        mx=np.full((len(layout),2**layout.shape[1]),-np.inf)
        mn=-mx
        np.maximum.at(mx,(ix,code),w[:,None])
        np.minimum.at(mn,(ix,code),w[:,None])
        return (mx-mn).max(axis=1)/2
    out=[]
    for _ in range(N):
        h=rng.integers(1,11,n)
        order=rng.permutation(n)
        inv=sum((1-S[:,i])*S[:,j] for i,j in it.combinations(order,2))
        R=np.array([[risk(h,s,combos),risk(h,s,sets)[sub].max(1)] for k in [0,1,2,99] for s in [S[inv<=k]]]).reshape(8,-1)
        thick=A.index(tuple(sorted(np.argsort(-h,kind='stable')[:b])))
        z=(h.cumsum()-h/2)/h.sum()
        even=np.argmin(abs(z[combos]-np.arange(1,b+1)/(b+1)).sum(1))
        def best(mask):
            return min(np.flatnonzero(mask),key=lambda i:tuple(R[[2,0,4,3,6,7],i]))
        ids=[thick,even,R[0].argmin(),best(R[0]>=0)]
        for slack in [0,0.05]:
            ids.append(best((R<=R[:,[thick]]*(1+slack)+1e-9).all(0)))
        T=R[:,ids]
        assert (T[:,4]<=T[:,0]).all()
        out.append(T)
    M=np.stack(out)
    print('LIQ config',n,b,N)
    print('LIQ radii',M.mean(0).round(4).tolist())
    for i in [4,5]:
        print('LIQ guard',i,'win tie loss',[(sum(d<0).item(),sum(d==0).item(),sum(d>0).item()) for d in (M[:,:,i]-M[:,:,0]).T])
study(7,2,400)
study(8,3,400)
