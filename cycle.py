from check import get,statistics
import os,numpy as np
from scipy.optimize import linprog
assert os.getenv('GITHUB_ACTIONS')=='true'
def arcs(z,rel):
    # upper limit on b[j]-b[i] from any two visits, whose flows have certain order
    yy=sorted(set(v[0] for v in z));n=len(yy);d={y:i for i,y in enumerate(yy)}
    W=np.full((n,n),np.inf)
    for m in range(1,13):
        group=sorted([(q,h,d[t]) for t,k,q,h in z if k==m])
        for l,(x,h,i) in enumerate(group):
            for j0 in range(l+1,len(group)):
                y,g,j=group[j0]
                if y>1.25*x:break
                if x*(1+rel)<=y*(1-rel) and g-h<W[i,j]:W[i,j]=g-h
    return W,yy
def limits(W):
    # minimum average closed walk length k. Lengths up to n include every simple cycle
    n=len(W);A=W.copy();res=[0.]
    for k in range(1,n+1):
        res.append(max(0.,-np.diag(A).min()/(2*k)))
        if k<n:A=np.min(A[:,:,None]+W[None,:,:],axis=1)
    edges=np.argwhere(np.isfinite(W))
    if len(edges):
        R=np.zeros((len(edges),n+1))
        for l,(i,j) in enumerate(edges):
            R[l,j]+=1;R[l,i]-=1;R[l,-1]=-2
        ans=linprog(np.eye(n+1)[-1],A_ub=R,b_ub=W[np.isfinite(W)],bounds=[(None,None)]*n+[(0,None)])
        assert ans.success and abs(ans.fun-max(res))<1e-6
    return max(res),max(res[:3]),res.index(max(res))
for st in (['07010000','06934500','06893000','06610000','07020500','06818000','01646500','01463500','09380000','05465500'] if __name__=='__main__' else []):
    try:
        z=[p for p in get(st) if 1980<=p[0]<2000 or 2005<=p[0]<2025]
        for rel in [.05,.02]:
            W,yy=arcs(z,rel)
            n=sum(y<2000 for y in yy)
            T,B,k=limits(W)
            X,Y=limits(W[:n,:n])[0],limits(W[n:,n:])[0]
            print('AUDIT cycle',st,rel,'edges',np.isfinite(W).sum(),'E1 E2 two all extra length',*[round(v,4) for v in [X,Y,B,T,T-max(X,Y,B),k]])
    except AssertionError:raise
    except Exception as err:print('AUDIT error',st,type(err).__name__)
