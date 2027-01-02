import os
assert os.getenv("GITHUB_ACTIONS")=="true"
import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog
p=np.pi/2
for n in [32,64,128]:
    x=(np.arange(n)+.5)/n
    s=np.sin(p*x)
    h=s+.1*np.sin(3*p*x)+.06*np.sin(5*p*x)
    upper=(1/.9)**(1/8)*(s+np.sin(3*p*x)/9)
    threshold=.18+.75*x
    print('LIQ fifth',n,round(max(h-upper),6),np.sum((h>=threshold)&(upper<threshold))/n)
    for ratio in [1,.1,.01]:
        K=np.where(x<.25,ratio,1.)/p**2
        S=np.where(x<.25,1.5,1.)
        G=np.diff(np.eye(n),axis=0)
        L=-(G.T@(G*(2/(1/K[1:]+1/K[:-1]))[:,None]))
        L[0,0]-=2*K[0]
        L=L*n*n/S[:,None]
        T=.12
        P=expm(L*T)
        assert P.min()>-1.e-10 and P.sum(1).max()<=1+1.e-10
        # Unknown production bounded pointwise by 1 pressure unit per unit time
        src=((x>.42)&(x<.72)).astype(float)
        q=np.linalg.solve(L,(P-np.eye(n))@src)
        for source in [0,1]:
            Y=P@h+source*q
            for count in [2,4,8]:
                idx=np.arange(n//(2*count),n,n//count)
                V=P[idx];v=Y[idx]
                a=np.cumsum(V,axis=1)
                b=np.cumsum(V[:,::-1],axis=1)[:,::-1]
                # monotone initial h, max 1.2
                def bounds(J):
                    low=np.maximum(0,((v[:,None]-.001-J-1.2*(V.sum(1)[:,None]-a))/a.clip(min=1e-16)).max(0))
                    high=np.minimum(1.2,((v[:,None]+.001)/b.clip(min=1.e-16)).min(0))
                    return low,high
                lo,hi=bounds(T)
                assert (lo<=h+1e-8).all() and (hi>=h-1e-8).all()
                bad=int((bounds(0)[0]>h+1e-8).sum())
                # LP tightens joint monotone profile, retaining the same source budget
                A=np.vstack([V,-V,-G]);B=np.r_[v+.001,-v+.001+T,np.zeros(n-1)]
                def opt(c):
                    o=linprog(c,A_ub=A,b_ub=B,bounds=(0,1.2))
                    assert o.success
                    return o.fun
                if n==64:
                    l=np.array([opt(c) for c in np.eye(n)])
                    u=np.array([-opt(-c) for c in np.eye(n)])
                    assert (l<=h+1.e-6).all() and (u>=h-1.e-6).all()
                    print('LIQ lp',ratio,source,count,[int((j>=threshold).sum()) for j in [lo,l,h,u,hi]],np.round([np.mean(hi-lo),np.mean(u-l)],4).tolist(),bad)
                if count==8:print('LIQ grid',n,ratio,source,round(np.mean(hi-lo),5),bad)
