import os
assert os.getenv("GITHUB_ACTIONS")=="true"
import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog,milp,LinearConstraint,Bounds
p=np.pi/2
for n in [32]:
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
        for source in [1]:
            Y=P@h+source*q
            for count in [4]:
                ii=np.arange(n//(2*count),n,n//count)
                V=P[ii];v=Y[ii]
                for rule in ['base','both','free','smooth']:
                    A=np.vstack((V,-V,-G));B=np.r_[v+.001,-v+.001+(0 if rule=='miss' else T),np.zeros(n-1)]
                    if rule in ['free','smooth']:A=A[:2*count];B=B[:2*count]
                    if rule=='smooth':
                        A=np.vstack([A,G,-G]);B=np.r_[B,np.full(2*n-2,2.6/n)]
                    if rule in ['both']:
                        A=np.vstack([A,G]);B=np.r_[B,np.full(n-1,2.6/n)]
                    if rule in ['early','both']:
                        j=[n//4,3*n//4]
                        E=np.eye(n)[j]
                        A=np.vstack([A,E,-E]);B=np.r_[B,h[j]+.001,-h[j]+.001]
                    def opt(c):
                        o=linprog(c,A_ub=A,b_ub=B,bounds=(0,1.2))
                        assert o.success
                        return o.fun
                    low=np.array([opt(c) for c in np.eye(n)])
                    high=np.array([-opt(-c) for c in np.eye(n)])
                    need=v-.001-T-V@threshold
                    caps=np.cumsum(np.sort(V*(1.2-threshold),axis=1)[:,::-1],axis=1)
                    cert=max([int(np.searchsorted(row,q))+1 if q>0 else 0 for row,q in zip(caps,need)])
                    con=np.vstack([np.c_[A,np.zeros_like(A)],np.c_[np.eye(n),-1.2*np.eye(n)],np.c_[-np.eye(n),1.2*np.eye(n)]])
                    rhs=np.r_[B,threshold,1.2-threshold]
                    counts=[]
                    for sign in [1,-1]:
                        sol=milp(np.r_[np.zeros(n),sign*np.ones(n)],integrality=np.r_[np.zeros(n),np.ones(n)],bounds=Bounds(0,np.r_[np.full(n,1.2),np.ones(n)]),constraints=LinearConstraint(con,-np.inf,rhs),options={'time_limit':6,'mip_rel_gap':0.})
                        if sol.status==2:counts=[-1,-1];break
                        assert sol.success and np.max(con@sol.x-rhs)<1e-5
                        counts.append(round(sign*sol.fun))
                    actual=int(np.sum(h>=threshold))
                    if rule!='miss':assert counts[0]<=actual<=counts[1]
                    assert cert<=counts[0]
                    print('LIQ compare',ratio,rule,int(sum(low>=threshold)),int(sum(high>=threshold)),cert,*counts,actual)