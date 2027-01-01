import os
assert os.getenv("GITHUB_ACTIONS")=="true"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy.linalg import eigh_tridiagonal
M=195;H=1.15;w=6/M;x=(np.arange(M)+.5)*w
T,W=np.polynomial.legendre.leggauss(160);T=np.r_[0,(T+1)/2,1];W=W/2
def solve(k,u,t,forcing):
    d=k/w**2
    a,V=eigh_tridiagonal(-np.r_[d[0],d[:-1]+d[1:],d[-1]],d)
    a[-1]=0
    E=np.exp(t[:,None]*a)
    B=np.expm1(t[:,None]*a)/np.where(a==0,1,a)
    B[:,-1]=t
    h=(E*(V.T@u)+B*(V.T@forcing))@V.T
    return h

from scipy.optimize import linprog
def calc(g,cap):
    m=len(g)
    M=np.diff(np.eye(m),axis=0).T
    # min required total nonnegative injection allowing arbitrary sinks and flux errors
    ans=linprog(np.r_[np.ones(m),np.zeros(m-1)],A_ub=np.c_[-np.eye(m),M],b_ub=-g,bounds=[(0,None)]*m+[(-cap,cap)]*(m-1),method='highs')
    best=np.zeros(m+1);single=0.
    for j in range(1,m+1):
        v=g[:j][::-1].cumsum()[::-1]-cap*((np.arange(j)>0).astype(int)+int(j<m))
        best[j]=max(best[j-1],max(v+best[:j]))
        single=max(single,max(v))
    assert abs(ans.fun-best[-1])<1e-8
    return np.array([max(0,g.sum()),single,best[-1]])
for amp in [0,.007,.013]:
    r=np.random.default_rng(51131)
    outcomes=[]
    for i in range(120):
        gap=r.uniform(.35,1.8)
        init=.6*(abs(x-3)>gap)
        k=np.full(M-1,.09)
        k[np.abs(np.abs(x[:-1]+w/2-3)-gap)<.16]/=100
        f=np.zeros(M)
        mid=solve(k,init,np.array([4.]),f)[0]
        if i%2:k[:]=.09
        # unknown lateral inflow location, known total budget
        side=r.integers(0,13)
        loads=np.zeros(13);loads[side]=.009
        loads[r.choice(13,2,replace=False)]+=amp
        f=np.repeat(loads/15,15)/w
        f[0]+=.02/w
        h=solve(k,mid,T,f)
        flux=np.r_[.02,-k/w*(W@np.diff(h[1:-1],axis=1)),0.]
        d=(h[-1]-h[0]).reshape(13,15).sum(1)*w
        q=flux[::15]
        assert abs(d+np.diff(q)-loads).max()<1e-8
        er=.005;ef=.0006
        dh=(r.uniform(-er,er,13)-r.uniform(-er,er,13))*w*15
        dq=np.r_[0,r.uniform(-ef,ef,12),0]
        g=d+dh-2*er*w*15+np.diff(q+dq)
        scores=calc(g,ef)
        assert max(scores)<.009+2*amp+1e-8
        outcomes.append(scores)
    print("LIQ disjoint",amp,[(np.array(outcomes)>B+1e-8).sum(0).tolist() for B in [0,.009,.018]])
