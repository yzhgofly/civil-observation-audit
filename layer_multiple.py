import os
assert os.getenv('GITHUB_ACTIONS')=='true'
os.environ['OPENBLAS_NUM_THREADS']='1'
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import linprog
import numpy as np
# Nodes on layer boundary. Face conductance, volume-lumped storage.
def evolve(n,side):
    m=np.arange(n)
    slow=(m<n//2) if side==1 else ((m>=n//2) if side==2 else np.zeros(n,bool))
    k=np.where(slow,.5,1.)
    s=1+slow.astype(float)
    w=np.sqrt((s[1:]+s[:-1])/2)
    lam,Q=eigh_tridiagonal(-(k[1:]+k[:-1])*n*n/w**2,k[1:-1]*n*n/(w[:-1]*w[1:]))
    p=np.cumsum(1/k)[:-1]/sum(1/k)
    G=np.c_[1-p,p]
    out=[]
    for t in np.linspace(.002,.05,8):
        E=((Q*np.exp(t*lam))@Q.T)*w[None,:]/w[:,None]
        M=np.c_[E,G-E@G]
        assert M.min()>-1e-10 and abs(M.sum(1)-1).max()<1e-9
        out.append(M)
    return np.array(out)
def worst(P,Q,z,eps,eta):
    M=np.concatenate((P,-Q),axis=-1)
    A=M[:,np.array(z)-1,:].reshape(-1,M.shape[-1])
    n=P.shape[2]
    bounds=([(0,1)]*(n-2)+[(-eta,eta)]*2)*2
    vals=[]
    for row in M[-1]:
        res=linprog(-row,A_ub=np.r_[A,-A],b_ub=np.full(2*len(A),eps),bounds=bounds,method='highs')
        assert res.success
        vals.append(-res.fun)
    return max(max(vals),2*eta)
for n in [48,96]:
    F=[evolve(n,i) for i in range(3)]
    for eps,eta in [(.01,.005),(.05,.025)]:
        for fractions in [[.5],[.25,.5],[.25,.75],[1/3,2/3],[.25,.5,.75]]:
            z=[int(round(v*n)) for v in fractions]
            mat=np.array([[worst(P,Q,z,eps,eta) for Q in F] for P in F])
            print('LIQ multiple',n,eps,fractions,round(float(mat.diagonal().max()),5),round(float(mat.max()),5),flush=True)
