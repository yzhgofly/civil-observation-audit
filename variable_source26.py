from delay_set import *
from scipy.optimize import linprog
# Equal source blocks. Min amplitude via sparse linear programming
for key in ['4','6']:
    idx=plans[key][0];v=y2[idx];m=len(idx)
    for K in [1,8,32]:
        best=(1e6,)
        for r in np.geomspace(.01,1,13):
            for t in [.06,.12,.18,.21,.23,.24]:
                P,Q=model(r,t/K)
                B=I.copy();cols=[]
                for i in range(K):
                    cols.append(B[idx]@Q);B=B@P
                L=np.hstack(cols);V=B[idx]
                # h=tau*u, f=F*(2z-1); bound f via f=fpos-F
                from scipy.sparse import eye,hstack,vstack,csr_matrix
                N=n*K
                A=np.c_[V,L,-L.sum(1)]
                cap=hstack([csr_matrix((N,n)),eye(N),-2*np.ones((N,1))])
                sol=linprog(np.r_[np.zeros(n+N),1],A_ub=vstack([csr_matrix(A),csr_matrix(-A),cap]),b_ub=np.r_[v+.000999,-v+.000999,np.zeros(N)],bounds=[(0,c) for c in tau]+[(0,None)]*(N+1),method='highs')
                if sol.success and sol.fun<best[0]:
                    f=sol.x[n:-1]-sol.fun
                    err=max(abs(V@sol.x[:n]+L@f-v))
                    assert err<=.001 and max(abs(f))<=sol.fun+1e-7 and max(sol.x[:n]-tau)<1e-7
                    best=(sol.fun,float(r),t,float(err))
        print("LIQ block",key,K,best)
