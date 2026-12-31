import os,numpy as np
from scipy.optimize import linprog
assert os.getenv("GITHUB_ACTIONS")=="true"
def calc(L,U,F,B):
    # x(t+1)-x(t) <= G(t)+B(t)+net inflow
    n=L.shape[1]; T=len(F)
    S=((np.arange(2**n)[:,None]>>np.arange(n))&1)
    inout=abs(np.diff(S,axis=1))
    leave=S[:,None,:]*(1-S[None,:,:])
    cost=F@inout.T+B@S.T
    D=-S@U[0]-cost[0]
    for t in range(1,T):
        z=(leave*L[t]).sum(2)-(leave*U[t]).sum(2).T
        D=(D[:,None]+z).max(0)-cost[t]
    dyn=max(D+S@L[-1])
    cum=np.r_[np.zeros((1,len(S))),cost.cumsum(0)]
    fixed=max((L[j]@S.T-U[i]@S.T-(cum[j]-cum[i])).max() for i in range(T) for j in range(i+1,T+1))
    return np.array([max(0,L[-1].sum()-U[0].sum()-B.sum()),fixed,dyn])
def lp(L,U,F,B):
    T,n=B.shape
    a=(T+1)*n;b=a+T*(n-1)
    A=np.zeros((T*n,b+T*n))
    for t,i in np.ndindex(T,n):
        r=t*n+i
        A[r,r+n]=1;A[r,r]=-1;A[r,b+r]=-1
        if i<n-1:A[r,a+t*(n-1)+i]=1
        if i>0:A[r,a+t*(n-1)+i-1]=-1
    m=linprog(np.r_[np.zeros(b),np.ones(T*n)],A_ub=A,b_ub=B.flatten(),bounds=list(zip(L.flat,U.flat))+list(zip(-F.flatten(),F.flat))+[(0,None)]*(T*n))
    assert m.success
    return m.fun
def make(rng,active,n=6,T=8):
    c=rng.uniform(.6,1.6,n)
    p=rng.uniform(.02,.26,n)
    hidden=rng.choice(np.arange(1,n-1),2,replace=False)
    p[hidden]=rng.uniform(.55,1,2)
    f=rng.uniform(.015,.12,n-1)
    G=np.zeros((T,n))
    if active:
        for k in [1,5]:G[k,rng.integers(n)]=rng.uniform(.09,.28)
    B=np.zeros_like(G);B[:,0]=.02
    X=[p*c]
    for j in range(T):
        flow=-np.diff(X[-1]/c)*f
        X.append(X[-1]+np.diff(np.r_[0,-flow,0])+G[j]+B[j]*rng.random()-X[-1]*rng.uniform(0,.025,n))
    X=np.array(X)
    H=2
    assert (X>=0).all() and (X<=c*H).all()
    return X,c,hidden,np.tile(f*H,(T,1)),B,G.sum(),rng.uniform(-1,1,X.shape)
def box(data,e,h=2):
    X,c,hide,F,B,g,no=data
    L=np.maximum(X+e*c*(no-1),0);U=np.minimum(X+e*c*(no+1),2*c)
    L[:,hide]=0;U[:,hide]=c[hide]*h
    return L,U,F,B
if __name__=='__main__':
    for active in [0,1]:
        rng=np.random.default_rng(3113+active)
        data=[make(rng,active) for i in range(240)]
        for e in [0,.01,.03]:
            out=[];naive=[];noB=[]; bad=[];gain=[]
            for j,d in enumerate(data):
                args=box(d,e)
                L,U,F,B=args
                r=calc(*args)
                assert r[-1]<=d[5]+1e-7 and min(np.diff(r))>=-1e-7
                if j<30:assert abs(lp(*args)-r[-1])<1e-7
                obs=np.delete(np.arange(6),d[2])
                naive.append(max((L[k,obs]-U[i,obs]).sum() for k in range(1,9) for i in range(k))>1e-8)
                out.append(r)
                if not active and e==.01:
                    bad.append(calc(*box(d,e,.2))[-1]>1e-8)
                    noB.append(calc(L,U,F,np.zeros_like(B))[-1]>1e-8)
                    gain.append(calc(L,U,F*.1,B)[-1]>1e-8)
            M=np.array(out)
            print("LIQ study",active,e,"naive",sum(naive),"det",(M>1e-8).sum(0).tolist(),"strict",int(sum(M[:,2]>M[:,1]+1e-8)),"mean",M.mean(0).round(5).tolist(),"bad",sum(bad),sum(noB),sum(gain))
