from storage_cut import calc,np
from scipy.linalg import expm
def reach(c,k,B,L,U,steps):
    # Comparison system, ignores drainage and negative gradients.
    a=np.minimum(U[0]/c,2.)
    h=1/steps;maxrate=(2*k.sum(1)+B)/c
    fail=False
    for i in range(1,len(L)):
        for _ in range(steps):
            high=np.minimum(a+h*maxrate,2.)
            a=np.minimum(a+h*((np.maximum(high[None,:]-a[:,None],0)*k).sum(1)+B)/c,2.)
        if np.any(L[i]>a*c+1e-8):fail=True
        a=np.minimum(a,U[i]/c)
    return fail
def sim(rng,active):
    n=6;T=8
    c=rng.uniform(.6,1.6,n)
    f=rng.uniform(.015,.12,n-1);k=np.diag(f,1)+np.diag(f,-1)
    p=rng.uniform(.02,.26,n)
    hide=rng.choice(np.arange(1,n-1),2,replace=False)
    p[hide]=rng.uniform(.55,1,2)
    B=np.zeros(n);B[0]=.02
    g=np.zeros((T,n))
    if active:
        for t in [1,5]:g[t,rng.integers(n)]=rng.uniform(.09,.28)
    drain=rng.uniform(0,.025,n)*c
    A=(k-np.diag(k.sum(1)+drain))/c[:,None]
    E=expm(np.block([[A,np.diag(1/c)],[np.zeros((n,2*n))]]))
    P=[p]
    for j in range(T):
        P.append(E[:n]@np.r_[P[-1],g[j]+B*rng.random()])
    P=np.array(P)
    assert P.min()>0 and p.max()+((g+B)/c).max(1).sum()<2
    return c,k,B,P,hide,rng.uniform(-1,1,P.shape),g.sum()
for active in (0,1):
    rng=np.random.default_rng(8510+active)
    data=[sim(rng,active) for _ in range(200)]
    for err in [.01,.03]:
        M=[]
        for c,k,B,P,hide,no,g in data:
            L=c*np.maximum(P+err*(no-1),0)
            U=c*np.minimum(P+err*(no+1),2)
            L[:,hide]=0;U[:,hide]=c[hide]*2
            F=np.tile(2*np.diag(k,1),(8,1))
            val=calc(L,U,F,np.tile(B,(8,1)))
            assert val[-1]<=g+1e-7
            z=[reach(c,k,B,L,U,s) for s in [1,8,32]]
            cut=val[-1]>1e-8
            M.append([cut,*z,cut or z[-1],cut and not z[-1],z[-1] and not cut,z[-1]!=z[-2]])
        print('LIQ continuous',active,err,np.sum(M,0).tolist())
