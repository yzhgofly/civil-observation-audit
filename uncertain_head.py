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

# independent series, same data-generating family. One-step vs all-pairs scalar upper bound.
def batched(k,B,L,U,multipliers,h=16):
    T,n=L.shape
    m=np.asarray(multipliers)[:,None]
    r=m*k.sum(1)[None,:]
    z=U[0][None,:];maxrate=2*r+B
    hit=np.zeros(len(m),bool)
    for i in range(1,T):
        for _ in range(h):
            hi=np.minimum(z+maxrate/h,2)
            z=np.minimum(z+(((np.maximum(hi[:,None,:]-z[:,:,None],0)*k).sum(2))*m+B)/h,2)
        hit|=(z<L[i]-1e-8).any(1)
        z=np.minimum(z,U[i])
    simple=np.zeros(len(m),bool)
    for i in range(1,T):
        # joint envelope of scalar bounds from all earlier times
        a=2+B/r
        Q=a[:,None,:]+(U[None,:i,:]-a[:,None,:])*np.exp(-r[:,None,:]*np.arange(i,0,-1)[None,:,None])
        simple|=(Q.min(1)<L[i]-1e-8).any(1)
    return hit,simple
multipliers=[.25,.5,.8,1,1.25,1.5,2,4]
for active in [0,1]:
    rng=np.random.default_rng(12097+active)
    data=[sim(rng,active) for _ in range(250)]
    for e in [.01,.03]:
        counts=[]
        for c,k,B,P,hide,no,g in data:
            L=np.maximum(P+e*(no-1),0);U=np.minimum(P+e*(no+1),2)
            L[:,hide]=0;U[:,hide]=2
            a,b=batched(k/c[:,None],B/c,L,U,multipliers)
            counts.append([a,b,a&~b,b&~a])
        print('LIQ bracket',active,e,np.sum(counts,axis=0).tolist())
