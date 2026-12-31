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

# Spatial support stress: two fine compartments per reported unit.
def trial(rng,active):
    n=12
    c=rng.uniform(.3,.8,n)
    f=rng.uniform(.04,.19,n-1)
    f[::2]*=3
    k=np.diag(f,1)+np.diag(f,-1)
    coarse=np.diag(f[1::2],1)+np.diag(f[1::2],-1)
    p=rng.uniform(.01,.22,n)
    seen=np.arange(0,12,2)
    unseen=rng.choice(np.arange(1,12,2),3,replace=False)
    p[unseen]=rng.uniform(.8,1.45,3)
    d=rng.uniform(0,.02,n)
    T=8
    P=[p]
    G=np.zeros((T,n))
    if active:
        for j in [1,5]:G[j,rng.choice(seen)]=rng.uniform(.09,.21)
    for r in range(T):
        scale=rng.uniform(.3,1.,n-1)
        m=np.diag(f*scale,1)+np.diag(f*scale,-1)
        A=(m-np.diag(m.sum(1)+d))/c[:,None]
        E=expm(np.block([[A,np.diag(1/c)],[np.zeros((n,2*n))]]))
        P.append(E[:n]@np.r_[P[-1],G[r]])
    # maximum principle bound retaining events with h<=2.95 throughout
    assert p.max()+(G/c).max(1).sum()<2.95
    P=np.array(P)/1.5
    noisy=P+rng.uniform(-.01,.01,P.shape)
    order=rng.permutation(6)
    result=[]
    for count in range(7):
        ids=np.r_[seen,2*order[:count]+1]
        L=np.zeros((9,n));U=np.full((9,n),2.)
        L[:,ids]=np.maximum(noisy[:,ids]-.01,0);U[:,ids]=np.minimum(noisy[:,ids]+.01,2)
        a,b=batched(k/c[:,None],np.zeros(n),L,U,[1,1.5],16)
        result.append(np.r_[a,b])
    assert np.all(np.diff(np.array(result,dtype=int),axis=0)>=0)
    return result
for active in [0,1]:
    rng=np.random.default_rng(13157+active)
    Z=np.array([trial(rng,active) for j in range(150)])
    print('LIQ sampling',active,Z.sum(0).tolist())
