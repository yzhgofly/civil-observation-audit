import os,numpy as np
assert os.environ.get("GITHUB_ACTIONS")=="true"
def w(h):return h+.3*h*h
def solve(u):return 2*u/(1+np.sqrt(1+1.2*u))
def check(N,src,cases=80,seed=16872):
    rng=np.random.default_rng(seed+src)
    n=6
    k=rng.uniform(.018,.09,(cases,n))
    k[:,2]*=.12
    h0=rng.uniform(.01,.14,(cases,n))
    centers=rng.choice([1.,3.,4.,5.],cases)
    scale=rng.uniform(.65,1.1,cases)
    gen=np.zeros((cases,8,n))
    if src:
        for t in [1,5]:gen[np.arange(cases),t,rng.integers(0,n,cases)]=rng.uniform(.12,.25,cases)
    rng.uniform(-.01,.01,(cases,9,n))
    x=(np.arange(n*N)+.5)/N
    h=h0.repeat(N,axis=1)+scale[:,None]*np.exp(-((x-centers[:,None])/rng.uniform(.08,.38,cases)[:,None])**2)
    K=k.repeat(N,axis=1)
    edge=2/(1/K[:,1:]+1/K[:,:-1])
    steps=int(np.ceil(.2*N**2))
    assert edge.max()*2*N*N<=steps

    steps=4*((int(.4*N*N)+3)//4)
    phase=rng.choice([.5,1.,2.],cases)
    factors=np.stack([phase,np.ones(cases),np.full(cases,.5),np.full(cases,2.)])
    def advance(v,e,g=0):
        q=-e*np.diff(v,axis=-1)*N
        return solve(w(v)+(g-N*np.diff(q,axis=-1,prepend=0.,append=0.))/steps)
    ids=np.arange(N//6,n*N,N//3)
    U=np.full((4,cases,6*N),1.5)
    reject=np.zeros((4,cases),bool)
    for j in range(8):
        g=gen[:,j,:].repeat(N,axis=1)
        if src==2:
            # Same total, narrow injection at a third of each layer, between sensors
            shape=np.zeros(N);shape[N//3-1:N//3+2]=N/3
            g=g*np.tile(shape,n)
        for a in range(4):
            V=[h[:,ids]]
            for _ in range(steps//4):
                h=advance(h,edge*phase[:,None],g)
                V.append(h[:,ids])
            ylo=np.min(V,axis=0)-.01;yhi=np.max(V,axis=0)+.01
            for i in range(steps//4+1):
                if i:U=advance(U,edge[None]*factors[:,:,None])
                reject|=(U[:,:,ids]<ylo-1e-8).any(2)
                U[:,:,ids]=np.minimum(U[:,:,ids],yhi)
            if not src:assert (U[0]>=h-1e-8).all()
    print('LIQ stress',N,src,reject.sum(1).tolist(),int(reject[1:].all(0).sum()))
for src in [0,1,2]:check(27,src,100,16872 if not src else 16873-src)
