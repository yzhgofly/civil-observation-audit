import os,numpy as np
assert os.environ.get("GITHUB_ACTIONS")=="true"
def w(h):return h+.3*h*h
def solve(u):return 2*u/(1+np.sqrt(1+1.2*u))
def check(N,src,cases=80,seed=9823):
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
    h=h0.repeat(N,axis=1)+scale[:,None]*np.exp(-((x-centers[:,None])/.22)**2)
    K=k.repeat(N,axis=1)
    edge=2/(1/K[:,1:]+1/K[:,:-1])
    steps=int(np.ceil(.2*N**2))
    assert edge.max()*2*N*N<=steps
    def prop(h):
        q=-edge*np.diff(h,axis=-1)*N
        return w(h)-N*np.diff(q,axis=-1,prepend=0.,append=0.)/steps
    cfg=[(m,r,e) for e in [.01,.03] for m,r in [(1,1),(1,4),(2,4),(3,4),(3,12)]]
    # Run observations at the same physical rates for both meshes
    steps=12*((steps+11)//12)
    cfg=[cfg[i] for i in [2,3,4,7,8,9]]
    idx=[np.sort(np.concatenate([np.arange(6)*N+int(N*(i+.5)/m) for i in range(m)])) for m,r,e in cfg]
    u=np.full((len(cfg),cases,6*N),1.5)
    l=np.zeros_like(u)
    deficit=np.zeros((len(cfg),cases))
    span=[]; reject=np.zeros_like(deficit)
    for j in range(8*steps+1):
        if j:
            h=solve(prop(h)+gen[:,(j-1)//steps].repeat(N,axis=1)/steps)
            l=solve(prop(l));u=solve(prop(u))
        if j%(steps//12):continue
        noise=rng.uniform(-1,1,h.shape)
        for b,(m,r,e) in enumerate(cfg):
            if j%(steps//r):continue
            z=idx[b]
            L=np.maximum(0,h[:,z]+e*(noise[:,z]-1))
            U=h[:,z]+e*(noise[:,z]+1)
            deficit[b]+=np.maximum(0,w(L)-w(u[b][:,z])).sum(1)/N
            reject[b]=np.maximum(reject[b],(L>u[b][:,z]+1e-8).any(1))
            u[b][:,z]=np.clip(u[b][:,z],L,U)
            l[b][:,z]=np.maximum(l[b][:,z],L)
        if not src:
            assert (u>=h-1e-8).all() and (l<=h+1e-8).all()
        if j==steps*5 or j==steps*8:
            span.append((w(u)-w(l)).sum(2).mean(1)/N)
    assert (deficit<=gen.sum((1,2))+1e-8).all()
    print('LIQ history',N,src,'det',reject.sum(1).tolist(),'mass',deficit.mean(1).round(5).tolist())
    if not src:print('LIQ width',N,np.array(span).round(3).tolist())
if __name__=='__main__':
    for N in [12,24]:
        for src in [0,1]:check(N,src,100)
