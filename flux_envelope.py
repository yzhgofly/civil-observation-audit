import os,numpy as np
assert os.environ.get("GITHUB_ACTIONS")=="true"
def w(h):return h+.3*h*h
def solve(u):return 2*u/(1+np.sqrt(1+1.2*u))
def check(N,src,cases=80,seed=45678):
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
    h=h0.repeat(N,axis=1)+scale[:,None]*np.exp(-((x-centers[:,None])/rng.uniform(.06,.30,cases)[:,None])**2)
    K=k.repeat(N,axis=1)
    edge=2/(1/K[:,1:]+1/K[:,:-1])
    steps=int(np.ceil(.2*N**2))
    assert edge.max()*2*N*N<=steps
    def prop(h):
        q=-edge*np.diff(h,axis=-1)*N
        return w(h)-N*np.diff(q,axis=-1,prepend=0.,append=0.)/steps

    H=1.5;W=w(H)
    assert h.max()<=H
    # piecewise linear onesided profile on links, exactly matching cell-centered finite volumes
    jj=np.zeros_like(edge); kk=np.arange(1,6)*N-1
    truth=[];old=[];new=[];best=[]
    for it in range(1,8*steps+1):
        jj-=edge*np.diff(h,axis=-1)*N/steps
        h=solve(prop(h))
        if it not in (1,steps//4,steps,2*steps,4*steps,8*steps):continue
        obs=abs(jj[:,kk]); T=it/steps
        # Choose a symmetric half length of at most 1 around each interface.
        a=np.maximum(k[:,:-1],k[:,1:])
        length=np.minimum(1,np.sqrt(a*H*T/W))
        Q=.5*(a*H*T/length+W*length)
        assert np.all(obs<=Q+1e-8)
        # Exact resistance-weighted identity over each adjacent probe pair
        mid=np.arange(6)*N+N//2
        qlo=[];qhi=[]
        for j,b in enumerate(kk):
            ids=np.arange(mid[j],mid[j+1])
            rr=1/edge[:,ids]
            mass=(jj[:,ids]*rr).sum(1)/rr.sum(1)
            err=(abs(ids-b)*rr*W/N).sum(1)/rr.sum(1)
            qlo.append(mass-err);qhi.append(mass+err)
        assert np.all(jj[:,kk]>=np.stack(qlo,1)-1e-8) and np.all(jj[:,kk]<=np.stack(qhi,1)+1e-8)
        naive=edge[:,kk]*H*T
        print("LIQ bound",N,it,steps,int((obs>naive+1e-9).sum()),round(float((obs/naive).max()),3),round(float((obs/Q).max()),3))
for N in [24,48,96]:check(N,0,100)
