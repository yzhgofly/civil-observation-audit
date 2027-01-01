import os,numpy as np
assert os.environ.get("GITHUB_ACTIONS")=="true"
def w(h):return h+.3*h*h
def solve(u):return 2*u/(1+np.sqrt(1+1.2*u))
def check(N,src,cases=80,seed=45790):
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
    steps=12*((steps+11)//12)
    masks=[np.arange(N//2,n*N,N),np.arange(N//6,n*N,N//3)]
    # Common sensor positions for N=9,27,45. Stepwise upper/lower records, never hidden states.
    pars=[(0,1),(0,4),(1,1),(1,4),(1,12)]
    r=len(pars)
    U=np.full((r,cases,6*N),1.5)
    L=np.zeros_like(U)
    reject=np.zeros((r,cases),bool)
    slack=np.zeros_like(reject,dtype=float)
    for j in range(8):
        g=gen[:,j,:].repeat(N,axis=1)/steps
        V=[h]
        for i in range(steps):
            h=solve(prop(h)+g);V.append(h)
        V=np.stack(V)
        for b,(mi,a) in enumerate(pars):
            ids=masks[mi]
            s=steps//a
            obs=V[:,:,ids]
            lower=np.array([obs[i*s:(i+1)*s+1].min(0)-.01 for i in range(a)])
            upper=np.array([obs[i*s:(i+1)*s+1].max(0)+.01 for i in range(a)])
            if b==0:lim=[]
            lim.append((ids,s,lower,upper))
        for i in range(steps+1):
            if i:
                U=solve(prop(U));L=solve(prop(L))
            for b,(ids,s,lower,upper) in enumerate(lim):
                ix=min(i//s,len(lower)-1)
                ub=U[b][:,ids]
                reject[b]|=(ub<lower[ix]-1e-8).any(1)
                U[b][:,ids]=np.minimum(ub,upper[ix])
                L[b][:,ids]=np.maximum(L[b][:,ids],lower[ix])
        if not src:
            assert (L<=h+1e-8).all() and (U>=h-1e-8).all()
    print('LIQ window',N,src,reject.sum(1).tolist(), (w(U)-w(L)).sum(2).mean(1).round(3).tolist() if not src else '-')
    if not src:print('LIQ width',N,((w(U)-w(L)).sum(2)/N).mean(1).round(4).tolist())
if __name__=='__main__':
    for N in [9,27,45]:
        for src in (0,1): check(N,src,50)
