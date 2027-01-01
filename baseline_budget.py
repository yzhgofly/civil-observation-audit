from local_flux import *
def compute(seed,n):
    rng=np.random.default_rng(seed+20);other=np.random.default_rng(seed+90)
    out=[]
    for k,f,b,faces,h,Q,V,noise,near,S in generator(seed,n,True):
        L=dx*np.array(list(map(len,b)))
        q=(Q.sum(0)+rng.uniform(-.0005,.0005,(4,1))).reshape(2,2,2).sum(1)
        eps=rng.uniform(-.005,.005,(2,1));base=other.uniform(-1.,1.,(2,1))
        epslat=other.uniform(-1.,1.,(2,1))
        stats=[]
        for m,cap in [(7,.008783),(9,.004283)]:
            last=[]
            for g in b:
                z=np.round(np.linspace(0,len(g)-1,m)).astype(int)
                weights=np.array([np.interp(np.arange(len(g)),z,u).mean() for u in np.eye(m)])
                last.append(weights@h[-1,g[z]])
            d=np.array(last)-V[0]/L[:,None]+eps-(q+.001)/L[:,None]-.005-cap
            for a in [0,.002,.005,.01,.02]:
                stats.extend((d-a*base-a>1e-9).any(0))
        # Conditional sensitivity ONLY: unit coupling; positive source = contraction, no injection.
        # possible lateral contribution plus measurement error bounded by e.
        for e in [.005,.01,.02]:
            measured=8*S/L[:,None]+epslat*e
            stats.extend((measured-e>1e-9).any(0))
        out.append(stats)
    print("LIQ baseline",seed,np.array(out).sum(0).reshape(-1,2).tolist())
for seed in [3187,62411]:compute(seed,120)
