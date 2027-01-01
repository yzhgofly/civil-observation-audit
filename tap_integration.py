from local_flux import *
def compute(seed,n):
    rng=np.random.default_rng(seed+20)
    out=[]
    for k,f,b,faces,h,Q,V,noise,near,S in generator(seed,n,True):
        L=dx*np.array(list(map(len,b)))
        d=(V[-1]-V[0])/L[:,None]
        q=(Q.sum(0)+rng.uniform(-.0005,.0005,(4,1))).reshape(2,2,2).sum(1)
        eps=rng.uniform(-.005,.005,(2,1))
        stats=[]
        for m in [3,5,7,9,12]:
            first=[];last=[]
            for g in b:
                # integrate piecewise linear interpolation through m actual taps
                z=np.round(np.linspace(0,len(g)-1,m)).astype(int)
                weights=np.array([np.interp(np.arange(len(g)),z,u).mean() for u in np.eye(m)])
                first.append(weights@h[0,g[z]])
                last.append(weights@h[-1,g[z]])
            for x0 in [np.array(first),V[0]/L[:,None]]:
                y=np.array(last)-x0
                stats.append([max(abs(y[:,0]-d[:,0])),*(y+eps-(q+.001)/L[:,None]-.005).max(0)])
        out.append(stats)
    return np.array(out)
a=compute(467213,120);b=compute(3187,120);c=compute(62411,120)
for i in range(10):
    cap=a[:,i,0].max()
    print('LIQ taps',[3,5,7,9,12][i//2],i%2,round(cap,6),[(int((z[:,i,0]>cap+1e-9).sum()),(z[:,i,1:]>cap+1e-9).sum(0).tolist()) for z in [b,c]])
