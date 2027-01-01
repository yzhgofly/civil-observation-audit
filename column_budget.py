import os,numpy as np
assert os.environ.get('GITHUB_ACTIONS')=='true'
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

# Dimensionless one-dimensional column, unit layer width. Specific storage 1+0.6h.
# Explicit conservative finite volumes. Left/right boundaries closed.
def study(N,src):
    rng=np.random.default_rng(9823+src)
    n=6;cases=100
    k=rng.uniform(.018,.09,(cases,n))
    k[:,2]*=.12
    h0=rng.uniform(.01,.14,(cases,n))
    centers=rng.choice([1.,3.,4.,5.],cases)
    scale=rng.uniform(.65,1.1,cases)
    gen=np.zeros((cases,8,n))
    if src:
        for t in [1,5]:gen[np.arange(cases),t,rng.integers(0,n,cases)]=rng.uniform(.12,.25,cases)
    noise=rng.uniform(-.01,.01,(cases,9,n))
    x=(np.arange(n*N)+.5)/N
    h=h0.repeat(N,axis=1)+scale[:,None]*np.exp(-((x-centers[:,None])/.22)**2)
    K=k.repeat(N,axis=1)
    edge=2/(1/K[:,1:]+1/K[:,:-1])
    steps=int(np.ceil(.2*N**2))
    T=[h]
    for j in range(8):
        g=gen[:,j,:].repeat(N,axis=1)
        for it in range(steps):
            q=-edge*np.diff(h,axis=1)*N
            w=h+.3*h*h+(g-N*np.diff(q,axis=1,prepend=0.,append=0.))/steps
            h=2*w/(1+np.sqrt(1+1.2*w))
            assert h.min()>=0 and h.max()<2
        T.append(h)
    T=np.stack(T,1).reshape(cases,9,n,N)
    # screen using unit-width lumped harmonic connections, maximum inverse storage=1
    fields=[T[:,:,:,N//2],T.mean(3)]
    if not src:assert np.max(abs((T+.3*T*T).sum((2,3))-(T+.3*T*T).sum((2,3))[:,[0]]))<1e-8
    for label,F in zip(['point','mean'],fields):
        R=[]
        for i in range(cases):
            f=2/(1/k[i,:-1]+1/k[i,1:])
            A=np.diag(f,1)+np.diag(f,-1)
            y=F[i]+noise[i]
            r,_=batched(A,np.zeros(n),np.maximum(0,y-.01),np.minimum(2,y+.01),[1,2,5,10],16)
            R.append(r)
        print('LIQ column',N,src,label,np.sum(R,0).tolist())
    for name,V in zip(['point_invalid','average'],fields):
        M=[]
        for err in [.01,.03]:
            Y=V+noise*err/.01
            L=np.maximum(Y-err,0);U=np.minimum(Y+err,2.)
            lower=(L+.3*L**2).sum(2)
            # for a nonnegative bounded variable h^2 <= H*h. Compare time 0 to all subsequent times.
            rows=[]
            for H in [2.,1.6,1.5]:
                assert T[:,0].max()<=H
                rows.append(np.maximum(0,lower.max(1)-(1+.3*H)*U[:,0].sum(1)))
            # Independent bound on initial within-layer mean square dispersion is hypothetical.
            for v in [.05,.1,.2]:
                valid=T[:,0].var(axis=2).max(axis=1)<=v
                delta=np.maximum(0,lower.max(1)-(U[:,0]+.3*(U[:,0]**2+v)).sum(1))
                if name=='average' and N==24: print('LIQ var',src,err,v,int(valid.sum()),int(sum(valid & (delta>1e-8))))
            if name=='average':assert np.all(rows[0]<=gen.sum((1,2))+1e-8)
            M.append([int(sum(a>1e-8)) for a in rows])
        print('LIQ global',N,src,name,M)
    return fields
for src in [0,1]:
    X=study(12,src);Y=study(24,src)
    print('LIQ grid differences',src,[round(float(abs(a-b).max()),6) for a,b in zip(X,Y)])
