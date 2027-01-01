from local_flux import *
# A symmetric five-reservoir path. Units of storage per unit head are 1.
k0=.05
G=np.diff(np.eye(5),axis=0)
L=-k0*G.T@G
a,V=np.linalg.eigh(L)
time=np.linspace(0,1,1001)
h=(np.exp(time[:,None]*a)*(V.T@np.array([.1,.4,.7,.4,.1])))@V.T
q=-k0*h@G.T
for c in [0,.5,1]:
    s=.004
    # c part stored at center; rest goes outward symmetrically.
    d=s*np.array([.5*(1-c),0,c,0,.5*(1-c)])
    Y=h+time[:,None]*d
    flux=q+(1-c)*s/2*np.array([-1,-1,1,1])
    K=flux/(-Y@G.T)
    err=abs(h@L+d-flux@G-[0,0,s,0,0]).max()
    assert err<1e-12 and np.all((K>.04)&(K<.07))
    assert np.array_equal(h[:,[1,3]],Y[:,[1,3]])
    print('LIQ twin',c,float(K.min()),float(K.max()),float(err),float(abs(q-flux).max()),float((Y-h)[:,2].max()))
# Stress-test uncertain conversion of a deformation-derived proxy.
for seed in [467213,3187]:
    r=np.random.default_rng(seed+20)
    out=[]
    for k,f,b,faces,h,Q,V,noise,near,S in generator(seed,120,True):
        length=dx*np.array(list(map(len,b)))
        q=Q.sum(0)+r.uniform(-.0005,.0005,(4,1))
        d=(V[-1]-V[0])/length[:,None]
        offset=r.uniform(-.005,.005,(2,1))
        scores=[]
        for bias in [0,.02,.05,.1,.2]:
            # unknown gain mismatch in a proxy already mapped to storage units
            gain=bias*np.array([[-1],[1]])
            y=(1+gain)*d+offset
            lower=np.where(y-.005>=0,(y-.005)/(1+bias),(y-.005)/(1-bias))
            inflow=q.reshape(2,2,2).sum(1)+.001
            for z in [y-.005,lower]:
                flag=(z*length[:,None]-inflow>1e-9).any(0)
                scores.extend(flag)
            assert not flag[0]
        out.append(scores)
    print('LIQ gain',seed,np.array(out).sum(0).reshape(-1,4).tolist())
