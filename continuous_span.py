from joint_middle import load,np,ThreadPoolExecutor
# Dimensionless diffusivity relative to FULL span and full observation window.
# Conditional step-boundary scenarios. No field calibration.
def kernel(z,t):
    n=np.arange(1,241)
    return 1-z-np.exp(-t[...,None]*(np.pi*n)**2)@(2*np.sin(n*np.pi*z)/(np.pi*n))
def envelope(geom,X,l,j,r,edges,initial=(-5,200)):
    L=geom[1]-geom[4]
    d=geom[l]-geom[r];z=(geom[l]-geom[j])/d
    T=edges[:,None]*(L/d)**2*np.arange(1,len(X)+1)/len(X)
    F=kernel(z,T);G=kernel(1-z,T)
    assert min(F.min(),G.min(),(1-F-G).min())>-1e-9
    assert min(np.diff(F,axis=0).min(),np.diff(G,axis=0).min())>-1e-9
    # Duhamel formula for step inputs. Every step response is monotone in D.
    out=[]
    for h0,sign in zip(initial,[1,-1]):
        Z=np.full((len(edges)-1,len(X)),h0,dtype=float)
        for k,A in [(l,F),(r,G)]:
            for i,b in enumerate(np.diff(np.r_[h0,X[:,k]])):
                Z[:,i:]+=b*(A[:-1] if b*sign>=0 else A[1:])[:,:len(X)-i]
        out.append(Z.min(0) if sign==1 else Z.max(0))
    return np.array(out)
def study(id):
    g,x,E=load(id)
    geom={j:g['ppt'+str(j)] for j in range(1,5)}
    start=np.searchsorted(E,.99)
    size=min(8000,(len(x)-start)//64*64)
    assert size>=640
    X=np.median(x[start:start+size].reshape(64,-1,x.shape[1]),axis=1)
    # medians treated as constant on each bin. Target scored at right edge.
    target=x[start+np.arange(1,65)*(size//64)-1]
    for j,l,r in [(3,2,4),(2,1,3)]:
        res=[]
        for a,b in [(.01,1),(.1,1),(.1,.1),(1,1)]:
            edges=np.geomspace(a,b,129 if a!=b else 2)
            lo,hi=envelope(geom,X,1,j,4,edges)
            ll,hh=envelope(geom,X,l,j,r,edges)
            y=target[:,j]
            def score(u,v):
                miss=np.maximum(u-y,y-v)
                return [round(float((v-u).mean()),2),int((miss>1e-6).sum()),round(float(max(0,miss.max())),3)]
            res.append([*score(lo,hi),*score(ll,hh),int((np.maximum(lo,ll)>np.minimum(hi,hh)+1e-6).sum())])
        print('LIQ bounds',id,j,res)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:list(pool.map(study,['02','03','04','05','06','07','08','09']))
