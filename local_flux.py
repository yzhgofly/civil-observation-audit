from pressure_hats import *
dx=w/3
xx=(np.arange(3*M)+.5)*dx
def ops(f,t):
    d=f/dx**2
    a,V=eigh_tridiagonal(-np.r_[d[0],d[:-1]+d[1:],d[-1]],d)
    a[-1]=0
    integ=np.expm1(a*t)/np.where(a==0,1,a);integ[-1]=t
    return (V*np.exp(a*t))@V.T,(V*integ)@V.T
def generator(seed,n,focus=False):
    r=np.random.default_rng(seed)
    for trial in range(n):
        gap=r.uniform(.35,1.8);k=np.full(M-1,.09)
        k[np.abs(abs(x[:-1]+w/2-3)-gap)<.16]/=100
        f=np.r_[.09,np.repeat(k,3),.09]
        change=r.uniform(.03,.97)
        q=np.maximum(f,.09*10**r.uniform(-1.8,0.))
        init=r.uniform(.05,1.,33).repeat(11)
        center=r.uniform(.2,5.8)
        if focus:center=3+(-1)**trial*gap+r.uniform(-.39,.39)
        pulse=.04*(abs(xx-center)<.2)
        A=ops(f,.125);B=ops(q,.125)
        masks=np.split(np.where(f<.089)[0],np.where(np.diff(np.where(f<.089)[0])>1)[0]+1)
        bands=[np.arange(g[0],g[-1]+2) for g in masks]
        faces=np.array([[b[0]-1,b[-1]] for b in bands]).ravel()
        sign=np.array([1,-1,1,-1])
        hist=[np.c_[init,init]];Q=[]
        for j in range(8):
            u=np.clip(change-j/8,0,.125)
            y=hist[-1].copy();y[:,1]+=pulse/8
            total=0.
            for l,a,D in [(u,f,A),(.125-u,q,B)]:
                if l==0:continue
                E,I=D if l==.125 else ops(a,l)
                total=total-sign[:,None]*a[faces,None]*np.diff(I@y,axis=0)[faces]/dx
                y=E@y
            hist.append(y);Q.append(total)
        h=np.stack(hist);Q=np.stack(Q)
        noise=r.uniform(-.002,.002,M)+np.linspace(0,1,9)[:,None]*r.uniform(-.003,.003,M)+r.uniform(-.001,.001,(9,M))
        vol=np.stack([h[:,b].sum(1)*dx for b in bands],axis=1)
        S=np.array([[0,pulse[b].sum()*dx/8] for b in bands])
        assert abs(np.diff(vol,axis=0)-Q.reshape(8,2,2,2).sum(2)-S).max()<1e-9
        yield k,f,bands,faces,h,Q,vol,noise,abs(abs(center-3)-gap)<.4,S
def layout(k,m):
    valid=(np.r_[k,.09]>.08)&(np.r_[.09,k]>.08)
    ok=np.where(valid)[0]
    return ok[((np.arange(m)+.5)*len(ok)/m).astype(int)]
def balance(seed,n,focus):
    rng=np.random.default_rng(seed+20)
    output=[]
    for k,f,b,faces,h,q,V,noise,near,S in generator(seed,n,focus):
        length=dx*np.array(list(map(len,b)))
        pair=np.stack([h[:,[g[0],g[-1]]].mean(1) for g in b],axis=1)*length[None,:,None]
        wq=rng.uniform(-1,1,(4,1));wv=rng.uniform(-1,1,(2,1))
        data=[near,S[:,1].sum()>0]
        for e,d in [(.005,.0005),(.01,.001),(.002,.0002)]:
            flow=(q.sum(0)+wq*d).reshape(2,2,2).sum(1)
            for i,Z in enumerate([V,pair]):
                res=Z[-1]-Z[0]+wv*e*length[:,None]-flow-(e*length[:,None]+2*d)
                flag=(res>1e-9).any(0)
                if i==0:
                    assert not flag[0] and (res[:,1]<=8*S[:,1]+1e-9).all()
                data.extend(flag)
        output.append(data)
    a=np.array(output,int)
    print("LIQ local",seed,"all",a.sum(0).tolist(),"near",a[a[:,0]==1].sum(0).tolist())
if __name__=='__main__':
    balance(76462,36,False)
    balance(467213,120,True)
