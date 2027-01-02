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
        hist=[np.c_[init,init]];Q=[];integ=np.zeros((len(f)+1,2))
        for j in range(8):
            u=np.clip(change-j/8,0,.125)
            y=hist[-1].copy();y[:,1]+=pulse/8
            total=0.
            for l,a,D in [(u,f,A),(.125-u,q,B)]:
                if l==0:continue
                E,I=D if l==.125 else ops(a,l)
                integ+=I@y
                total=total-sign[:,None]*a[faces,None]*np.diff(I@y,axis=0)[faces]/dx
                y=E@y
            hist.append(y);Q.append(total)
        h=np.stack(hist);Q=np.stack(Q)
        noise=r.uniform(-.002,.002,M)+np.linspace(0,1,9)[:,None]*r.uniform(-.003,.003,M)+r.uniform(-.001,.001,(9,M))
        yield bands,h,integ,pulse
def study(seed):
    rng=np.random.default_rng(seed+36)
    data=[]
    for bands,h,I,pulse in generator(seed,120,True):
        cases=[]
        for span in (1,6,10):
            phi=np.array([np.maximum(0,1-np.maximum(g[0]-np.arange(len(I)),np.arange(len(I))-g[-1])/span) for g in bands])
            phi=np.minimum(phi,1.)
            K=-.09/dx*np.diff(np.pad(phi,((0,0),(1,1))),n=2)
            mass=phi.sum(1)*dx
            delta=dx*phi@(h[-1]-h[0])
            true=dx*phi@pulse
            assert np.max(abs(delta+K@I-np.c_[np.zeros(2),true]))<1e-8
            trap=np.trapezoid(h,dx=.125,axis=0)
            # sparse readout, interpolate between taps including both band edges
            A=[]
            for g in bands:
                z=np.unique(np.r_[g[0]-span,g[0]-span//2,np.round(np.linspace(g[0],g[-1],7)).astype(int),g[-1]+span//2,g[-1]+span])
                basis=np.array([np.interp(np.arange(len(I)),z,u) for u in np.eye(len(z))])
                A.append(basis.T@(h[-1,z]-h[0,z]))
            sparse=dx*np.einsum("ij,ijk->ik",phi,np.array(A))
            u=rng.uniform(-1,1,(2,1));v=rng.uniform(-1,1,(len(I),1))
            temp=[]
            for typ,D,B in [(0,delta,I),(1,delta,trap),(2,sparse,I)]:
                R=D+K@B
                cap=abs(R[:,0]).max()
                for eps in [.001,.0002]:
                    error=.005*mass[:,None]*(u-1)+eps*(K@v-abs(K).sum(1)[:,None])
                    temp.append([cap,*(R+error).max(0)])
            cases.append(temp)
        data.append(cases)
    return np.array(data)
a=study(467213);b=study(3187);c=study(62411)
for i,m in enumerate([1,6,10]):
    for j in range(6):
        cap=a[:,i,j,0].max()
        print("LIQ collar",m,j,round(cap,6),[(z[:,i,j,1:]>cap+1e-8).sum(0).tolist() for z in [b,c]])
