from pressure_hats import *
dx=w/3
xx=(np.arange(3*M)+.5)*dx
def ops(f,t):
    d=f/dx**2
    a,V=eigh_tridiagonal(-np.r_[d[0],d[:-1]+d[1:],d[-1]],d)
    a[-1]=0
    integ=np.expm1(a*t)/np.where(a==0,1,a);integ[-1]=t
    return (V*np.exp(a*t))@V.T,(V*integ)@V.T,a,V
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
        hist=[np.c_[init,init]];Q=[];integ=np.zeros((len(f)+1,2));reads=np.zeros((3,len(f)+1,2)); time=0.
        # Vary pulse timing within successive eighths and delivery fractions.
        weights=r.dirichlet(np.ones(8))
        for j in range(8):
            u=np.clip(change-j/8,0,.125)
            y=hist[-1].copy()
            injection=r.uniform(.01,.99)/8
            total=0.
            times=np.unique([0,u,injection,.125])
            for s0,s1 in zip(times[:-1],times[1:]):
                if s0==injection:y[:,1]+=pulse*weights[j]
                l=s1-s0
                a,D=(f,A) if s0<u else (q,B)
                if l==0:continue
                E,I,a,V=D if l==.125 else ops(a,l)
                for b,Nt in enumerate([64,256,1024]):
                    start=int(round(time,12)*Nt)+1
                    stop=int(round(time+l,12)*Nt)
                    count=stop-start+1
                    if count>0:
                        coef=np.exp(a*(start/Nt-time))*np.expm1(a*count/Nt)/np.where(a==0,1,np.expm1(a/Nt))
                        coef[-1]=count
                        reads[b]+=V@((coef/Nt)[:,None]*(V.T@y))
                time+=l
                integ+=I@y
                total=total-sign[:,None]*a[faces,None]*np.diff(I@y,axis=0)[faces]/dx
                y=E@y
            hist.append(y);Q.append(total)
        h=np.stack(hist);Q=np.stack(Q)
        noise=r.uniform(-.002,.002,M)+np.linspace(0,1,9)[:,None]*r.uniform(-.003,.003,M)+r.uniform(-.001,.001,(9,M))
        yield bands,h,integ,pulse,reads+(h[0]-h[-1])[None,:,:]/(2*np.array([64,256,1024])[:,None,None])

def study(seed):
    rng=np.random.default_rng(seed+20)
    data=[]
    for bands,h,I,pulse,reads in generator(seed,90,True):
        span=10
        phi=np.array([np.clip(1-np.maximum(g[0]-np.arange(len(I)),np.arange(len(I))-g[-1])/span,0,1) for g in bands])
        K=-.09/dx*np.diff(np.pad(phi,((0,0),(1,1))),n=2)
        mass=phi.sum(1)*dx
        u=rng.uniform(-1,1,(2,1));v=rng.uniform(-1,1,(len(I),1))
        data_rows=[]
        for m in [7,11]:
            last=[]
            for g in bands:
                z=np.unique(np.r_[np.arange(g[0]-span,g[0],2),np.round(np.linspace(g[0],g[-1],m)).astype(int),np.arange(g[-1]+2,g[-1]+span+1,2)])
                basis=np.array([np.interp(np.arange(len(I)),z,s) for s in np.eye(len(z))])
                last.append(basis.T@h[-1,z])
            D=dx*np.einsum("ij,ijk->ik",phi,np.array(last)-h[0])
            for B in reads:
                R=D+K@B
                for eps in [.001,.0002]:
                    # Combined initial calibration and terminal pressure error
                    error=.005*mass[:,None]*(u-1)+eps*(K@v-abs(K).sum(1)[:,None])
                    data_rows.append([abs(R[:,0]).max(),*(R+error).max(0)])
        data.append(data_rows)
    return np.array(data)
b=study(132916);c=study(921658)
for i in range(12):
    cap=[.002390,.002964,.003136,.002428,.000720,.000725][i//2]
    print("LIQ readout",i,round(cap,6),[(z[:,i,1:]>cap+1e-8).sum(0).tolist() for z in [b,c]])
