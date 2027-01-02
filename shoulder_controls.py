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
        T=(np.arange(256)+.5)/256
        W=np.column_stack([4*T*(1-T),8*T-4])/256
        cnt=0
        for j in range(8):
            u=np.clip(change-j/8,0,.125)
            y=hist[-1].copy();y[:,1]+=pulse/8
            total=0.
            for l,a,D in [(u,f,A),(.125-u,q,B)]:
                if l==0:continue
                E,I,a,V=D if l==.125 else ops(a,l)
                take=(T>time)&(T<=time+l)
                cnt+=take.sum()
                if take.any():
                    coeff=np.exp(a[:,None]*(T[take]-time))@W[take]
                    for i in range(2):reads[i]+=V@((V.T@y)*coeff[:,i,None])
                time+=l
                y=E@y
            hist.append(y)
        assert cnt==256
        yield bands,reads,T,W
def study(seed):
    data=[]
    for bands,reads,T,W in generator(seed,120,True):
        row=[]
        for m in [7,9,11,15,23]:
            score=[]; counts=[]
            for g in bands:
                X=np.arange(len(xx))
                phi=np.clip(1-np.maximum(g[0]-X,X-g[-1])/10,0,1)
                offset=[10] if m==11 else [10,4]
                inside=np.round(np.linspace(g[0],g[-1],m+2-2*len(offset))).astype(int)
                z=np.unique(np.r_[g[0]-np.array(offset),inside,g[-1]+np.array(offset)])
                counts.append(len(z))
                b=np.array([np.interp(X,z,s) for s in np.eye(len(z))])
                K=b@(-.09/dx*np.diff(np.pad(phi,(1,1)),n=2))
                mass=dx*b@phi
                R=K@reads[0,z]+mass@reads[1,z]
                coeff=np.outer(W[:,0],K)+np.outer(W[:,1],mass)
                assert abs(W[:,1].sum())<1e-12
                # worst-case static offsets, linear drift and per-reading errors
                score.append([*R,abs(coeff.sum(0)).sum(),abs(T@coeff).sum(),abs(coeff).sum()])
            row.append(np.c_[score,counts])
        data.append(row)
    return np.array(data)
train=study(345298)
test=np.concatenate([study(i) for i in [828217,132117,83297]])
for j,m in enumerate([7,9,11,15,23]):
    cap=max(abs(train[:,j,:,0]).ravel())
    y=test[:,j]
    print('LIQ sensors',m+2,'cap',cap,'testmax',abs(y[:,:,0]).max(),'actual max count',[y[:,:,5].min(),y[:,:,5].max()])
    for b in [0,.0002]:
        margin=b*y[:,:,2:5].sum(2)
        print('LIQ budget',b,'raw,one margin,two margins',[(y[:,:,:2]>cap+f*margin[:,:,None]+1e-10).any(1).sum(0).tolist() for f in [0,1,2]])
