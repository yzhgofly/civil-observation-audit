from pressure_hats import *
from scipy.optimize import linprog
def stable(f):
    a=len(f)+1;d=np.where(f<.089,0.,f)*(a/6)**2
    diag=np.full(a,-.18*(a/6)**2);diag[[0,-1]]/=2
    v,V=eigh_tridiagonal(diag,d)
    return (V*np.exp(v/32))@V.T
def design(T,z,N,g=1):
    # N intervals; g subdivisions per sample, delta=1/(N*g)
    m=len(z);T=np.linalg.matrix_power(T,32//(N*g))
    assert 32%(N*g)==0
    rad=np.maximum(0.,1-T.sum(1))*H/2
    E=np.eye(len(T))[1+3*z];powers=[E]
    for i in range(N*g):powers.append(powers[-1]@T)
    X=[np.vstack(powers[::g])*H/2,np.tile(np.eye(m),(N+1,1))*.002,
        np.repeat(np.linspace(0,1,N+1),m)[:,None]*np.tile(np.eye(m),(N+1,1))*.003]
    for j in range(1,N*g+1):
        a=(j+g-1)//g
        block=np.vstack(powers[a*g-j:N*g-j+1:g])*rad
        X.append(np.pad(block,((a*m,0),(0,0))))
    X=np.hstack(X)
    tiny=abs(X).max(0)<1e-7
    return X[:,~tiny],abs(X[:,tiny]).sum(1)
def audit(y,X,b):
    y=y.ravel()-H/2
    A=np.c_[np.vstack([X,-X]),-np.ones(2*len(y))]
    res=linprog(np.r_[np.zeros(X.shape[1]),1],A_ub=A,b_ub=np.r_[y+b,-y+b],bounds=[(-1,1)]*X.shape[1]+[(0,None)],method='highs')
    if not res.success:
        print("LIQ uncertain")
        return False
    u,v=np.split(res.ineqlin.marginals,2)
    c=u-v;c/=max(1.,abs(c).sum())
    return c@y-abs(c@X).sum()-abs(c)@b>.0010001
def op(k,t):
    dx=6/(len(k)+1)
    d=k/dx**2
    a,V=eigh_tridiagonal(-np.r_[d[0],d[:-1]+d[1:],d[-1]],d)
    a[-1]=0
    return (V*np.exp(t*a))@V.T
r=np.random.default_rng(48313)
out={}
for trial in range(60):
    gap=r.uniform(.35,1.8);k=np.full(M-1,.09)
    k[np.abs(abs(x[:-1]+w/2-3)-gap)<.16]/=100

    f=np.r_[.09,np.repeat(k,3),.09]
    F=stable(f)
    change=r.uniform(.03,.97)
    q=np.full_like(f,.09) if trial%2==0 else np.maximum(f,.09*10**r.uniform(-1.8,-.2))
    init=r.uniform(0,H,33).repeat(11)
    dyn=[op(f,4)]
    trans=[]
    for j in range(4):
        u=np.clip(change-j/4,0,.25)
        A=op(q,.25-u)@op(f,u)
        trans.append(A)
        dyn.append(A@dyn[-1])
    exact=np.stack(dyn)[:,1::3]
    base=exact@init
    base+=r.uniform(-.002,.002,M)+np.linspace(0,1,5)[:,None]*r.uniform(-.003,.003,M)+r.uniform(-.001,.001,(5,M))
    pulse=.04*(abs((np.arange(3*M)+.5)*w/3-r.uniform(.2,5.8))<.2)
    a=[np.zeros(3*M)]
    for j,K in enumerate(trans):a.append(K@(a[-1]+pulse/4))
    add=np.stack(a)[:,1::3]
    raw=np.stack([d@init for d in [np.eye(3*M),trans[0],trans[1]@trans[0],trans[2]@trans[1]@trans[0],trans[3]@trans[2]@trans[1]@trans[0]]])[:,1::3]+base-exact@init
    for m,p in [(6,0),(12,0),(12,.2),(18,0),(27,0)]:
        z=place(k,m,p)
        for g in ([1,4] if m==12 and p==0 else [1]):
            vals=out.setdefault((m,p,g),np.zeros(4,int))
            args=design(F,z,4,g)
            for j,Y in enumerate([base,base+add,raw,raw+add]):
                flag=audit(Y[:,z],*args)
                if j%2==0:assert not flag
                vals[j]+=flag
for key,v in out.items():print("LIQ coherent",key,v.tolist())
