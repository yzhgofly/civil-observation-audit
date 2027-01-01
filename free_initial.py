from pressure_hats import *
from scipy.optimize import linprog
def stable(f):
    # cut away uncertain edges and bound their surroundings as arbitrary Dirichlet histories
    a=len(f)+1; w0=6/a
    d=f/w0**2; d=np.where(f<.089,0.,d)
    loss=(f<.089)*(.09/w0**2)
    z=d+loss
    diag=-np.r_[z[0],z[:-1]+z[1:],z[-1]]
    v,V=eigh_tridiagonal(diag,d)
    initial=np.eye(a)
    obs=np.arange(1,a,3)
    result=[initial[obs]]
    for t in [.25,.5,.75,1.]:
        result.append(((V[obs]*np.exp(v*t))@V.T)@initial)
    return np.stack(result)
def audit(Y,F,z,full=True):
    m=len(z)
    K=F[:,z].reshape(5*m,3*M)
    rad=np.maximum(0.,1-K.sum(1))*H/2
    y=Y[:,z].ravel()-H/2
    X=np.c_[K,np.tile(np.eye(m),(5,1)),np.repeat(np.linspace(0,1,5),m)[:,None]*np.tile(np.eye(m),(5,1))]
    lim=np.r_[np.full(3*M,H/2),np.full(m,.002),np.full(m,.003)]
    # coarse initial grouping to choose direction only
    D=np.c_[K.reshape(len(y),M,3).sum(2),X[:,3*M:]]
    U=np.c_[np.vstack([D,-D]),-np.ones(2*len(y))]
    b=np.r_[y+rad,-y+rad]
    l=lim[2*M:]
    if full:
        D=X; l=lim; U=np.c_[np.vstack([D,-D]),-np.ones(2*len(y))]
    res=linprog(np.r_[np.zeros(D.shape[1]),1],A_ub=U,b_ub=b,bounds=list(zip(-l,l))+[(0,None)],method='highs')
    if not res.success:
        print('LIQ uncertain')
        return False
    u,v=np.split(res.ineqlin.marginals,2)
    c=u-v
    c/=max(1.,abs(c).sum())
    return c@y-abs(c@X)@lim-abs(c)@rad>.0010001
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
    for m in [6,12,18,27]:
        z=place(k,m,0)
        vals=out.setdefault(m,np.zeros(5,int))
        for j,Y in enumerate([base,base+add]):
            flag=audit(Y,F,z)
            if not j: assert not flag
            vals[j]+=flag
            if j:vals[2]+=audit(Y,F,z,False)

        raw=np.stack([d@init for d in [np.eye(3*M),trans[0],trans[1]@trans[0],trans[2]@trans[1]@trans[0],trans[3]@trans[2]@trans[1]@trans[0]]])[:,1::3]+base-exact@init
        assert not audit(raw,F,z)
        vals[3]+=audit(raw+add,F,z)
        vals[4]+=audit(raw+add,F,z,False)
for m,v in out.items():print("LIQ history",m,v.tolist())
