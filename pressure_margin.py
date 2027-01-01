from pressure_hats import *
from scipy.optimize import linprog
def feasible(data,K,z,drift=.003):
    # time-major samples t=0,.25,.50,.75,1 relative to start at 4
    m=len(z); v=np.linspace(0,1,5)
    X=np.c_[K[:,z,:].reshape(5*m,M),np.tile(np.eye(m),(5,1)),np.repeat(v,m)]
    y=data[:,z].ravel()
    lim=np.r_[np.full(M,H/2),np.full(m,.002),drift]
    y=y-X[:,:M].sum(1)*H/2
    U=np.c_[np.vstack([X,-X]),-np.ones(2*len(y))]
    for method in ['highs-ds','highs-ipm']:
        res=linprog(np.r_[np.zeros(X.shape[1]),1],A_ub=U,b_ub=np.r_[y,-y],
            bounds=list(zip(-lim,lim))+[(0,None)],method=method)
        if res.success:
            a,b=np.split(res.ineqlin.marginals,2)
            v=a-b
            lower=(v@y-abs(v@X)@lim)/max(1.,abs(v).sum())
            if lower>.0010001:return False
            if abs(X@res.x[:-1]-y).max()<=.0010001:return True
    print("LIQ uncertain")
    return True
def audit():
    r=np.random.default_rng(17412)
    out={}
    for trial in range(60):
        gap=r.uniform(.35,1.8)
        k=np.full(M-1,.09)
        k[np.abs(abs(x[:-1]+w/2-3)-gap)<.16]/=100
        P=spectral(k,4)[0]
        init=r.uniform(.1,1.05,11).repeat(11)
        K=[spectral(a,.25)[0] for a in [k,np.full(M-1,.09)]]
        def path(b):
            L=[P]
            for j in range(4):L.append(K[int(j>=b)]@L[-1])
            return np.stack(L)
        paths=[path(b) for b in (4,0,2)]
        h=trial%3
        base=paths[h]@init
        noise=r.uniform(-.002,.002,M)+r.uniform(-.001,.001,base.shape)
        drift=r.uniform(-.003,.003)
        base+=noise+np.linspace(0,1,5)[:,None]*drift
        center=r.uniform(.2,5.8)
        q=.04*(abs(x-center)<.2)
        source=np.zeros_like(base)
        for j in range(4):source[j+1]=K[int(j>=[4,0,2][h])]@(source[j]+(.5*q if j in (1,2) else 0))
        for m in [6,12,18]:
            for p in [0,.2,.5]:
                z=place(k,m,p)
                C=out.setdefault((m,p),np.zeros((3,5),int))
                for flag,Y in enumerate([base,base+source]):
                    possible=[feasible(Y,P0,z) for P0 in paths]
                    C[h,2*flag:2*flag+2]+=[not any(possible[:2]),not any(possible)]
                    if not flag:
                        assert possible[h]
                        C[h,4]+=not feasible(Y,paths[h],z,0)
    for key,u in out.items():print('LIQ feasible',key,u.tolist())
if __name__=='__main__':audit()
