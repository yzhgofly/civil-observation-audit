from pressure_hats import *
from scipy.optimize import linprog
def audit(data,K,z,fine):
    # time-major samples t=0,.25,.50,.75,1 relative to start at 4
    m=len(z); v=np.linspace(0,1,5)
    X=np.c_[K[:,z,:].reshape(5*m,M),np.tile(np.eye(m),(5,1)),np.repeat(v,m)[:,None]*np.tile(np.eye(m),(5,1))]
    y=data[:,z].ravel()
    lim=np.r_[np.full(M,H/2),np.full(m,.002),np.full(m,.003)]
    y=y-X[:,:M].sum(1)*H/2
    U=np.c_[np.vstack([X,-X]),-np.ones(2*len(y))]
    for method in ['highs-ds','highs-ipm']:
        res=linprog(np.r_[np.zeros(X.shape[1]),1],A_ub=U,b_ub=np.r_[y,-y],
            bounds=list(zip(-lim,lim))+[(0,None)],method=method)
        if res.success:
            a,b=np.split(res.ineqlin.marginals,2)
            v=a-b
            lower=(v@y-abs(v@X)@lim)/max(1.,abs(v).sum())
            if lower>.0010001:
                # reuse test direction but evaluate support on fine model
                v=v/max(1.,abs(v).sum())
                s=v.reshape(5,m)
                bnd=H*np.maximum(np.einsum('ij,ijk->k',s,fine[:,z,:]),0).sum()+abs(v@X[:,M:])@lim[M:]
                return np.array([1,int(v@data[:,z].ravel()>bnd+.0010001)])
            if abs(X@res.x[:-1]-y).max()<=.0010001:return np.zeros(2,int)
    print("LIQ uncertain")
    return np.zeros(2,int)

def op(k,t):
    dx=6/(len(k)+1)
    d=k/dx**2
    a,V=eigh_tridiagonal(-np.r_[d[0],d[:-1]+d[1:],d[-1]],d)
    a[-1]=0
    return (V*np.exp(t*a))@V.T
def kernels(k):
    P=op(k,4)
    slow=op(k,.25); fast=op(np.full_like(k,.09),.25)
    mid=op(np.sqrt(.09*k),.25)
    half=op(np.full_like(k,.09),.125)@op(k,.125)
    options=[[slow]*4,[fast]*4,[slow]*2+[fast]*2,[mid]*4,[slow,half,fast,fast]]
    result=[]
    for steps in options:
        a=[P]
        for mat in steps:a.append(mat@a[-1])
        result.append(np.stack(a)[:,(slice(1,None,3) if len(k)>M else slice(None)),:])
    return result,options
r=np.random.default_rng(3881)
out={}
for trial in range(50):
    gap=r.uniform(.35,1.8);k=np.full(M-1,.09)
    k[np.abs(abs(x[:-1]+w/2-3)-gap)<.16]/=100
    coarse,_=kernels(k)
    f=np.r_[.09,np.repeat(k,3),.09]
    fine,steps=kernels(f)
    case=trial%5
    init=r.uniform(0,H,33).repeat(11)
    base=fine[case]@init
    base+=r.uniform(-.002,.002,M)+np.linspace(0,1,5)[:,None]*r.uniform(-.003,.003,M)+r.uniform(-.001,.001,(5,M))
    pulse=.04*(abs((np.arange(3*M)+.5)*w/3-r.uniform(.2,5.8))<.2)
    a=[np.zeros(3*M)]
    for j,K in enumerate(steps[case]):a.append(K@(a[-1]+(.5*pulse if j in (1,2) else 0)))
    add=np.stack(a)[:,1::3]
    for m,p in [(6,0),(12,0),(12,.2),(18,.2)]:
        z=place(k,m,p)
        vals=out.setdefault((m,p),np.zeros((5,6),int))
        for j,Y in enumerate([base,base+add]):
            flags=np.array([audit(Y,K,z,F) for K,F in zip(coarse,fine)])
            if not j:assert flags[case,1]==0
            vals[case,j*3:j*3+3]+=[flags[:3,1].min(),flags[:,0].min(),flags[:,1].min()]
for key,arr in out.items():print("LIQ fine",key,arr.tolist(),arr.sum(0).tolist())
