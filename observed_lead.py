from pressure_hats import *
from scipy.optimize import linprog
def stable(f):
    a=len(f)+1;d=np.where(f<.089,0.,f)*(a/6)**2
    diag=np.full(a,-.18*(a/6)**2);diag[[0,-1]]/=2
    v,V=eigh_tridiagonal(diag,d)
    return (V*np.exp(v/32))@V.T
def design(T,z,N,g=1):
    # N intervals; g subdivisions per sample, delta=1/(N*g)
    m=len(z);T=np.linalg.matrix_power(T,4//g)
    assert 4%g==0
    rad=np.maximum(0.,1-T.sum(1))*H/2
    E=np.eye(len(T))[1+3*z];powers=[E]
    for i in range(N*g):powers.append(powers[-1]@T)
    X=[np.vstack(powers[::g])*H/2,np.tile(np.eye(m),(N+1,1))*(.002+.003*(2-N/8)),
        np.repeat(np.linspace(0,N/8,N+1),m)[:,None]*np.tile(np.eye(m),(N+1,1))*.003]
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

import requests
for doi in ['10.4231/d3bn9x41n','10.4231/d36w96978']:
    try:
        a=requests.get("https://api.datacite.org/dois/"+doi,timeout=15).json()['data']['attributes']
        print("LIQ archive",a['url'],a['contentUrl'],a['relatedIdentifiers'][:2])
        response=requests.get(a['url'],timeout=15)
        print("LIQ public",response.status_code,response.url.split('?')[0][:130],response.headers.get("content-type"))
    except Exception as e:print("LIQ unavailable",type(e).__name__)
def layout(k,m):
    # allocate equal free length to left, central and right stable components
    idx=np.arange(M);d=np.r_[k,.09]
    valid=(d>.08)&(np.r_[.09,k]>.08)
    ok=idx[valid]
    return ok[((np.arange(m)+.5)*len(ok)/m).astype(int)]
r=np.random.default_rng(177882)
out={}
for trial in range(32):
    gap=r.uniform(.35,1.8);k=np.full(M-1,.09)
    k[np.abs(abs(x[:-1]+w/2-3)-gap)<.16]/=100
    f=np.r_[.09,np.repeat(k,3),.09]
    F=stable(f)
    change=r.uniform(.03,1.97)
    q=np.maximum(f,.09*10**r.uniform(-1.8,0.))
    init=r.uniform(.05,1.,33).repeat(11)
    center=r.uniform(.2,5.8)
    pulse=.04*(abs((np.arange(3*M)+.5)*w/3-center)<.2)
    A=op(f,.125);B=op(q,.125)
    y=[init];v=[np.zeros_like(init)]
    for j in range(16):
        u=np.clip(change-j/8,0,.125)
        K=A if u==.125 else B if u==0 else op(q,.125-u)@op(f,u)
        y.append(K@y[-1]);v.append(K@(v[-1]+pulse/8*(j>=8)))
    base=np.stack(y)[:,1::3]+r.uniform(-.002,.002,M)+np.linspace(0,2,17)[:,None]*r.uniform(-.003,.003,M)+r.uniform(-.001,.001,(17,M))
    add=np.stack(v)[:,1::3]
    for m,h,N in [(12,1,8),(12,1,16),(12,0,16),(18,1,16)]:
        z=layout(k,m) if h else place(k,m,0)
        X,b=design(F,z,N)
        vals=out.setdefault((m,h,N),np.zeros(4,int))
        for j,Y in enumerate([base,base+add]):
            flag=audit(Y[-(N+1):,z],X,b)
            if not j:assert not flag
            vals[j]+=flag
            if j:
                near=abs(abs(center-3)-gap)<.4
                vals[2]+=int(near)
                vals[3]+=int(near and flag)
for key,v in out.items():print("LIQ lead",key,v.tolist())
