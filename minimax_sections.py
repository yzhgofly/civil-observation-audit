import os
assert os.getenv("GITHUB_ACTIONS")=="true"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy.optimize import linprog
def verify(m,f,e,l):
    A=np.diff(np.eye(m),axis=0).T
    a,b=np.triu_indices(m+1,1)
    price=4*e*np.diff(np.r_[0,l.cumsum()])[None,:]
    costs=((np.r_[0,l.cumsum()][b]-np.r_[0,l.cumsum()][a])*4*e+2*f*((a>0).astype(int)+(b<m)))
    out=[]
    for j in range(m):
        R=linprog(np.r_[np.zeros(m-1),-1],A_ub=np.vstack([np.c_[A,np.eye(m)[:,j]],-np.c_[A,np.eye(m)[:,j]]]),b_ub=np.tile(price.ravel(),2),bounds=[(-2*f,2*f)]*(m-1)+[(0,None)],method="highs")
        cut=costs[(a<=j)&(b>j)].min()
        assert R.success and abs(-R.fun-cut)<1e-9
        out.append(cut)
    return max(out)
r=np.random.default_rng(633)
for m in [2,3,6,12,18]:
    for f in [.0001,.001,.004,.005,.009]:
        e=.005
        u=np.ones(m)/m
        target=min(4*e,(4*e+4*f*(m-1))/m)
        opt=(target-2*f*np.r_[1,np.full(m-2,2),1])/(4*e) if f<e else u
        best=verify(m,f,e,opt)
        assert abs(best-target)<1e-9 and abs(opt.sum()-1)<1e-10
        uniform=verify(m,f,e,u)
        for _ in range(5):assert verify(m,f,e,r.dirichlet(np.ones(m)))>=best-1e-9
        print('LIQ optimum',m,f,round(uniform,7),round(best,7))
from scipy.linalg import eigh_tridiagonal
M=195;H=1.15;w=6/M;x=(np.arange(M)+.5)*w
T,W=np.polynomial.legendre.leggauss(160);T=np.r_[0,(T+1)/2,1];W=W/2
def solve(k,u,t,forcing):
    d=k/w**2
    a,V=eigh_tridiagonal(-np.r_[d[0],d[:-1]+d[1:],d[-1]],d)
    a[-1]=0
    E=np.exp(t[:,None]*a)
    B=np.expm1(t[:,None]*a)/np.where(a==0,1,a)
    B[:,-1]=t
    h=(E*(V.T@u)+B*(V.T@forcing))@V.T
    return h
def scan(d,q,b,pad=0.,err=.005):
    c=np.r_[0,np.cumsum(d-b-2*err*6/len(d))]
    i,j=np.triu_indices(len(c),1)
    return (c[j]-c[i]-q[i]+q[j]-2*pad).max()
def run(mode):
    r=np.random.default_rng(9152);stats=[];drift=[]
    for i in range(120):
        gap=r.uniform(.35,1.8)
        init=H*(abs(x-3)>gap)
        k=np.full(M-1,.045 if mode=='clock' else .09)
        if mode in ['fixed','release']:k[np.abs(np.abs(x[:-1]+w/2-3)-gap)<.16]/=100
        f=np.zeros(M)
        mid=solve(k,init,np.array([4.]),f)[0]
        if mode in ['clock','release']:k[:]=.09
        if mode=='open':f[0]=.03/w
        h=solve(k,mid,T,f)
        side=np.zeros(M)
        if mode=='lateral':
            a=h[:,M//2].copy()
            da=.09/w**2*(h[:,M//2+1]+h[:,M//2-1]-2*a)
            side=w*((W*da[1:-1])@(1-h[1:-1]/H))
            h=H-(H-h)*(1-a[:,None]/H)
        flux=np.r_[f[0]*w,-k/w*(W@np.diff(h[1:-1],axis=1)),0.]
        q=flux[::15]
        b=side.reshape(13,15).sum(1)
        d=(h[-1]-h[0]).reshape(13,15).sum(1)*w
        point=(h[-1,7::15]-h[0,7::15])*w*15
        drift.append(abs(d-b+np.diff(q)).max())
        changes=(h[-1]-h[0]).reshape(13,15)
        stats.append([scan(changes[:,step//2::step].mean(1)*w*15,q,b,err=e) for e in [.005,.0001] for step in [15,5,3,1]])
    print("LIQ replay",mode,float(max(drift)),(np.array(stats)>1e-8).sum(0).tolist())
    assert max(drift)<1e-8
for mode in ['base','clock','fixed','release','lateral','open']:run(mode)
