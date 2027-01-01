import os
assert os.getenv("GITHUB_ACTIONS")=="true"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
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
        stats.append([scan(d,q,b),scan(d,q,b*0),scan(d,np.r_[0,q[1:-1],0],b),scan(point,q,b),scan(point,q,b,err=.0001)])
    print("LIQ replay",mode,float(max(drift)),(np.array(stats)>1e-8).sum(0).tolist())
    assert max(drift)<1e-8
for mode in ['base','clock','fixed','release','lateral','open']:run(mode)
