import os
assert os.getenv("GITHUB_ACTIONS")=="true"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy.linalg import eigh_tridiagonal
H=1.15;M=121;w=6/M;x=w*(np.arange(M)+.5)
def spectral(k,t):
    d=k/w**2
    a,V=eigh_tridiagonal(-np.r_[d[0],d[:-1]+d[1:],d[-1]],d);a[-1]=0
    end=(V*np.exp(t*a))@V.T
    u=t*a/20
    weight=(.5+np.exp(u[:,None]*np.arange(1,20)).sum(1)+.5*np.exp(20*u))/20
    mean=(V*weight)@V.T
    return end,mean
def place(k,m,p):
    # allocate intervals by mixed cumulative distance
    r=np.r_[0,(w/k).cumsum()]
    s=(1-p)*np.arange(M)/(M-1)+p*r/r[-1]
    a=[]
    for j in range(m):
        a.append(max(a[-1]+1 if a else 0,min(M-m+j,int(np.argmin(abs(s-j/(m-1)))))))
    return np.array(a)
def model(k,z,P,E,A):
    m=len(z);r=np.r_[0,(w/k).cumsum()]
    hats=np.array([np.interp(r,r[z],c) for c in np.eye(m)])
    mass=hats.sum(1)*w
    B=np.diff(np.eye(m),axis=0)
    G=(B.T/np.diff(r[z]))@B
    i,j=np.triu_indices(m+1,1)
    C=((np.arange(m)>=i[:,None])&(np.arange(m)<j[:,None])).astype(float)
    W=C*mass; F=C@G
    R=(W@(E[z]-np.eye(M)[z])+F@A[z])@P
    cap=H*np.maximum(R,0).sum(1)
    # shared offset per instrument ±o; common drift ±d, independent reading ±e
    def score(data,d=.003,o=.002,e=.001):
        y=data[z]
        noise=d*W.sum(1)+o*abs(F).sum(1)+e*(abs(-W+F/40)+abs(W+F/40)+.95*abs(F)).sum(1)
        return (W@y[:,0]+F@y[:,1]-cap-noise).max()>1e-8
    return score
def lab(seed=9152,n=120):
    rng=np.random.default_rng(seed);rr=np.random.default_rng(8471)
    counts={}
    for _ in range(n):
        gap=rng.uniform(.35,1.8)
        k=np.full(M-1,.09)
        k[np.abs(abs(x[:-1]+w/2-3)-gap)<.16]/=100
        P=spectral(k,4)[0]
        init=H*(abs(x-3)>gap)
        mid=P@init
        kk=[k,np.full(M-1,.09)]
        dyn=[spectral(q,1) for q in kk]
        center=rr.uniform(.2,5.8)
        pulse=.04*(abs(x-center)<.2)
        err=rr.uniform(-.001,.001,(M,21))
        mean=(err[:,0]/2+err[:,-1]/2+err[:,1:-1].sum(1))/20+rr.uniform(-.002,.002,M)
        drift=rr.uniform(-.003,.003)
        obs=np.c_[err[:,-1]-err[:,0]+drift,mean+drift/2]
        for h,(E,A) in enumerate(dyn):
            base=np.c_[E@mid-mid,A@mid]+obs
            signal=np.c_[E@pulse,A@pulse-.025*pulse]
            # impulse just after first sample, half weight at first sample removed
            for m in [6,12,18]:
                for p in [0,.5,1]:
                    z=place(k,m,p)
                    tests=[model(q,z,P,*d) for q,d in zip(kk,dyn)]
                    c=counts.setdefault((h,m,p),np.zeros(6,int))
                    for j,Y in enumerate([base,base+signal]):
                        t=[f(Y) for f in tests]
                        c[3*j:3*j+3]+=[t[h],all(t),t[0]]
    for key,c in counts.items():
        print('LIQ hat',key,c.tolist())
        assert not c[:2].any()
if __name__=="__main__":lab()
