import os,numpy as np
assert os.environ.get("GITHUB_ACTIONS")=="true"
rng=np.random.default_rng(71248)
n=180
res=rng.uniform(.65,1.45,(n,6))
low=rng.integers(0,6,n);res[np.arange(n),low]*=rng.uniform(3.,8.,n)
R=np.c_[np.zeros(n),res.cumsum(1)]
def convert(z,M):
    return np.array([np.interp(x,np.arange(7),y) for x,y in zip(z,M)])
def design(m,power,estimated=res):
    c=np.c_[np.zeros(n),np.cumsum(estimated**power,1)]
    z=np.array([np.interp((np.arange(m)+.5)*s[-1]/m,s,np.arange(7)) for s in c])
    return convert(z,R)
N=24
j=np.arange(N)
freq=np.pi*j[None,:]/R[:,[-1]]
D=.09
rate=D*freq**2
def packet(center):
    # Mean of two Fejer kernels, normalized to at most one.
    return (2-(j==0))*(1-j/N)*np.cos(center[:,None]*freq)/N
F=packet(convert(rng.uniform(.2,5.8,(n,1)),R)[:,0])*1.1
F[:,0]+=.05
P=[np.zeros_like(F),packet(convert(rng.uniform(0,6,(n,1)),R)[:,0])*.14,packet(rng.random(n)*R[:,-1])*.14,packet(R[np.arange(n),low]+res[np.arange(n),low]/2)*.14]
# Source added continuously at constant rate for t in [4,5].
t=np.linspace(0,10,201)
def traces(x,k):
    V=np.cos(x[:,:,None]*freq[:,None,:])
    T=t[None,:,None];L=rate[:,None,:]
    a=np.clip(T-4,0,1)
    B=-np.expm1(-a*L)/np.where(L>0,L,1)
    B[:,:,0]=a[:,:,0]
    A=np.exp(-T*L)*F[:,None,:]+P[k][:,None,:]*B*np.exp(-np.maximum(0,T-5)*L)
    y=A@V.transpose(0,2,1)
    return y
from statistics import NormalDist
G=NormalDist()
lookup=np.array([0.]+[-G.inv_cdf(i/20000) for i in range(1,10001)])
def screen(x,y,Dmin):
    left=np.c_[-x[:,0],x[:,:-1]]
    right=np.c_[x[:,1:],2*R[:,-1]-x[:,-1]]
    d=right-left;p=(x-left)/d
    best=np.full(len(x),-10.)
    # Uniform time derivative ceiling for every passive candidate in specified
    # initial spectral class. Noisy sensor samples, ±.005 error allowed.

    for end in [60,80,90,100,110,120,140,160,180,200]:
        for start in [0,40,60,80,90,100]:
            if start>=end:continue
            a=Dmin*np.pi**2*(end-start)*.05/d**2
            # survival <= absolute odd series, geometric tail
            S=np.minimum(1,(4/np.pi)*np.exp(-a)/(-np.expm1(-8*a)))
            L0=(rate*(1.1*(2-(j==0))*(1-j/N)/N)*np.exp(-.5*rate*t[start])).sum(1)[:,None]
            z=y[:,start:end+1].max(1)+.005+.025*L0
            l=np.c_[z[:,0],z[:,:-1]]
            r=np.c_[z[:,1:],z[:,-1]]
            bound=l*(1-p)+r*p+np.maximum(0,1.15-np.minimum(l,r))*S
            best=np.maximum(best,(y[:,end]-.005-bound).max(1))
    # Independent passive temporal increment test using only observed rise,
    # a coefficient envelope and the constant diffusivity range [.045,.09].
    A=1.1*(2-(j==0))*(1-j/N)/N
    basis=np.abs(np.cos(x[:,:,None]*freq[:,None,:]))*A
    import math

    cond=np.full(len(x),-10.)
    tv=np.full(len(x),-10.)
    inc=np.full(len(x),-10.)
    for end in [60,80,90,100,110,120,140,160,180,200]:
        for start in [0,40,60,80,90,100]:
            if start>=end:continue
            if start:
                q=1+2*(end-start)/start
                idx=np.ceil(np.clip((y[:,start]+.005)/1.15,0,1)*10000).astype(int)
                v=lookup[idx]/math.sqrt(q)
                cap_cond=1.15*np.where(idx>0,np.vectorize(lambda z:2*G.cdf(-z))(v),0.)
                cond=np.maximum(cond,(y[:,end]-.005-cap_cond).max(1))
                u=math.sqrt(math.log(q)/(2*(q-1)))
                cap_tv=1.15*(math.erf(math.sqrt(q)*u)-math.erf(u))
                tv=np.maximum(tv,(y[:,end]-y[:,start]-.01-cap_tv).max(1))
            lo=rate*(Dmin/D)
            optimal=np.log(end/start)/(t[end]-t[start]) if start else np.inf
            lam=np.clip(optimal,lo,rate)
            delta=np.exp(-lam*t[start])*(-np.expm1(-lam*(t[end]-t[start])))
            cap=(basis*delta[:,None,:]).sum(2)
            inc=np.maximum(inc,(y[:,end]-y[:,start]-.01-cap).max(1))
    return np.array([(best>1e-9).sum(),(inc>1e-9).sum(),(tv>1e-9).sum(),(cond>1e-9).sum()]).tolist()
if __name__=="__main__":
    for m in (6,9,12,18):
        for p in (0,1):
            x=design(m,p)
            noise=np.random.default_rng(777+m)
            C=[]
            for k in range(4):
                y=traces(x,k)+noise.uniform(-.005,.005,(n,len(t),m))
                C.append([screen(x,y,d) for d in (D/2,)])
            assert not np.any(C[0])
            print("LIQ layout",m,p,C)
