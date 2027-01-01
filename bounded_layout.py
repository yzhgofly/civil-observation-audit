import os,numpy as np
assert os.environ.get("GITHUB_ACTIONS")=="true"
rng=np.random.default_rng(18253)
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
P=[np.zeros_like(F),packet(convert(rng.uniform(0,6,(n,1)),R)[:,0])*.52,packet(rng.random(n)*R[:,-1])*.52,packet(R[np.arange(n),low]+res[np.arange(n),low]/2)*.52]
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
    return best>1e-9
if __name__=="__main__":
    for m in (6,9,12,18):
        for p in (0,.5,1):
            x=design(m,p)
            noise=np.random.default_rng(777+m)
            C=[]
            for k in range(4):
                y=traces(x,k)+noise.uniform(-.005,.005,(n,len(t),m))
                C.append([int(screen(x,y,d).sum()) for d in (D,D/2)])
            assert C[0]==[0,0]
            print("LIQ layout",m,p,C)
