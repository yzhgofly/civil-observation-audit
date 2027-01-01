from conditional_tail import *
from scipy.special import ndtr,ndtri
from itertools import combinations
H=1.15
times=[40,60,80,90,100,110,120,140,160,180,200]
def check(y,rho=2,eps=.005):
    lo=np.maximum(0,(y-eps)/H)
    hi=np.minimum(1,(y+eps)/H)
    pair=np.zeros(len(y),bool)
    three=pair.copy()
    for i,k in combinations(times,2):
        q=1+rho*(k-i)/i
        cap=2*ndtr(ndtri(hi[:,i]*.5)/np.sqrt(q))
        pair|=(lo[:,k]>cap+1e-10).any(1)
    for i,jj,k in combinations(times,3):
        a,b,c=i,jj-i,k-jj
        u=a/(a+rho*b)
        v=1+rho*c/(a+b)
        beta=u*(v-1)/(v*(1-u))
        fac=np.exp(-.5*(np.log(v)+beta*np.log(u)))
        # beta = A1/(A1+B+C) C/B
        bl=a/(a+rho*b+c)*c/(rho*b)
        bh=rho*a/(rho*a+b+rho*c)*rho*c/b
        x=1-hi[:,jj]; z=1-lo[:,i]
        ratio=x/np.maximum(z,1e-14)
        lb=fac*x*ratio**np.where(ratio<1,bh,bl)
        three|=(1-lo[:,k]+1e-10<lb).any(1)
    return [int(a.sum()) for a in (pair,three,three&~pair,pair|three)]
if __name__=='__main__':
    for m in (9,18):
        for p in (0,1):
            x=design(m,p)
            for amp in (1,.52/.14):
                noise=np.random.default_rng(777+m)
                for k in range(4):
                    P[k]*=amp
                    y=traces(x,k)+noise.uniform(-.005,.005,(n,len(t),m))
                    P[k]/=amp
                    C=[check(y,r) for r in (1,2)]
                    assert k or not np.any(C)
                    print("LIQ trip",m,p,round(amp*.14,2),k,C)
