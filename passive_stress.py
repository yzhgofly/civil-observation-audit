from three_times import *
from scipy.linalg import eigh_tridiagonal
def run(kind,M):
    r=np.random.default_rng(9152)
    w=6/M
    s=(np.arange(M)+.5)*w
    probes=np.arange(1,10)*M//10
    out=[]
    for i in range(120):
        # random symmetric band, local probe row initially outside loaded band
        d=abs(s-3)
        gap=r.uniform(.35,1.8)
        init=H*(d>gap)
        def evolve(k,u,T):
            a=k/w**2
            val,V=eigh_tridiagonal(-np.r_[a[0],a[1:]+a[:-1],a[-1]],a)
            return (np.exp(T[:,None]*val)*(V.T@u))@V.T
        k=np.full(M-1,.09)
        mask=np.abs(np.abs(s[:-1]+w/2-3)-gap)<.16
        if kind in ['fixed','release']:k[mask]/=100
        a=evolve(k,init,t[:81])
        if kind=='release':k[:]=.09
        if kind=='clock':k*=2
        b=evolve(k,a[-1],t[81:]-4)
        y=np.vstack([a,b])[:,probes]
        if kind=='lateral':
            # exact discrete tensor product, high head outside central rectangle
            y=H-(H-y)*(1-y[:,[4]]/H)
        out.append(y)
    y=np.array(out)
    print('LIQ stress',kind,M,check(y,1),check(y,2),check(y,2,.0001))
for M in (101,201):
    for kind in ['base','clock','fixed','release','lateral']:run(kind,M)
