import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from three_times import *
def space(y,length,eps=.005):
    n,_,m=y.shape
    U=np.cos(np.pi*(np.arange(m)[:,None]+.5)*np.arange(m)/m)*np.sqrt(2/m)
    U[:,0]/=np.sqrt(2)
    lam=(np.pi*np.arange(m)[None,:]/length[:,None])**2
    win=np.zeros((n,4),bool)
    for i,k in combinations(times,2):
        if i<60:continue
        x=y[:,i];z=y[:,k]-eps
        c=x@U
        a=.045*t[i]*(np.pi/length)**2
        # Aliases through 4m; bound all remaining frequencies by Parseval
        h=np.arange(m,4*m)
        f=np.abs((h+m)%(2*m)-m)
        scale=(np.pi/length[:,None])**2
        lo=.045*(t[k]-t[i]); hi=2*lo
        A=scale*h**2; B=scale*f**2
        opt=np.log(A/np.maximum(B,1e-100))/np.maximum(A-B,1e-100)
        d=np.clip(opt,lo,hi)
        envelope=(np.exp(-d*B)-np.exp(-d*A))*np.exp(-a[:,None]*h**2)
        C=np.cos(np.pi*h[:,None]*(np.arange(m)+.5)/m)
        rem=np.exp(-2*a*(4*m)**2)/(-np.expm1(-2*a*(8*m+1)))
        tail=H/np.sqrt(2)*np.sqrt(envelope**2@(C*C)+rem[:,None])
        step=.045*(t[k]-t[i])/16
        # For each observed vector upper-envelope over all clocks via endpoint interpolation
        # curvature bound for fitted DCT series plus maximum observation error.
        fit=np.exp(-lam[:,None,:]*step*np.arange(16,33)[None,:,None])
        pred=(fit*c[:,None,:])@U.T
        curv=((fit[:,0]*abs(c)*lam**2)@abs(U.T))*step**2/8
        # bound weighted sensor noise + linear interpolation of matrix entries
        W=(fit[:,:,:,None]*U.T[None,None,:,:])
        err=eps*np.abs(U@W).sum(3)
        pad=(eps*np.sqrt(m)*np.max(lam**2*fit[:,0],axis=1)*step**2/8)
        residual=z[:,None,:]-pred-err-curv[:,None,:]-tail[:,None,:]-pad[:,None,None]
        # nodes survive if not excluded in any sensor for same pair
        # ensure same sensor violates both endpoints of each subinterval
        fail=(np.minimum(residual[:,1:],residual[:,:-1]).max(2)>1e-9).all(1)
        win[:,0]|=fail
        win[:,1]|=(np.minimum(residual[:,1:],residual[:,:-1]).min(1)>1e-9).any(1)
        pad_max=H*np.sqrt(2)/(4*.045*t[i])*(length/m)**2/8
        win[:,3]|=(z.max(1)>x.max(1)+eps+pad_max+1e-9)
        win[:,2]|=(z.max(1)>x.max(1)+eps+1e-9)
    return win.sum(0).tolist()
if __name__=='__main__':
    import conditional_tail as data
    for seed in [43867,92107]:
        if seed!=71248:
            
            # Independent test with new profiles, pulse locations and errors
            rng=np.random.default_rng(seed)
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
            data.rate,data.F,data.P,data.freq=rate,F,P,freq
        for m in (6,9,12,18,27):
            noise=np.random.default_rng(777+m+seed)
            x=design(m,1)
            for k in range(4):
                y=traces(x,k)+noise.uniform(-.005,.005,(n,len(t),m))
                s=space(y,R[:,-1])
                c=check(y,2)
                print('LIQ spatial',seed,m,k,c,s)
                assert k or not any(s[:2]+s[3:]) # observed maximum alone lacks spatial coverage

from scipy.linalg import eigh_tridiagonal
def run(kind,M):
    r=np.random.default_rng(9152)
    w=6/M
    s=(np.arange(M)+.5)*w
    probes=np.arange(13)*15+7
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
        k=np.full(M-1,.045 if kind=="clock" else .09)
        mask=np.abs(np.abs(s[:-1]+w/2-3)-gap)<.16
        if kind in ['fixed','release']:k[mask]/=100
        a=evolve(k,init,t[:81])
        if kind=='release':k[:]=.09
        if kind=='clock':k*=2
        b=evolve(k,a[-1],t[81:]-4)
        y=np.vstack([a,b])[:,probes]
        if kind=='lateral':
            # exact discrete tensor product, high head outside central rectangle
            y=H-(H-y)*(1-y[:,[6]]/H)
        out.append(y)
    y=np.array(out)
    alarm=np.zeros(len(y),bool)
    for i,k in combinations(times,2):
        q=1+2*(k-i)/i
        alarm|=((y[:,k]-.005)/H>((y[:,i]+.005)/H)**(1/q)+1e-9).any(1)
    print("LIQ null",kind,check(y,2),space(y,np.full(len(y),6.)),int(alarm.sum()))
for M in (195,):
    for kind in ['base','clock','fixed','release','lateral']:run(kind,M)
