import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
from three_times import *
def space(y,length,eps=.005):
    n,_,m=y.shape
    U=np.cos(np.pi*(np.arange(m)[:,None]+.5)*np.arange(m)/m)*np.sqrt(2/m)
    U[:,0]/=np.sqrt(2)
    lam=(np.pi*np.arange(m)[None,:]/length[:,None])**2
    win=np.zeros((n,17),bool)
    for i,k in combinations(times,2):
        if i<60:continue
        x=y[:,i];z=y[:,k]-eps
        c=x@U
        a=.045*t[i]*(np.pi/length)**2
        tail=4*H*np.exp(-a*m*m)/(-np.expm1(-a*(2*m+1)))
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
        residual=z[:,None,:]-pred-err-curv[:,None,:]-tail[:,None,None]-pad[:,None,None]
        # nodes survive if not excluded in any sensor for same pair
        # ensure same sensor violates both endpoints of each subinterval
        fail=(np.minimum(residual[:,1:],residual[:,:-1]).max(2)>1e-9).all(1)
        win[:,0]|=fail
    return win[:,0]
if __name__=='__main__':
    import conditional_tail as data
    for seed in [71248,87651]:
        if seed!=71248:
            
            # Independent test with new profiles, pulse locations and errors
            rng=np.random.default_rng(87651)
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
        for m in (9,18,27):
            noise=np.random.default_rng(777+m+seed-71248)
            x=design(m,1)
            for k in range(4):
                y=traces(x,k)+noise.uniform(-.005,.005,(n,len(t),m))
                s=space(y,R[:,-1])
                c=check(y,2)
                print('LIQ spatial',seed,m,k,c,int(s.sum()))
                assert k or not s.any()
