from delay_set import *
# Self-adjoint diffusion in storage norm. Matrix difference bound in report.
import math
for N in [128,512,1024]:
    a=math.log(100)/(2*N); b=math.log(4)/(2*N)
    rgrid=np.exp(np.linspace(-math.log(100)+a,-a,N))
    times=np.exp(np.linspace(math.log(.06)+b,math.log(.24)-b,N))
    delta=np.sinh(a/2)+b/np.e
    U=np.sqrt(S);M=1.2*np.linalg.norm(U)
    for plan in ['4','6']:
        idx=plans[plan][0]
        err=M*delta/U[idx]
        worst=np.full((2,4),n+1);sample=worst.copy()
        crit=np.full(2,1e8);best=np.full(2,1e8)
        for r in rgrid:
            w,B=np.linalg.eigh(generator(r)*U[:,None]/U)
            V=((B[idx][None,:,:]*np.exp(times[:,None,None]*w))@B.T)*U[None,None,:]/U[idx][None,:,None]
            assert V.min()>-1e-9
            base=V@tau
            caps=np.cumsum(np.sort(np.maximum(V,0)*(1.2-tau),axis=2)[:,:,::-1],axis=2)
            for i,Y in enumerate([y,y2]):
                raw=Y[idx]-.001-base
                crit[i]=min(crit[i],np.max((raw-err)/(times[:,None]*np.exp(b)),axis=1).min())
                best[i]=min(best[i],np.max(raw/times[:,None],axis=1).min())
                for j,F in enumerate([0,.25,.5,1.]):
                    for arr,R in [(worst,raw-err-F*times[:,None]*np.exp(b)),(sample,raw-F*times[:,None])]:
                        cert=np.where(R>1e-9,1+np.sum(caps<R[:,:,None]-1e-9,axis=2),0)
                        arr[i,j]=min(arr[i,j],cert.max(1).min())
        print('LIQ robust',N,plan,round(delta*M,6),worst.tolist(),sample.tolist(),crit.round(5).tolist(),best.round(5).tolist())
