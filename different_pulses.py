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

# Different initial-value family; random piecewise-constant initial data and
# sudden top-hat increments. Neumann expansion at strictly positive sample ages.
r=np.random.default_rng(8817)
n=180
L=r.uniform(7,15,n)
J=np.arange(1,601)
lam=(np.pi*J[None,:]/L[:,None])**2
edges=np.linspace(0,1,17)
B=2*np.diff(np.sin(np.pi*edges[:,None]*J),axis=0)/(np.pi*J)
initial=r.uniform(.03,.89,(n,16))
width=r.uniform(.02,.1,n)
left=r.uniform(.05,.85,n)
S=2*(np.sin(np.pi*(left+width)[:,None]*J)-np.sin(np.pi*left[:,None]*J))/(np.pi*J)
rates=r.uniform(.045,.09,(n,20))
clock=np.c_[np.zeros(n),np.cumsum(.5*rates,axis=1)]
# jumps midway after 3,4 or 5, never exactly at an observation time
idx=r.choice([6,8,10],size=n)
birth=clock[np.arange(n),idx]+.25*rates[np.arange(n),idx]
for m in (9,12,18,27):
    V=np.cos((np.arange(m)+.5)[:,None]*np.pi*J/m)
    noise=r.uniform(-.005,.005,(n,201,m))
    for amp in [0,.04,.14]:
        y=noise.copy()
        for i in times:
            A=clock[:,i//10]
            dur=A-birth
            y[:,i]+=initial.mean(1)[:,None]+((initial@B)*np.exp(-lam*A[:,None]))@V.T
            y[:,i]+=amp*(dur[:,None]>0)*(width[:,None]+(S*np.exp(-lam*np.maximum(dur[:,None],0)))@V.T)
        counts=space(y,L)
        print('LIQ blind',m,amp,check(y,2),counts)
        if amp==0:assert counts[0]==0 and counts[3]==0
