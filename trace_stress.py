import os
assert os.getenv('GITHUB_ACTIONS')=='true'
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from scipy.optimize import linprog
# Difference of two normalized fields; error limit is on trace difference.
n=np.pi*np.arange(1,65)
M=160
N=4096
X=80
cell=-np.diff(np.cos(n[:,None]*np.linspace(0,1,M+1)),axis=1)/n[:,None]
basis=np.sin(n[:,None]*np.arange(1,N)/N)
def coeff(x,t):return 2*np.sin(np.outer(x,n))*np.exp(-np.outer(t,n*n))
def bound(z,T,eps,count=8,d=1):
    ts=np.linspace(.002,T,count)*d;T*=d
    obs=coeff(np.full(count,z),ts)
    obj=coeff(np.arange(1,X)/X,np.full(X-1,T))
    B=obs@cell
    A=np.vstack([B,-B])
    lows=[];ups=[]
    for v in obj:
        sol=linprog(-v@cell,A_ub=A,b_ub=np.full(2*count,eps),bounds=(-1,1),method='highs')
        assert sol.success
        # shrink primal in case of solver tolerance and Fourier tail
        x=np.clip(sol.x,-1,1)
        x*=min(1,eps/(abs(B@x).max()+1e-13))
        lows.append(v@cell@x-1e-12)
        u=-sol.ineqlin.marginals
        y=u[:count]-u[count:]
        r=v-y@obs
        # trapezoidal majorant of abs(linear interpolant) + kernel curvature
        area=np.abs(r@basis).sum()/N+np.dot(abs(r),n*n)/(8*N*N)
        ups.append(area+eps*sum(abs(y))+1e-12*(1+sum(abs(y))))
    return round(float(max(lows)),7),round(float(max(ups)+1/(8*T*X**2)),7)
for h in [.8,1,1.2]:
    for count in [4,8,16]:
        for eps in [.01,.05]:
            print("LIQ robustness",h,count,eps,[bound(z,.05,eps,count,h) for z in [.5,1/3,.4]])
