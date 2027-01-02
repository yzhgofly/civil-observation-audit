import os,itertools
assert os.getenv('GITHUB_ACTIONS')=='true'
import numpy as np
from scipy.optimize import linprog
p=np.pi/2
modes=np.array([1.,3.])
u,v=.93,.94
mu=(v**10-u**10)/(v+v**9-u-u**9)
def moment(r):
    q=(r-mu)/(r-r**9)
    amp=np.array([1-q,q])*p*modes/(1-r**(modes**2))
    return amp,np.array([np.dot([1-q,q],[r**i,r**(9*i)]) for i in range(4)])
a,x=moment(u);b,y=moment(v)
print('LIQ alias',mu,a[1]/a[0],b[1]/b[0],np.max(abs(x[:3]-y[:3])),abs(x[3]-y[3]),(a[0]-a[1])/(b[0]-b[1]))
assert max(a[1]/a[0],b[1]/b[0])<1/9 and min(a[1],b[1])>0 and np.max(abs(x[:3]-y[:3]))<1e-12
rates=[.5,1.,2.,4.]
def rows(t,k,d,extra):
    z=k*modes**2
    W=-np.diff(np.exp(-np.outer(np.array(t)+d,z)),axis=0)/(p*modes)
    if 'C' in extra:W=np.vstack((W,-np.expm1(-d*z)/(p*modes)))
    if 'P' in extra:W=np.vstack((W,np.array([1.,-1.])*np.exp(-d*z)))
    return W
def solve(t,extra='',eps=.001,lags=(0,.1,.3),signed=False):
    cases=[rows(t,k,d,extra) for k in rates for d in lags]
    best=-1;witness=None
    for f,g in itertools.combinations_with_replacement(cases,2):
        H=np.column_stack([f,-g])
        A=np.vstack([H,-H,[-1,9,0,0],[0,0,-1,9],[-1,-9,0,0],[0,0,-1,-9]])
        R=np.r_[np.full(2*len(H),2*eps),np.zeros(4)]
        for sign in [1,-1]:
            sol=linprog(sign*np.array([-1,1,1,-1]),A_ub=A,b_ub=R,bounds=[(.6,1.4),(-.2 if signed else 0,.2)]*2,method='highs')
            if sol.status==2:continue
            assert sol.success and (A@sol.x-R).max()<1e-6
            if -sol.fun>best:best=-sol.fun;witness=sol.x
    assert best>=0
    return round(best,6)
def plan(n,r):
    s=np.cumsum(r**np.arange(n,dtype=float))
    return np.r_[0,s/s[-1]]
for e in ['','C','P','CP']:
    for n in [2,3,4,6]:
        print('LIQ design',e or 'plain',n,[solve(plan(n,r),e) for r in [.5,1,2,4]])
    print('LIQ known',e or 'plain',[solve(plan(4,r),e,lags=(0,)) for r in [.5,1,2,4]])
    for eps in [.0001,.005]:
        print('LIQ noise',e or 'plain',eps,[solve(plan(4,r),e,eps) for r in [1,2,4]])
    print('LIQ signed',e or 'plain',[solve(plan(4,r),e,signed=True) for r in [1,2,4]])
