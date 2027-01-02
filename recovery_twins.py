import os
assert os.environ.get("GITHUB_ACTIONS")=="true"
os.environ['OPENBLAS_NUM_THREADS']='1'
from scipy.integrate import solve_ivp
import numpy as np
def k(t,rate,a):return a*(2-np.exp(-rate*t))
def twins(mode):
    inner=(mode=='inner')
    a=.01 if inner else .005
    h0=[.1,.4,.7 if inner else 1.]
    def rhs(t,y):
        u,p,h,U=y
        F=k(t,.5,a);B=k(t,.2,a)
        L=.05 if inner else F
        l=.05 if inner else B
        return [L*(p-u),F*(h-p)-L*(p-u),-2*F*(h-p),l*(p-U)]
    sol=solve_ivp(rhs,[0,1],h0+[.1],method="DOP853",rtol=1e-12,atol=1e-14,dense_output=True)
    def target(t):
        y=sol.sol(t);u,p,h,U=y
        du,dp,dh,dU=rhs(t,y)
        F=k(t,.5,a);B=k(t,.2,a)
        R=F/B-1
        dr=(a*.5*np.exp(-.5*t)-a*.2*np.exp(-.2*t)*(1+R))/B
        d=h-p if inner else h-2*p+u
        dd=dh-dp if inner else dh-2*dp+du
        w=u-U
        s=dr*d+R*dd-(du-dU)
        return np.array([U,p,h+w+R*d]),s,R*d-w
    def slow(t,y):
        u,p,h=y;B=k(t,.2,a);l=.05 if inner else B
        return [l*(p-u),B*(h-p)-l*(p-u),-2*B*(h-p)+target(t)[1]]
    t=np.linspace(0,1,10001)
    y=solve_ivp(slow,[0,1],h0,t_eval=t,rtol=1e-12,atol=1e-14,method="DOP853").y
    ideal,s,total=target(t)
    err=abs(y-ideal).max()
    assert err<1e-10 and s.min()>0
    u,p,h,U=sol.sol(t)
    diff=abs(k(t,.5,a)*(h-p)-k(t,.2,a)*(y[2]-p)).max()
    print("LIQ monotone",mode,"min-rate,total,err,outer-gap,inner-flow-gap,center-gap",s.min(),total[-1],err,abs(u-U).max(),diff,y[2,-1]-h[-1])
    if inner:assert diff<1e-10
for mode in ['inner','all']:twins(mode)
