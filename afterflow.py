import os
assert os.getenv('GITHUB_ACTIONS')=='true'
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
def end(x):return -np.expm1(-x)/x
def exact(x,b,g,e):
    if end(x)<=b:return 1-end(x),0.,end(x),1.
    t=-np.log1p(-x*b)/x
    w=x+g; a=1/w; h=1-t
    P=lambda z:a+(b-a)*np.exp(-w*z)
    I=lambda z:a*z-(b-a)*np.expm1(-w*z)/w
    E=lambda z:g*I(z)-e*z
    lo,hi=0.,h
    if g*max(b,P(h))<=e:hi=0.
    elif g*min(b,P(h))<e:
        cross=-np.log((e/g-a)/(b-a))/w
        if b<a:lo=cross
        else:hi=cross
    assert abs(t-b+w*I(h)+P(h)-1)<1e-9
    return t-b+x*I(h),E(hi)-E(lo),P(h),t
def ode(x,b,g,e):
    def step(t,y,G):
        return [1-(x+G)*y[0],x*y[0],max(0,G*y[0]-e)]
    def hit(t,y,G):return y[0]-b
    hit.terminal=True
    opts=dict(rtol=1e-10,atol=1e-12,max_step=.02)
    s=solve_ivp(step,[0,1],[0]*3,args=(0,),events=hit,**opts)
    t=s.t[-1]
    if t<1:s=solve_ivp(step,[t,1],s.y[:,-1],args=(g,),**opts)
    return np.r_[s.y[[1,2,0],-1],t]

from scipy.integrate import quad
def mass(A,z,b,g,thresholds):
    x=A+z
    t=1 if end(x)<=b else -np.log1p(-x*b)/x
    G=g if t<1 else 0
    w=x+G
    p=lambda u:-np.expm1(-x*u)/x if u<=t else 1/w+(b-1/w)*np.exp(-w*(u-t))
    pre=[];post=[]
    for q,h,e in zip([A,z,G],[0,0,t],thresholds):
        pre.append(quad(lambda u:max(q*p(u)-e,0),h,1,points=[t],epsabs=1e-9)[0])
        v=q*p(1)
        val=0 if v<=e else (v-e-(e*np.log(v/e) if e else 0))/w
        check=quad(lambda u:max(v*np.exp(-u)-e,0),0,50,points=[np.log(v/e)] if 0<e<v else [],epsabs=1e-10)[0]/w
        assert abs(val-check)<1e-8
        post.append(val)
    return np.array(pre),np.array(post)
for z in [0,.2,.6,1,1.5]:
    for e in [(0,0,0),(0,0,.5),(.05,.05,.5),(.2,.2,.5)]:
        a,b=mass(.6,z,.55,2,e);h,j=mass(3,z,.55,2,e)
        if not any(e):assert abs(sum(a+b)-1)<1e-7 and abs(sum(h+j)-1)<1e-7
        m,n=a+b,h+j
        delta=n-m
        crit=(sum(delta[:2])/m[2]) if m[2]>0 else np.nan
        edge=-delta[0]/delta[1] if delta[1]!=0 and z>=1 else np.nan
        print('LIQ total',z,e,m.round(5).tolist(),n.round(5).tolist(),round(crit,5),round(edge,5))
