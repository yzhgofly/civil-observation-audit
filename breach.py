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
rng=np.random.default_rng(84)
err=[]
for _ in range(360):
    z=(10**rng.uniform(-2,1),rng.uniform(.05,1.1),10**rng.uniform(-1,1.5),rng.uniform(0,2))
    err.append(max(abs(exact(*z)-ode(*z))))
print('LIQ ODE',len(err),max(err))
assert max(err)<1e-6
for b in [.3,.5,.7,.9]:
    print('LIQ boundary',b,brentq(lambda x:end(x)-b,1e-6,100))
b=.55
for g in [.5,2,6,20]:
    for e in [0,.5,1.5]:
        ref=exact(3,b,g,e)[0]
        d,f,p,t=exact(.6,b,g,e)
        print('LIQ pair',g,e,np.round([t,ref,d,f,(ref-d)/f if f>0 else np.inf,d+f,d+3*f],5).tolist())
# time pattern stress: equal total source, different pulse gaps
for gap in [0,.2,.5]:
    y=0;peak=0
    for dt,J in [(.25,2),(gap,0),(.25,2),(.5-gap,0)]:
        y=y*np.exp(-2*dt)+J/2*(-np.expm1(-2*dt))
        peak=max(peak,y)
    print('LIQ pulse',gap,peak)
