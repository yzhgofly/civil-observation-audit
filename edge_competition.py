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

def F(x):return (1-end(x))/x
def slope(x):return (2-x-(x+2)*np.exp(-x))/x**3
rng=np.random.default_rng(310)
err=[]
for _ in range(500):
    A,z,d,c=rng.uniform(.1,5,4)
    x=A+z
    fun=lambda u:(u*d+z*c)*F(u+z)
    err.append(abs(d*F(x)+(A*d+z*c)*slope(x)-(fun(A+1e-5)-fun(A-1e-5))/2e-5))
assert max(err)<1e-6
print('LIQ slopes',len(err),max(err))
b=.55
cut=brentq(lambda u:end(u)-b,1e-7,10)
print('LIQ cutoff',cut)
for z in [0,.2,.6,1,1.5]:
    A=.6;H=3;g=2;e=.5
    print('LIQ edge',z,'critical A',max(0,cut-z),'local ratio',np.inf if z==0 else (-F(A+z)/slope(A+z)-A)/z)
    for c in [0,1,4,10]:
        m,f,p,t=exact(A+z,b,g,e)
        u=(A+z*c)*m/(A+z)
        v=(H+z*c)*F(H+z)
        print('LIQ switch',z,c,np.round([t,v,u,f,(v-u)/f if f>0 else np.nan,u+f-v],5).tolist())
# Reversal can occur with no crack; ratios are scenarios, not calibrated values.
for z in [.2,.6,1,1.5]:
    A,H=.6,3
    c=(H*F(H+z)-A*F(A+z))/(z*(F(A+z)-F(H+z)))
    assert abs((H+z*c)*F(H+z)-(A+z*c)*F(A+z))<1e-8
    print('LIQ unbroken pair threshold',z,c)
