import os
assert os.getenv('GITHUB_ACTIONS')=='true'
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq,least_squares
C=.01; S=.00002; A=C-S; n0=.38; beta=(1-n0)*S
def L(n):return 3/n+2/(1-n)
def K(n):return (n/n0)**3*((1-n0)/(1-n))**2
def F(t,r):return 2-np.exp(-r*t)
def J(t,r):return r*np.exp(-r*t)/F(t,r)
t=np.linspace(0,1,1001)
def run(h0,r=.5,G=0,d=1):
    def rhs(x,y):
        u,p,h,c=y
        n=n0-(1-n0)*(c-A*(h-h0))
        q=.01*F(x,r)*K(n)*(h-p)
        a=.05*(p-u)
        z=G*np.exp(-d*x)*(1-h)
        return [a,q-a,z-2*q,C*z]
    u,p,h,c=solve_ivp(rhs,[0,1],[.1,.4,h0,0],t_eval=t,method='DOP853',rtol=1e-12,atol=1e-14).y
    n=n0-(1-n0)*(c-A*(h-h0))
    return u,p,h,.01*F(t,r)*K(n)*(h-p),n
u,p,h,q,n=run(.7)
g=h-p
D=np.array([brentq(lambda z:.01*F(x,.2)*K(v-beta*z)*(b+z)-f,-1e-10,.2,xtol=1e-15) for x,v,b,f in zip(t,n,g,q)])
dn=(1-n0)*A*(-2*q)
dp=q-.05*(p-u)
dD=(J(t,.5)-J(t,.2)+(L(n)-L(n-beta*D))*dn+(-2*q-dp)*(1/g-1/(g+D)))/(1/(g+D)-beta*L(n-beta*D))
print('LIQ twin Dmax dDmin stressmin plasticworkmin strainmax foldmax fluxerr derivativeerr',*[float(a) for a in [D.max(),dD.min(),min(1-h-D),min((1-h-D)*C*dD),S*D.max(),max(beta*L(n-beta*D)*(g+D)),max(abs(.01*F(t,.2)*K(n-beta*D)*(g+D)-q)),max(abs(np.gradient(D,t,edge_order=2)-dD))]])
G,d=least_squares(lambda a:(run(.7,.2,*a)[1]-p)[::10]*1e5,[.3,1.],bounds=(0,10)).x
print('LIQ fit',G,d)
for z in [.7,.45,.55,.65,.75,.85,.95]:
    a=run(z);b=run(z,.2,G,d);w=run(z,.2)
    print('LIQ test h0,errors u,p,h,q,n,p_control,minstress',z,np.round([max(abs(v-r)) for v,r in zip(a,b)]+[max(abs(w[1]-a[1])),min(1-b[2])],9).tolist())
