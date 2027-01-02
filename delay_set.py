import os
assert os.getenv('GITHUB_ACTIONS')=='true'
import numpy as np
from scipy.linalg import expm
from scipy.optimize import milp,LinearConstraint,Bounds
n=32;p=np.pi/2;x=(np.arange(n)+.5)/n
s=np.sin(p*x)
h=s+.1*np.sin(3*p*x)+.06*np.sin(5*p*x)
tau=.18+.75*x
S=np.where(x<.25,1.5,1.)
G=np.diff(np.eye(n),axis=0)
I=np.eye(n)
def generator(r):
    K=np.where(x<.25,r,1.)/p**2
    L=-(G.T@(G*(2/(1/K[1:]+1/K[:-1]))[:,None]))
    L[0,0]-=2*K[0]
    return L*n*n/S[:,None]
def model(r,t):
    L=generator(r);P=expm(L*t)
    return P,np.linalg.solve(L,P-I)
P0,Q0=model(.1,.12)
src=((x>.42)&(x<.72)).astype(float)
y=P0@h+Q0@src
y2=y-Q0@((x>.74)&(x<.92)).astype(float)*.7
D=[4,12,20,28]
plans={'4':(D,[]),'6':([2,7,12,18,24,29],[]),'4+2':(D,[8,24]),'4+2m':(D,[12,20]),'4+2s':(D,[3,28])}
def test(P,Q,F,plan,slope,y):
    idx,early=plans[plan]
    # time-constant source per cell in [-F,F]
    V=np.vstack([np.c_[P[idx],Q[idx]],np.c_[I[early],np.zeros((len(early),n))]])
    v=np.r_[y[idx],h[early]]
    A=np.vstack([V,-V]);B=np.r_[v+.001,-v+.001]
    if slope:
        A=np.vstack([A,np.c_[G,G*0],np.c_[-G,G*0]])
        B=np.r_[B,np.full(2*n-2,2.6/n)]
    # Only minimum: z=0 requires h<=tau. At equality count conservatively as 0
    C=np.vstack([np.c_[A,np.zeros((len(A),n))],np.c_[I,0*I,-np.diag(1.2-tau)]])
    rhs=np.r_[B,tau]
    sol=milp(np.r_[np.zeros(2*n),np.ones(n)],integrality=np.r_[np.zeros(2*n),np.ones(n)],bounds=Bounds(np.r_[np.zeros(n),np.full(n,-F),np.zeros(n)],np.r_[np.full(n,1.2),np.full(n,F),np.ones(n)]),constraints=LinearConstraint(C,-np.inf,rhs),options={'time_limit':10,'mip_rel_gap':0.})
    if sol.status==2:return 99
    assert sol.success and np.max(C@sol.x-rhs)<1e-5
    return round(sol.fun)
if __name__=='__main__':
    scenarios=[(r,t,*model(r,t)) for r in [.01,.1,1] for t in [.06,.12,.24]]
    for name,Y in [('plus',y),('mixed',y2)]:
        for slope in [False,True]:
            for plan in plans:
                vals=[test(P,Q,1,plan,slope,Y) for r,t,P,Q in scenarios]
                assert min(vals)<=vals[4]<=sum(h>=tau)
                print('LIQ discrete',name,int(slope),plan,vals[4],min(vals),vals)
    for F in [.5,1,1.5,2]:
        vals=[test(P,Q,F,'4',False,y2) for r,t,P,Q in scenarios]
        print('LIQ source',F,min(vals),vals)
