from delay_set import *
from scipy.optimize import linprog
import math
U=np.sqrt(S)
def cover(plan,Y,F,top):
    idx=plans[plan][0];v=Y[idx]
    cnt=0;open_count=0
    # r and t represented on a logarithmic scale
    stack=[(-np.log(10),np.log(.12),np.log(10),np.log(2),0)]
    while stack:
        lr,lt,a,b,level=stack.pop()
        t=np.exp(lt);r=np.exp(lr)
        w,B=np.linalg.eigh(generator(r)*U[:,None]/U)
        V=(B[idx]*np.exp(w*t))@B.T*U/U[idx,None]
        Q=(B[idx]*(np.expm1(w*t)/w))@B.T*U/U[idx,None]
        cnt+=1
        delta=np.sinh(a/2)+b/np.e
        E=(np.linalg.norm(U*tau)*delta+F*np.linalg.norm(U)*(t*np.sinh(a/2)+t*np.expm1(b)))/U[idx]
        if np.any(v-.001>V@tau+F*Q.sum(1)+E):continue
        R=np.c_[V,Q]
        def solve(e):
            opt=linprog(np.zeros(2*n),A_ub=np.vstack([R,-R]),b_ub=np.r_[v+.001+e,-v+.001+e],bounds=[(0,c) for c in tau]+[(-F,F)]*n)
            assert opt.status in [0,2]
            return opt
        if not solve(E+1e-8).success:continue
        if level>=2:
            sol=solve(-1e-6)
            if sol.success:
                h0,f=np.split(sol.x,2)
                P0,Q0=model(r,t)
                miss=np.max(abs((P0@h0+Q0@f)[idx]-v))
                assert miss<=.001 and max(h0-tau)<1e-7 and max(abs(f))<=F+1e-7
                return ['possible',cnt,round(r,6),round(t,6),round(miss,8)]
        if level>=top:open_count+=1;continue
        if cnt>16000:return ['unresolved',cnt,len(stack)]
        for i in [-1,1]:
            for j in [-1,1]:stack.append((lr+i*a/2,lt+j*b/2,a/2,b/2,level+1))
    return ['unresolved' if open_count else 'excluded',cnt,open_count]
for plan in ['4','6']:
    for F in [1.,1.5,.85,1.15]:
        print('LIQ cover',plan,F,cover(plan,y2,F,13))
