from delay_set import *
from scipy.optimize import linprog
from contextlib import nullcontext as threadpool_limits
U=np.sqrt(S)
def calc(plan):
    idx=plans[plan][0];v=y2[idx];m=len(idx)
    def mat(lr,lt):
        w,B=np.linalg.eigh(generator(np.exp(lr))*U[:,None]/U)
        t=np.exp(lt)[:,None,None]
        L=B[None,idx,:]/U[None,idx,None]
        return ((L*np.exp(t*w))@B.T)*U,((L*(np.expm1(w*t)/w))@B.T)*U
    def lp(V,Q):
        R=np.c_[V,Q];e=np.ones((n,1))
        A=np.vstack([np.c_[R,np.zeros(m)],np.c_[-R,np.zeros(m)],np.c_[0*I,I,-e],np.c_[0*I,-I,-e]])
        sol=linprog(np.r_[np.zeros(2*n),1],A_ub=A,b_ub=np.r_[v+.000999,-v+.000999,np.zeros(2*n)],bounds=[(0,c) for c in tau]+[(None,None)]*n+[(0,None)])
        if not sol.success:return None
        assert max(abs(R@sol.x[:-1]-v))<.001
        d=sol.ineqlin.marginals[:m]-sol.ineqlin.marginals[m:2*m]
        return sol.fun,d/np.linalg.norm(d)
    cand=[]
    for lr in np.linspace(-np.log(100),0,13):
        ts=np.log([.06,.10,.14,.18,.21,.23,.24])
        for V,Q in zip(*mat(lr,ts)):
            ans=lp(V,Q)
            if ans is not None:cand.append(ans)
    W=np.vstack([np.eye(m),np.unique(np.round(np.array([c[1] for c in cand]),3),axis=0)])
    best=min(c[0] for c in cand)
    print('LIQ witness',plan,best,len(W))
    norms=np.linalg.norm(W/U[idx],axis=1)
    target=W@v-.001*np.abs(W).sum(1)
    for F in [1.]:
        if F>=best:continue
        R=np.array([[0,0]])
        for level in range(1,13):
            R=np.vstack([2*R+[j,k] for j in range(2) for k in range(2)])
            if len(R)>40000:break
            a=np.log(10)/2**level;b=np.log(2)/2**level
            save=[]
            for j in np.unique(R[:,0]):
                rows=R[R[:,0]==j]
                lt=np.log(.06)+b*(2*rows[:,1]+1)
                X,Y=mat(-np.log(100)+a*(2*j+1),lt)
                E=np.linalg.norm(U*tau)*(np.sinh(a/2)+b/np.e)+F*np.linalg.norm(U)*np.exp(lt)*(np.sinh(a/2)+np.expm1(b))
                # support over the full pressure and source boxes, plus operator deviation
                cap=np.maximum(W@X,0)@tau+F*np.abs(W@Y).sum(2)+E[:,None]*norms
                keep=[]
                for i,row in enumerate(rows):
                    if np.all(cap[i]+1e-8>=target):
                        keep.append(row);continue
                    L=target-(np.maximum(W@X[i],0)@tau+E[i]*norms)
                    if np.any(L>F*(np.abs(W)@Y[i]).sum(1)+1e-8):continue
                    # Time varying source. L1 norm of signed adjoint row decreases with lag.
                    k=int(np.argmax(target-cap[i]))
                    K=64
                    Z,_=mat(-np.log(100)+a*(2*j+1),lt[i]+np.log(np.arange(1,K)/K))
                    upper=(np.abs(W[k]).sum()+np.abs(W[k]@Z).sum())*np.exp(lt[i])/K
                    if L[k]<=F*upper+1e-8:keep.append(row)
                save.append(np.array(keep,dtype=int).reshape(-1,2))
            R=np.vstack(save)
            if not len(R):break
        print('LIQ dual',plan,F,level,len(R))
with threadpool_limits():
    for plan in ['6','4']:calc(plan)

