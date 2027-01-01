from local_flux import *
from scipy.optimize import linprog
def prepare(bands,faces,points):
    keep=np.delete(np.arange(3*M),np.concatenate(bands))
    s=np.searchsorted(keep,faces+[0,1,0,1])
    m=len(points);n=len(keep);a=.09/dx**2
    d=np.where(np.diff(keep)==1,a,0.)
    diag=np.full(n,-2*a);diag[[0,-1]]=-a
    v,V=eigh_tridiagonal(diag,d);dt=.125
    T=(V*np.exp(v*dt))@V.T
    C=a*(V[s]*(np.expm1(v*dt)/v))@V.T
    R=H/2*np.maximum(0,C)
    assert abs(T.sum(0)+C.sum(0)-1).max()<1e-8
    P=H*a*a*(V[s]*((np.expm1(v*dt)-v*dt)/v**2))@V[s].T
    # each stable component only couples to at most two faces
    inds=[np.where(u>1e-10)[0] for u in R]
    r=sum(map(len,inds))+1
    length=np.array(list(map(len,bands)))
    X=np.zeros((n,n+2+2*m+8*r));X[:,:n]=np.eye(n)*H/2
    Z=np.zeros((2,X.shape[1]));Z[:,n:n+2]=np.diag(length*H/2)
    Z0=Z.copy()
    S=np.searchsorted(keep,points)
    assert np.array_equal(keep[S],points)
    A=[];Mats=[];qs=[]
    for j in range(9):
        y=X[S].copy();y[:,n+2:n+2+m]=.002*np.eye(m)
        y[:,n+2+m:n+2+2*m]=.003*np.eye(m)*j/8
        A.append(y)
        if j==8:break
        q=C@X
        X=T@X
        cursor=n+2+2*m+j*r
        for l,ii in enumerate(inds):
            cols=cursor+np.arange(len(ii));cursor+=len(ii)
            X[ii,cols]=R[l,ii]
            q[l,cols]=-R[l,ii]
        q[1,cursor]=abs(P[1,2])+1e-8
        q[2,cursor]=-q[1,cursor]
        Z=Z+q.reshape(2,2,-1).sum(1)
        Mats.append(Z/length[:,None]);qs.append(q*dx)
    return np.stack(A),np.vstack(Mats),sum(qs),(Z-Z0)/length[:,None]
def rejects(X,y,b):
    small=abs(X).max(0)<1e-7
    b=b+abs(X[:,small]).sum(1)
    D=X[:,~small]
    U=np.c_[np.vstack([D,-D]),-np.ones(2*len(y))]
    res=linprog(np.r_[np.zeros(D.shape[1]),1],A_ub=U,b_ub=np.r_[b+y,b-y],bounds=[(-1,1)]*D.shape[1]+[(0,None)],method='highs')
    if not res.success:
        print("LIQ uncertain")
        return False
    u,v=np.split(res.ineqlin.marginals,2)
    c=u-v;c/=max(1,abs(c).sum())
    return c@y-abs(c@D).sum()-abs(c)@b>1e-8
def run(seed,n,focus):
    rng=np.random.default_rng(seed+20)
    counts=np.zeros((2,2,7),int)
    totals=np.zeros(2,int)
    for trial,(k,f,b,faces,h,q,V,noise,near,S) in enumerate(generator(seed,n,focus)):
        totals[int(near)]+=1
        length=dx*np.array(list(map(len,b)))
        z=layout(k,12)
        extra=faces+[0,1,0,1]
        pts=np.r_[3*z+1,extra]
        X,Z,Q,D=prepare(b,faces,pts)
        qobs=q.sum(0)+rng.uniform(-.0005,.0005,(4,1))
        dob=(V[-1]-V[0])/length[:,None]+rng.uniform(-.005,.005,(2,1))
        r=np.random.default_rng(seed+trial)
        err=np.c_[noise[:,z],r.uniform(-.002,.002,4)+np.arange(9)[:,None]/8*r.uniform(-.003,.003,4)+r.uniform(-.001,.001,(9,4))]
        for j in range(2):
            y=h[:,pts,j]+err-H/2
            obs=[(X[:,:12].reshape(108,-1),y[:,:12].ravel(),.001),(Z,np.zeros(16),H/2),(X[:,12:].reshape(36,-1),y[:,12:].ravel(),.001),(Q,qobs[:,j],.0005),(D,dob[:,j],.005)]
            flags=[]
            for choice in [[0],[0,1],[0,1,2],[0,1,3],[0,1,4],[0,1,3,4],[0,1,2,3,4]]:
                W,Y,E=zip(*(obs[t] for t in choice))
                flags.append(rejects(np.vstack(W),np.concatenate(Y),np.concatenate([np.full(len(t),e) for t,e in zip(Y,E)])))
            if not j:assert not any(flags)
            counts[int(near),j]+=flags
    print('LIQ paired',seed,totals.tolist(),counts.tolist())
if __name__=='__main__':run(76462,36,False)
