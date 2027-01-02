from guard_train import run,groups,np
from transfer_guard import prepare
def model(X,cal,j,phase):
    z=np.arange(5)
    y,b,a=prepare(cal,z,j)
    r=y-b
    d=r[...,j-1:j]
    w=(r*d).sum((0,1,2))/max(1e-12,(d*d).sum())
    E=abs(r-d*w).max((0,2) if phase else (0,1,2))+.05*(3+2*abs(w))
    if phase:E=E[:,None,:]
    Y,B,A=prepare(X,z,j)
    D=(Y-B)[...,j-1:j]
    pred=D*w
    H=abs(pred)
    q=H-E
    R=np.maximum(abs(D)-.05,0)
    on=R>.05
    sel=np.arange(3)==j-1
    # intervals for actual residuals relative to fixed measured endpoint interpolant
    low=np.where(sel,D-.05,pred-E)
    high=np.where(sel,D+.05,pred+E)
    floor=np.maximum(0,np.maximum(low,-high)).max(-1,keepdims=True)
    c=np.clip(q+np.maximum(abs(q),floor),0,H)
    safe=np.where(sel,np.sign(D)*np.minimum(abs(D),2*R),c*np.sign(pred))
    full=np.where(sel,np.sign(D)*np.minimum(abs(D),2*R),pred)
    # signed difference of maxima upper bound per block
    def upper(u):
        L=-low-np.maximum(abs(low),floor)+u
        U=high-np.maximum(abs(high),floor)-u
        return np.maximum(L,U).max(-1)
    a0=upper(safe);a1=upper(full)
    assert a0.max()<1e-7
    Rw=floor[...,0].mean(1)
    # For every lambda, compare to lambda * old window + (1-lambda) * global floor.
    alpha=np.zeros(3)
    for lam in np.linspace(0,1,101):
        def cert(u):
            L=u-low-lam*np.maximum(abs(low),floor)
            U=high-u-lam*np.maximum(abs(high),floor)
            return np.maximum(L,U).max(-1).mean(1)-(1-lam)*Rw.max()
        p=cert(safe);q1=cert(full)
        weight=np.where(q1<=0,1,np.where(p<=0,np.clip(-p/np.maximum(1e-12,q1-p),0,1),0))
        alpha=np.maximum(alpha,weight)
    mix=safe+(full-safe)*alpha[:,None,None]
    def loss(u):return abs(Y-B-u).max(-1)
    valid=((Y-B>=low-1e-9)&(Y-B<=high+1e-9)).all(-1)
    err=np.stack([loss(u) for u in [0,A-B,pred,safe,mix]])
    score=err.mean(-1).max(-1)
    assert not ((err[3]>err[0]+1e-7)&valid).any()
    assert not valid.all() or score[4]<=score[0]+1e-7
    return score,np.array([valid.sum(),(err[3]>err[0]+1e-7).sum(),(err[4]>err[0]+1e-7).sum(),int(score[4]>score[0]+1e-7)])
data=np.stack(list(run([1,2,3,4,5]))).reshape(4,5,3,64,5)
for phase in [False,True]:
    for cross in [False,True]:
        rows=[]
        for i,g in enumerate(groups):
            cal=np.delete(data,i,axis=0)[:,:3].reshape(-1,3,64,5) if cross else data[i,:3]
            for k in [3,4]:
                row,count=model(data[i,k],cal,2,phase)
                rows.append(np.r_[row,count])
                if not cross:print('LIQ phase',phase,g,k+1,row.round(4).tolist(),count.tolist())
        Z=np.array(rows)
        print('LIQ total',phase,cross,Z[:,:5].mean(0).round(4).tolist(),Z[:,5:].sum(0).tolist())
