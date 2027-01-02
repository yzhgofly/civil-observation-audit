from guard_train import run,groups,np
from transfer_guard import prepare
def model(X,cal,j):
    z=np.arange(5)
    y,b,a=prepare(cal,z,j)
    r=y-b
    d=r[...,j-1:j]
    w=(r*d).sum((0,1,2))/max(1e-12,(d*d).sum())
    E=abs(r-d*w).max((0,1,2))+.05*(3+2*abs(w))
    Y,B,A=prepare(X,z,j)
    D=(Y-B)[...,j-1:j]
    pred=D*w
    H=abs(pred)
    q=H-E
    R=np.maximum(abs(D)-.05,0)
    c=np.clip(q+np.maximum(abs(q),R),0,H)
    on=R>.05
    C=B+np.where(on,np.where(np.arange(3)==j-1,D,c*np.sign(pred)),0)
    valid=((abs(Y-B-pred)<=E+1e-9)|(np.arange(3)==j-1)).all(-1)
    errors=np.stack([abs(Y-P).max(-1) for P in [B,A,B+pred,C]])
    assert not ((errors[-1]>errors[0]+1e-8)&valid).any()
    return errors.mean(-1).max(-1),[int(valid.sum()),int((errors[3]>errors[0]+1e-8).sum()),int((errors[2]>errors[0]+1e-8).sum())],w
data=np.stack(list(run([1,2,3,4,5]))).reshape(4,5,3,64,5)
for j in [1,2,3]:
    for cross in [False,True]:
        rows=[]
        for i,g in enumerate(groups):
            cal=np.delete(data,i,axis=0)[:,:3].reshape(-1,3,64,5) if cross else data[i,:3]
            for k in [3,4]:
                row,count,w=model(data[i,k],cal,j)
                rows.append(np.r_[row,count])
                if not cross:print('LIQ signed',g,k+1,j,row.round(4).tolist(),count,w.round(3).tolist())
        Z=np.array(rows)
        print('LIQ total',j,cross,Z[:,:4].mean(0).round(4).tolist(),Z[:,4:].sum(0).tolist(),(Z[:,3]>Z[:,1]+1e-7).sum())
