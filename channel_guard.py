from hold_channels import frames,np
def audit(train,Y,label):
    D=np.vstack(train);mu=D.mean(0);sd=D.std(0)
    def F(A,k):
        x=np.delete((A-mu)/sd,k,1)
        v=np.pad(x,((10,0),(0,0)),mode='edge').cumsum(0)
        return np.c_[x,(v[10:]-v[:-10])/10-x]
    out=[]
    for i in range(D.shape[1]):
        X=np.vstack([F(a,i) for a in train]);z=F(Y,i)
        b=np.linalg.solve(X.T@X+len(X)*.001*np.eye(X.shape[1]),X.T@((D[:,i]-mu[i])/sd[i]))
        # Relative to the constant training-mean prediction
        y=(Y[:,i]-mu[i])/sd[i]
        err=z@b-y
        keep=((z>=X.min(0))&(z<=X.max(0))).all(1)
        def loss(ok):
            return (err[ok]@err[ok])/(y[ok]@y[ok]) if ok.any() else np.nan
        out.append([keep.mean(),np.sqrt(loss(np.ones(len(z),bool))),np.sqrt(loss(keep)),np.sqrt(loss(~keep)),np.sqrt(((err[keep]@err[keep])+(y[~keep]@y[~keep]))/(y@y))])
    A=np.array(out)
    print("LIQ gate",label,"med",np.nanmedian(A,axis=0).round(4).tolist(),"bad",np.sum(A[:,[1,2,4]]>1,axis=0).tolist(),"count",(np.isfinite(A[:,2])).sum(),"retained",A[:,0].round(3).tolist(),"hybrid",A[:,4].round(3).tolist())
D=list(frames());x=D[0];i=len(x)//2
audit([x[:i]],x[i:],"sand")
for t in [3,4]:audit(D[1:3],D[t],t)
for t in range(1,5):audit([D[j] for j in range(1,5) if j!=t],D[t],t+10)
