from hold_channels import frames,np
def test(train,Y,tag):
    D=np.vstack(train);mu=D.mean(0);sd=D.std(0)
    def F(A,k):
        x=np.delete((A-mu)/sd,k,1)
        v=np.pad(x,((10,0),(0,0)),mode='edge').cumsum(0)
        return np.c_[x,(v[10:]-v[:-10])/10-x]
    for frac in (0,.1,.25):
        m=int(len(Y)*frac)
        M=[];E=[]
        for i in range(D.shape[1]):
            X=np.vstack([F(a,i) for a in train]);z=F(Y,i)
            b=np.linalg.solve(X.T@X+len(X)*.001*np.eye(X.shape[1]),X.T@((D[:,i]-mu[i])/sd[i]))
            y=(Y[:,i]-mu[i])/sd[i]
            pred=z@b
            out=[pred,np.clip(pred,-2,2),pred/np.maximum(1,abs(z[:,:Y.shape[1]-1]).max(1)/3)]
            if m:
                u=z[:m];a=y[:m]
                # use calibration segment only, adapt including intercept
                phi=np.c_[z,np.ones(len(z))]
                mat=phi[:m].T@phi[:m]
                rhs=phi[:m].T@a
                p=np.r_[b,0.]
                out.extend([np.full(len(z),a.mean()),np.full(len(z),a[-1])])
                for prior in (0*p,p):
                    out.append(phi@np.linalg.solve(mat+m*.01*np.eye(len(p)),rhs+m*.01*prior))
            error=np.array(out)[:,m:]-y[m:]
            M.append(np.sqrt(np.mean(error**2,axis=1)/np.mean(y[m:]**2)))
            E.append(np.max(abs(error),axis=1)/np.ptp(y[m:]))
        V=np.array(M)
        print("LIQ shift",tag,frac,"median",np.median(V,0).round(3).tolist(),"worse",(V>1).sum(0).tolist(),"worst",V.max(0).round(3).tolist(),"peak",np.median(E,0).round(3).tolist())
D=list(frames())
for t in [3,4]:test(D[1:3],D[t],t)
for t in range(1,5):test([D[j] for j in range(1,5) if j!=t],D[t],t+10)
