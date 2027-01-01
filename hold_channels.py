from trial_bundle import book
import numpy as np
def frames():
    for key,v,tag in [('bj459ydwsn',4,'exp'),('mmkvpf84w3',3,'S1')]:
        b=book(key,v,tag)
        for s in b:
            items=list(s.values)
            sel=[i for i,a in enumerate(items[0]) if i and a and 'mean' not in str(a).lower() and a!='GP2-2']
            X=np.array([[r[i] if isinstance(r[i],(float,int)) else np.nan for i in sel] for r in items[1:]],float)
            m=np.isfinite(X).all(1)
            print('LIQ profile',s.title,X.shape,int(m.sum()),[str(items[0][i])[-6:] for i in sel],np.nanstd(X,axis=0).round(4).tolist())
            assert np.mean(m)>.95
            yield X[m]
def predict(D,Y):
    scores=[];metrics=[]
    for k in range(D.shape[1]):
        # Standardize only using training records, including target calibration.
        mu=D.mean(0);sd=D.std(0);assert sd.min()>0
        a=(D-mu)/sd;b=(Y-mu)/sd
        reg=np.delete(a,k,1);z=np.delete(b,k,1)
        errs=[]
        for X in [np.ones((len(Y),1))*0,z.mean(1,keepdims=True)]:
            errs.append(X.ravel()-b[:,k])
        for lag in (0,10):
            # instantaneous or trailing mean features. No hidden signal at inference.
            def features(x):
                if lag==0:return x
                u=np.pad(x,((lag,0),(0,0)),mode='edge')
                avg=np.cumsum(u,0)
                return np.c_[x,(avg[lag:]-avg[:-lag])/lag-x]
            x=features(reg);test=features(z)
            coef=np.linalg.solve(x.T@x+len(x)*.001*np.eye(x.shape[1]),x.T@a[:,k])
            errs.append(test@coef-b[:,k])
        e=np.array(errs)
        scores.append(np.sqrt((e**2).mean(1))/np.sqrt((b[:,k]**2).mean()))
        metrics.append(np.max(abs(e),axis=1)/np.ptp(b[:,k]))
    print('LIQ relative RMSE',np.round(scores,3).tolist())
    print('LIQ medians',np.round(np.median(scores,0),3).tolist(),np.round(np.median(metrics,0),3).tolist())
if __name__=='__main__':
    data=list(frames())
    assert len(data)==5
    x=data[0];i=len(x)//2
    predict(x[:i],x[i:])
    for y in data[3:]:predict(np.vstack(data[1:3]),y)
