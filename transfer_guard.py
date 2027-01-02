import os
assert os.getenv('GITHUB_ACTIONS')=='true'
import numpy as np
def prepare(X,z,j):
    def interp(k):
        W=np.array([np.interp(z[1:-1],z[k],row) for row in np.eye(len(k))])
        return X[...,k]@W
    return X[...,1:-1],interp([0,len(z)-1]),interp([0,j,len(z)-1])
def evaluate(X,z,j,E,eps=.05):
    Y,B,A=prepare(X,z,j)
    d=Y[...,j-1:j]-B[...,j-1:j]
    H=abs(A-B)
    R=np.maximum(abs(d)-eps,0)
    q=H-E
    pt=np.clip(2*q,0,H)
    mx=np.clip(q+np.maximum(R,abs(q)),0,H)
    sel=np.arange(Y.shape[-1])==j-1
    on=R>eps
    def apply(a):
        return B+np.where(on,np.where(sel,d,np.sign(d)*a),0)
    predictions=[B,apply(0),A,apply(pt),apply(mx)]
    err=np.stack([abs(P-Y).max(-1) for P in predictions])
    valid=((abs(A-Y)<=E+1e-9)|sel).all(-1)
    assert not ((err[4]>err[0]+1e-8)&valid).any()
    return err,np.stack([valid,((mx>1e-9)&(~sel)&on).any(-1),err[2]>err[0]+1e-8,err[4]>err[0]+1e-8])
if __name__=='__main__':
    from guard_train import run,groups
    from collections import defaultdict
    counts=defaultdict(list)
    for i,X in enumerate(run([1,2,3,4,5])):
        g=groups[i//5];k=1+i%5
        if k==1:cal=[]
        if k<=3:cal.append(X);continue
        for j in [1,2,3]:
            z=np.arange(5)
            Y,_,A=prepare(np.stack(cal),z,j)
            E=abs(A-Y).max(axis=(0,1,2))+.1
            for factor in [1.,2.]:
                err,mask=evaluate(X,z,j,E*factor)
                score=err.mean(-1).max(-1)
                counts[j,factor].append((score,mask.sum((1,2))))
                if factor==1:print('LIQ check',g,k,j,score.round(4).tolist(),mask.sum((1,2)).tolist())
    for key,data in counts.items():
        scores,masks=map(np.array,zip(*data))
        print('LIQ aggregate',key,scores.mean(0).round(4).tolist(),masks.sum(0).tolist(),(scores>scores[:,0:1]+1e-8).sum(0).tolist())
