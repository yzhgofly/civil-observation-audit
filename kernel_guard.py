import os
assert os.getenv("GITHUB_ACTIONS")=="true"
import numpy as np
from functools import lru_cache
@lru_cache(None)
def dual(x,z):
    # Dirichlet Green kernels. On each interval absolute area is integrated analytically.
    lam=np.unique(np.r_[np.linspace(0,5,501),x/z,(1-x)/(1-z)])
    u=np.unique([0,x,z,1])
    G=lambda a:np.minimum(a,u)*(1-np.maximum(a,u))
    v=G(x)-lam[:,None]*G(z)
    a,b=v[:,:-1],v[:,1:]
    s=abs(a)+abs(b)
    area=(np.where(a*b<0,(a*a+b*b)/np.maximum(s,1e-30),s)*np.diff(u)/2).sum(1)
    noise=lam+abs(x-lam*z)+abs((1-x)-lam*(1-z))
    return lam,area,noise
def audit(X,coord,j,M,eps=.05):
    t=(coord-coord[0])/(coord[-1]-coord[0])
    b=(1-t)*X[:,0:1]+t*X[:,-1:]
    y=X[:,1:-1]-b[:,1:-1]
    d=y[:,j-1:j];z=t[j]
    A=d*np.minimum(t[1:-1]/z,(1-t[1:-1])/(1-z))
    lo=[];hi=[]
    for x in t[1:-1]:
        lam,area,noise=dual(x,z)
        r=M*area+eps*noise
        lo.append((lam*d-r).max(1));hi.append((lam*d+r).min(1))
    lo,hi=np.stack(lo,1),np.stack(hi,1)
    reject=(abs(d[:,0])>M*z*(1-z)/2+2*eps+1e-8)|(lo>hi+1e-8).any(1)
    mid=(lo+hi)/2
    F=np.maximum(0,np.maximum(lo,-hi)).max(1,keepdims=True)
    q=np.where(mid>=0,lo,-hi)
    C=np.sign(mid)*np.minimum(abs(mid),q+np.maximum(abs(q),F))
    sel=np.arange(len(t)-2)==j-1
    local=np.where(sel,np.sign(d)*np.minimum(abs(d),2*np.maximum(abs(d)-eps,0)),0)
    C=np.where(reject[:,None],local,np.where(sel,local,C))
    valid=((y>=lo-1e-7)&(y<=hi+1e-7)).all(1)&~reject
    err=np.stack([abs(y-c).max(1) for c in [0,local,A,C]],axis=1)
    worse=err[:,3]>err[:,0]+1e-7
    assert not (valid&worse).any()
    active=((abs(C)>1e-8)&~sel).any(1)
    return np.c_[err,reject,active,valid,worse,(err[:,2]>err[:,0]+1e-7)]
def show(tag,X,z,j):
    for M in [20,80,320,1280]:
        W=audit(X,z,j,M)
        print('LIQ audit',tag,j,M,len(W),W[:,:4].mean(0).round(4).tolist(),W[:,4:].sum(0).astype(int).tolist())

# Z. Li (2025), CC BY 4.0, doi:10.5281/zenodo.15276315
from fines_schema import inventory,fetch,loadmat,io,np
from continuous_span import ThreadPoolExecutor
import time
groups=['dense_sand','dense_sand_fines','loose_sand','loose_sand_fines']
def get(key):
    for i in range(3):
        try:
            d=loadmat(io.BytesIO(fetch(files[key])))
            break
        except Exception:
            if i==2:raise
            time.sleep(10*(i+1))
    t=d['t'].ravel();a=d['acc_data'][:,0];P=d['u_pwp_data'][:,:5]
    assert np.isfinite(P).all() and np.isfinite(a).all() and np.all(np.diff(t)>0)
    x=P-np.median(P[:500],axis=0)
    dt=np.median(np.diff(t));peak=np.argmax(abs(a-np.median(a)))
    windows=[]
    for cut in [5,25,65]:
        start=peak+round(cut/dt)
        size=64*round(.25/dt)
        assert start+size<=len(t)
        windows.append(x[start:start+size].mean(axis=0))
    return np.array(windows)

def run(ids):
    global files
    files=inventory()
    keys=[g+'_acc_upwp_data_%02d.mat'%i for g in groups for i in ids]
    with ThreadPoolExecutor(3) as pool:
        for k,X in zip(keys,pool.map(get,keys)):
            pass
            yield X
if __name__=='__main__':
    Z=np.stack(list(run([4,5]))).reshape(4,6,5)
    for j in [1,2,3]:
        show('all',Z.reshape(-1,5),np.arange(5),j)
    for name,X in zip(groups,Z):show(name,X,np.arange(5),2)
