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
        windows.append(np.median(x[start:start+size].reshape(64,-1,5),axis=1))
    return np.array(windows)
def scores(X):
    out=[]
    for j in [0,1,2,3]:
        known=[0,4] if j==0 else [0,j,4]
        W=np.array([np.interp([1,2,3],known,row) for row in np.eye(len(known))])
        err=abs(X[...,known]@W-X[...,1:4])
        out.append(err.max(-1).mean(-1).max(-1))
    return np.array(out)
def select(Y,eps=.05):
    # Two wins beyond error plus no detectable loss, using three training events.
    gain=Y[2]-Y
    eligible=[j for j in [1,3] if (gain[j]>4*eps).sum()>=2 and gain[j].min()>=-4*eps]
    return max(eligible,key=lambda j:gain[j].min()) if eligible else 2
def run(ids):
    global files
    files=inventory()
    keys=[g+'_acc_upwp_data_%02d.mat'%i for g in groups for i in ids]
    with ThreadPoolExecutor(3) as pool:
        for k,X in zip(keys,pool.map(get,keys)):
            print('LIQ event',k,scores(X).round(6).tolist(),flush=True)
            yield X
if __name__=='__main__':
    data=np.stack(list(run([1,2,3]))).reshape(4,3,3,64,5)
    for g,x in zip(groups,data):
        Y=scores(x)
        print('LIQ freeze',g,'guard',select(Y),'previous',1+np.argmin(Y[1:,1]),'sensitivity',[select(Y,e) for e in [0,.025,.05,.1,.25]],'gains',(Y[2]-Y[[1,3]]).round(4).tolist())
