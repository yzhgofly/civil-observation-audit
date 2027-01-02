from fines_schema import inventory,fetch,loadmat,io,np
from continuous_span import envelope,ThreadPoolExecutor
import time
def study(k):
    for i in range(2):
        try:
            d=loadmat(io.BytesIO(fetch(files[k])))
            break
        except Exception as e:
            if i:raise
            time.sleep(8)
    t=d['t'].ravel();a=d['acc_data'][:,0];P=d['u_pwp_data']
    assert np.isfinite(P).all() and np.isfinite(a).all() and np.all(np.diff(t)>0)
    E=np.cumsum((a-np.median(a[:500]))**2);E/=E[-1]
    x=np.column_stack((a,P-np.median(P[:500],axis=0)))
    dt=np.median(np.diff(t))
    peak=np.argmax(abs(a-np.median(a)))
    for cut in [5,25,65]:
        start=peak+round(cut/dt)
        size=64*round(.25/dt)
        if start+size>len(t):
            print('LIQ skipped',k,cut,size);continue
        X=np.median(x[start:start+size].reshape(64,-1,x.shape[1]),axis=1)
        out=[]
        for j in [0,2,3,4]:
            known=[1,5] if j==0 else [1,j,5]
            err=np.array([abs(np.interp([2,3,4],known,row[known])-row[2:5]) for row in X])
            out.append([round(float(err.max(1).mean()),4),round(float(err.max()),4)])
        print('LIQ position',k,cut,round(float(t[peak]),2),[v[0] for v in out])
if __name__=='__main__':
    files=inventory()
    keys=sorted(k for k in files if k.endswith(('_02.mat','_03.mat')))
    assert len(keys)==8
    with ThreadPoolExecutor(3) as pool:list(pool.map(study,keys))
