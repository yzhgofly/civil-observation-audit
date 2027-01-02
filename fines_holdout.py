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
    g={1:9.,2:6.,3:3.,4:0.}
    for cut in [.99,.95]:
        start=np.searchsorted(E,cut)
        size=min(8000,(len(x)-start)//64*64)
        print('LIQ timing',k,cut,size,round(float(np.median(np.diff(t))),6),round(float(t[start]),3))
        if size<640:continue
        raw=x[start:start+size].reshape(64,-1,x.shape[1])
        X=np.median(raw,axis=1)
        for j,l,r in [(3,2,4),(2,1,3)]:
            pred=[]
            for l0,r0 in [(1,4),(l,r)]:
                pred.append((X[:,l0]*(r0-j)+X[:,r0]*(j-l0))/(r0-l0))
            y=raw[:,-1,j]
            res=[]
            for a,b in [(.01,1),(.1,1),(.1,.1),(1,1)]:
                edges=np.geomspace(a,b,129 if a!=b else 2)
                def score(l0,r0):
                    lo,hi=envelope(g,X,l0,j,r0,edges)
                    miss=np.maximum(lo-y,y-hi)
                    return [round(float((hi-lo).mean()),2),int((miss>1e-6).sum()),round(float(max(0,miss.max())),3)]
                res.append(score(1,4)+score(l,r))
            print('LIQ external',k,cut,j,[round(float(np.mean(abs(q-X[:,j]))),4) for q in pred],res)
if __name__=='__main__':
    files=inventory()
    keys=sorted(k for k in files if k.endswith('_01.mat'))
    assert len(keys)==4
    with ThreadPoolExecutor(3) as pool:list(pool.map(study,keys))
