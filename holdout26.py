from column_schema26 import *
import re
def one(b):
    lines=b.decode('latin1').splitlines()
    j=next(j for j,l in enumerate(lines) if 'time[s]' in l.lower())
    hdr=lines[j].strip().strip(';').split(';')
    valid=[k for k,q in enumerate(hdr) if 'ignore' not in q.lower()]
    hdr=[hdr[k] for k in valid]
    dep=np.array([float(re.search(r'([0-9.]+)\s*m',q).group(1)) for q in hdr[1:-1]])
    coef=np.array([float(row.split('/')[-1].strip()) for row in lines[:j] if 'head =' in row.lower()])
    assert len(coef)==len(dep)
    A=np.loadtxt(io.StringIO('\n'.join(lines[j+1:])),delimiter=';',usecols=valid)
    assert np.isfinite(A).all() and np.all(np.diff(A[:,0])>0)
    t=A[:,0];dt=np.median(np.diff(t));P=A[:,1:-1]/coef
    # locally reference each transducer to its pre-event median
    print('LIQ config',dep.tolist(),round(dt,6),round(t[-1],3))
    # Rank abrupt sustained changes using nonoverlapping tenth-second medians
    m=round(.1/dt);M=len(t)//m
    def reduce(V):return np.median(V[:M*m].reshape(M,m,-1),axis=1)
    V=reduce(P);sp=reduce(A[:,-1]).ravel()
    V=V-V[:,0:1];good=dep>=.05
    Z=V[:,good]/dep[good]
    ids=np.arange(15,M-105)
    def rise(Z):
        return np.median([Z[ids+k] for k in [0,1,2]],axis=0)-np.median([Z[ids-k] for k in [2,3,4,5,6]],axis=0)
    dp=rise(Z); ds=rise(sp)
    for parity in [0,1]:
        use=np.arange(Z.shape[1])%2==parity
        k=ids[np.argmax(np.median(dp[:,use],axis=1))]
        mode=str(parity)
        prior=Z[k-12:k-2]
        Y=Z-np.median(prior,axis=0)
        print('LIQ onset',mode,round(t[k*m],3),round(np.ptp(np.median(prior,axis=1)),4),round(ds[k-15],4))
        for offset in [0,2]:
            R=np.array([np.median(Y[k+offset+j:k+offset+j+3],axis=0) for j in [0,10,20,50,100]])[:,~use]
            print('LIQ test',mode,offset,R.shape[1],np.median(R,axis=1).round(3).tolist(),[(R>=c).sum(1).tolist() for c in [.5,.75]])
if __name__=='__main__':
    files=inventory()
    with ThreadPoolExecutor(3) as pool:
        for i,b in zip(ids,pool.map(read,[files[i] for i in ids])):
            print('LIQ id',i)
            try:one(b)
            except Exception as e:print('LIQ issue',type(e).__name__,str(e)[:70],next((r for r in b.decode('latin1').splitlines()[:25] if '[V]' in r),''))
