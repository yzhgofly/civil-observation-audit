from drain_schema import read
import numpy as np
def study(id):
    for name,w in read([id]):
        rows=w['test data'].iter_rows(values_only=True)
        head=[next(rows) for _ in range(23)]
        clean=lambda s:str(s).lower().strip().replace(' ','')
        labels=list(map(clean,head[21]))
        ch=[s for s in labels if s.startswith('ppt')]
        geom={}
        for row in head[8:20]:
            for j,s in enumerate(row):
                if clean(s) in ch+['modelbase','freegroundsurface']:
                    vals=[v for v in row[j+1:] if isinstance(v,(float,int))]
                    if vals:geom[clean(s)]=vals[0]
        print('LIQ geometry',id,ch,list(geom))
        ch=sorted(ch,key=lambda s:-geom[s])
        assert all('kpa' in clean(head[22][labels.index(k)]) for k in ch)
        idx=[0,labels.index('acc1')]+[labels.index(k) for k in ch]
        a=np.asarray([[r[j] for j in idx] for r in rows if isinstance(r[0],(int,float))],float)
        assert np.isfinite(a).all() and np.all(np.diff(a[:,0])>0)
        z=geom['freegroundsurface']-np.array([geom[s] for s in ch])
        print('LIQ layout',id,ch,z.round(2).tolist())
        x=a[:,1:]-np.median(a[:500,1:],axis=0)
        E=np.cumsum(x[:,0]**2);E/=E[-1]
        start=np.searchsorted(E,.99)
        size=min(8000,(len(x)-start)//64*64)
        X=np.median(x[start:start+size,1:].reshape(64,-1,len(ch)),axis=1)
        for branch in ([4,5] if id=='10' else [4]):
            idx=[0,1,2,3,branch,len(ch)-1]
            yield id,branch,z[idx],X[:,idx]
from transfer_guard import prepare,evaluate
data=[v for id in ['10','11','12'] for v in study(id)]
for j in range(1,5):
    def features(X,z):
        Y,B,A=prepare(X,z,j)
        return np.c_[X[:,0],X[:,-1],X[:,j],Y[:,j-1]-B[:,j-1]]
    for id,b,z,X in data:
        cal=[];F=[]
        for ii,bb,zz,XX in data:
            if ii==id:continue
            y,_,A=prepare(XX,zz,j)
            cal.append(abs(A-y).max(0))
            F.extend(features(XX,zz))
        E=np.max(cal,axis=0)+.1
        err,mask=evaluate(X,z,j,E)
        F=np.array(F);U=features(X,z)
        for tol in [.1,1.,5.]:
            ok=((U>=F.min(0)-tol)&(U<=F.max(0)+tol)).all(1)
            val=np.where(ok,err[-1],err[1])
            print('LIQ reject',id,b+1,j,tol,int(ok.sum()),int((ok&mask[1]).sum()),int((val>err[0]+1e-8).sum()),round(float(val.mean()),4))
