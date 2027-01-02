from kernel_guard import audit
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
        X=x[start:start+size,1:].reshape(64,-1,len(ch)).mean(axis=1)
        for branch in ([4,5] if id=='10' else [4]):
            idx=[0,1,2,3,branch,len(ch)-1]
            yield id,branch,z[idx],X[:,idx]

import itertools
for id in ['10','11','12']:
    for _,branch,z,X in study(id):
        for ratio in [1,.1,.01]:
            y=z+(1/ratio-1)*np.maximum(z+30,0)
            for num in [1,2]:
                results=[]
                for js in itertools.combinations(range(1,5),num):
                    known=[0,*js,5]
                    V=X.mean(0)
                    B=np.interp(y,y[[0,-1]],V[[0,-1]])
                    A=np.interp(y,y[known],V[known])
                    local=B.copy();local[known]=V[known]
                    # Necessary sign screens, cannot prove hidden monotonicity
                    rise=(X[-1,known]-X[0,known]).max()
                    defect=max(V[i]+(V[k]-V[i])*(y[j]-y[i])/(y[k]-y[i])-V[j] for i,j,k in itertools.combinations(known,3))
                    on=rise<=.1 and defect<=.1
                    # Subtract endpoint noise allowance to propagate only a positive lower bound
                    C=B+np.maximum(0,A-B-.05)
                    for j in js:C[j]=B[j]+np.sign(V[j]-B[j])*min(abs(V[j]-B[j]),2*max(0,abs(V[j]-B[j])-.05))
                    if not on:
                        for j in set(range(1,5))-set(js):C[j]=B[j]
                    err=[float(abs(V-u).max()) for u in [B,A,C]]
                    results.append(err+[int(on),int(err[2]>err[0]+1e-7),int(err[1]>err[0]+1e-7)])
                W=np.array(results)
                print('LIQ shape',id,branch+1,ratio,num,W[:,:3].mean(0).round(4).tolist(),W[:,3:].sum(0).tolist())
