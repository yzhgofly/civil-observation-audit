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
        for cut in [.95,.99,.999]:
            start=np.searchsorted(E,cut)
            size=min(8000,(len(x)-start)//64*64)
            X=np.median(x[start:start+size,1:].reshape(64,-1,len(ch)),axis=1)
            if id=='10':
                print('LIQ pairdiff',cut,float(abs(X[:,4]-X[:,5]).mean()))
            for branch in ([4,5] if id=='10' else [4]):
                idx=[0,1,2,3,branch,len(ch)-1]
                u=z[idx];Y=X[:,idx]
                assert min(np.diff(u))>0
                def interp(known):
                    return Y[:,known]@np.array([np.interp(u[1:5],u[known],row) for row in np.eye(len(known))])
                B=interp([0,5]);D=Y[:,1:5]
                norm=lambda v:round(float(abs(v-D).max(1).mean()),4)
                result=[]
                for j in range(1,5):
                    A=interp([0,j,5])
                    C=B.copy();C[:,j-1]=D[:,j-1]
                    result.append([norm(C),norm((A+C)/2),norm(A)])
                print('LIQ transfer',id,cut,branch+1,norm(B),result)
for id in ['10','11','12']:study(id)
