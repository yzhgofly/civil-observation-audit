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
        assert min(np.diff(z))>0
        x=a[:,1:]-np.median(a[:500,1:],axis=0)
        E=np.cumsum(x[:,0]**2);E/=E[-1]
        for cut in [.95,.99,.999]:
            start=np.searchsorted(E,cut)
            size=min(8000,(len(x)-start)//64*64)
            X=np.median(x[start:start+size,1:].reshape(64,-1,len(ch)),axis=1)
            for end in [5,6]:
                if end>len(ch):continue
                for ratio in ([1,.5,.1,.01] if end==6 else [1]):
                    y=z+(1/ratio-1)*np.maximum(z+30,0)
                    scores=[]
                    for j in range(end-1):
                        known=[0,end-1] if j==0 else [0,j,end-1]
                        W=np.array([np.interp(y[1:end-1],y[known],row) for row in np.eye(len(known))])
                        scores.append(float(abs(X[:,known]@W-X[:,1:end-1]).max(1).mean()))
                    print('LIQ cap',id,cut,end,ratio,np.round(scores,3).tolist())
for id in ['11','10','12']:
    try:study(id)
    except Exception as e:print('LIQ failed',id,type(e).__name__,str(e)[:60])
