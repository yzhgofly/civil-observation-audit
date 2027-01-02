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

for id in ['10','11','12']:
    for name,branch,z,X in study(id):
        for ratio in [1,.1,.01]:
            y=z+(1/ratio-1)*np.maximum(z+30,0)
            t=(y-y[0])/(y[-1]-y[0])
            for j in range(1,5):
                def required(A):
                    return max(0,float((abs(A[:,j]-A[:,0]*(1-t[j])-A[:,-1]*t[j])-.1).max()))*2/(t[j]*(1-t[j]))
                need=max(required(X.reshape(n,-1,6).mean(1))/n for n in [1,2,4,8,16,32,64])
                R=[]
                for M in [20,80,320,1280]:
                    a=audit(X.mean(0,keepdims=True),y,j,M)[0]
                    reject=bool(a[4] or M<need)
                    R.append([round(float(a[1] if reject else a[3]),3),int(reject),int(a[6])])
                print('LIQ ita',id,branch+1,ratio,j,round(need,3),a[:3].round(3).tolist(),R)
