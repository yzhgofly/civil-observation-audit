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

from itertools import combinations
from kernel_guard import dual
def check(z,X,js,limit):
    eps=.05
    v=X.mean(0)
    x=(z-z[0])/(z[-1]-z[0])
    B=v[0]+x*(v[-1]-v[0])
    js=list(js)
    known=[0]+js+[5]
    pred=np.interp(x,x[known],v[known])
    d=v-B
    unknown=list(set(range(1,5))-set(js))
    loc=B.copy()
    loc[js]+=np.sign(d[js])*np.minimum(abs(d[js]),2*np.maximum(abs(d[js])-eps,0))
    R=max(0,max(abs(d[js]))-eps)
    options=[]
    for k in [1,.5,.1,.01]:
        y=z+(1/k-1)*np.maximum(z+30,0)
        t=(y-y[0])/(y[-1]-y[0])
        # inclusive screen over every consecutive group of blocks
        ok=True
        for a,j,b in combinations(known,3):
            f=(t[j]-t[a])/(t[b]-t[a])
            D=X[:,j]-(1-f)*X[:,a]-f*X[:,b]
            for sign in [-1,1]:
                I=np.r_[0,np.cumsum(sign*D-2*eps)]/len(D)
                if max(I-np.minimum.accumulate(I))>limit*(t[j]-t[a])*(t[b]-t[j])/2+1e-9:ok=False
        if not ok:continue
        lo=np.full(6,-np.inf);hi=-lo
        for i in unknown:
            for a,j,b in combinations(known,3):
                if not a<i<b:continue
                L=t[b]-t[a];f=(t[j]-t[a])/L;g=(t[i]-t[a])/L
                w,U,N=dual(g,f)
                offset=v[a]*(1-g)+v[b]*g-B[i]
                center=offset+w*(v[j]-(1-f)*v[a]-f*v[b])
                radius=limit*L**2*U+eps*N
                lo[i]=max(lo[i],max(center-radius))
                hi[i]=min(hi[i],min(center+radius))
        if (lo<=hi+1e-8).all():options.append((lo,hi))
    fixed=loc.copy()
    if options:
        low=np.min([a for a,b in options],axis=0)
        high=np.max([b for a,b in options],axis=0)
        for i in unknown:
            s=np.sign(pred[i]-B[i])
            q=low[i] if s>=0 else -high[i]
            fixed[i]+=s*min(abs(pred[i]-B[i]),q+max(R,abs(q)))
    err=[float(max(abs(v-u))) for u in [B,loc,pred,fixed]]
    return err+[int(bool(options)),int(max(abs(fixed-loc))>1e-8),int(err[3]>err[0]+1e-8),int(err[2]>err[0]+1e-8)]
for id in ['10','11','12']:
    for name,branch,z,X in study(id):
        for num in [1,2]:
            for M in [80,320,1280]:
                W=np.array([check(z,X,js,M) for js in combinations(range(1,5),num)])
                print('LIQ robust',id,branch+1,num,M,W[:,:4].mean(0).round(4).tolist(),W[:,4:].sum(0).tolist())
