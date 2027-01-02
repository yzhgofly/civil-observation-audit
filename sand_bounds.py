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
from scipy.optimize import linprog

def limits(z,v,seen,eps):
    # Only first five sensors, no extrapolation from the cap
    D=np.diff(np.eye(5),axis=0)/np.diff(z[:5])[:,None]
    A=np.diff(D,axis=0)
    bounds=[(v[i]-eps,v[i]+eps) if i in seen else (None,None) for i in range(5)]
    def solve(c):
        sol=linprog(c,A_ub=A,b_ub=np.zeros(3),bounds=bounds)
        if sol.status==3:return -np.inf
        if sol.status==2:return None
        assert sol.success
        return sol.fun
    if solve(np.zeros(5)) is None:return None
    return [(solve(c),-solve(-c)) for c in np.eye(5)]

def compare(z,X,js,e):
    v=X.mean(0)
    seen=[0,*js,5]
    hidden=[i for i in range(1,5) if i not in js]
    b=np.interp(z,z[[0,5]],v[[0,5]])
    a=np.interp(z,z[seen],v[seen])
    loc=b.copy();loc[seen]=v[seen]
    rise=X[-1]-X[0]
    old=rise[seen].max()<=2*e and (v[seen]>=a[seen]-2*e).all()
    old=old and all(v[j]>=np.interp(z[j],z[[i,k]],v[[i,k]])-2*e for i,j,k in itertools.combinations(seen,3))
    global_gate=loc.copy()
    if old:global_gate[hidden]+=np.maximum(0,a[hidden]-b[hidden]-e)
    lim=limits(z,v,seen,e)
    proj=loc.copy()
    if lim is not None:
        for i in hidden:proj[i]=np.clip(b[i],*lim[i])
    stop=rise[seen[:-1]].max()>2*e
    gated=loc if stop else proj
    ok=limits(z,v,range(5),e) is not None
    def loss(p):return np.max(abs(p[hidden]-v[hidden]))
    err=np.array(list(map(loss,[loc,a,global_gate,proj,gated])))
    return [*err,*(err[1:]>err[0]+1e-6),int(lim is not None),int(loss_of_change(proj,loc)),int(loss_of_change(gated,loc)),int(ok),int(any(abs(proj[i]-v[i])>abs(b[i]-v[i])+1e-6 for i in hidden))]
def loss_of_change(a,b):return np.max(abs(a-b))>1e-6
for id in ['10','11','12']:
    for _,br,z,X in study(id):
        assert np.all(np.diff(z)>0) and z[4]<-30<z[5]
        for win,Q in enumerate([X,X[:32],X[32:]]):
            for e in [0.05,0,0.5]:
                for n in [1,2,3]:
                    W=np.array([compare(z,Q,j,e) for j in itertools.combinations(range(1,5),n)])
                    print('LIQ local',id,br+1,win,e,n,W[:,:5].mean(0).round(4).tolist(),W[:,5:].sum(0).astype(int).tolist())
