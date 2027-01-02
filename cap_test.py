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
import math
# Independent quadrature of cumulative outflow for two nonnegative profiles
from scipy.integrate import quad
p=math.pi/2
for T in [.01,.1,1,10]:
    f=lambda m: -math.expm1(-m*m*p*p*T)/(m*p)
    c=f(3)/f(1)
    D=.5/(3+c)
    out=[];second=[]
    for sign in (-1,1):
        flux=lambda t: p*((1-sign*D*c)*math.exp(-p*p*t)+sign*D*3*math.exp(-9*p*p*t))
        out.append(quad(flux,0,T,epsabs=1e-12)[0])
        second.append(quad(flux,T,2*T,epsabs=1e-12)[0])
    assert abs(out[0]-out[1])<1e-10
    print('LIQ pair',T,abs(out[0]-out[1]),round(abs(second[0]-second[1]),7),round(2*D*(1+c),6))

for id in ['10','11','12']:
    for _,br,z,X in study(id):
        for win,Q in enumerate([X,X[:32],X[32:]]):
            v=Q.mean(0)
            b=np.interp(z,z[[0,5]],v[[0,5]])
            for e in [0,.05,.5]:
                for n in [1,2,3]:
                    W=[]
                    for js in itertools.combinations(range(1,5),n):
                        seen=[0,*js,5]
                        h=[i for i in range(1,5) if i not in js]
                        a=np.interp(z,z[seen],v[seen])
                        # Require clear pressure drop at cap. Only increase predicted pressure.
                        drop=Q[0,5]-Q[-1,5]>2*e
                        g=b+np.maximum(0,a-b-e) if drop else b
                        loss=lambda u:np.max(abs(u[h]-v[h]))
                        W.append([loss(b),loss(a),loss(g),int(drop),int(loss(g)>loss(b)+1e-7),int(np.any(abs(g[h]-v[h])>abs(b[h]-v[h])+1e-7)),int(np.any(g[h]>b[h]+1e-7))])
                    W=np.array(W)
                    print('LIQ cap',id,br+1,win,e,n,W[:,:3].mean(0).round(4).tolist(),W[:,3:].sum(0).astype(int).tolist())
