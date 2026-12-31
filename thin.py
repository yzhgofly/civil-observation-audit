from paired import read
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching as match
a,b=read()
def prep(x):
    return x[(x.filter(regex='^Use_').iloc[:,0]=='Use')&(x.LPI_TT2018>=0)].rename(columns={'NZTM_Y':'NZTM_N'}).set_index('ID_CGD')[['NZTM_E','NZTM_N','LPI_TT2018','Liq_Code']]
z=prep(a).join(prep(b),lsuffix='1',rsuffix='2',how='inner')
cols=['NZTM_E','NZTM_N']
xy=lambda n:z[[c+n for c in cols]].to_numpy()
same=np.linalg.norm(xy('1')-xy('2'),axis=1)<0.1
print('LIQ overlap same',len(z),sum(same))
z=z[same].drop_duplicates(['NZTM_E1','NZTM_N1'],keep=False)
x=xy('1')
west,east=np.quantile(x[:,0],[.45,.55])
print('LIQ retained gap',len(z),east-west)
d1,d2,y1,y2=[z[c].to_numpy(float) for c in ['LPI_TT20181','LPI_TT20182','Liq_Code1','Liq_Code2']]
d=d2-d1
from scipy.optimize import milp, LinearConstraint, Bounds
rng=np.random.default_rng(42)
for trial in range(50):
    n=10
    loc=rng.random((n,2))
    dist=cdist(loc,loc)
    delta=rng.uniform(-20,20,n)
    sign=np.r_[np.ones(5),-np.ones(5)]
    slope=rng.uniform(0,20)
    tol=rng.uniform(0,4)
    A=np.eye(n)
    C=np.block([[np.diag(sign),100*A]])
    R=(A[:,None,:]-A[None,:,:]).reshape(-1,n)
    res=milp(np.r_[np.zeros(n),np.ones(n)],integrality=np.r_[np.zeros(n),np.ones(n)],bounds=Bounds(np.r_[np.full(n,-50.),np.zeros(n)],np.r_[np.full(n,50.),np.ones(n)]),constraints=[LinearConstraint(C,-sign*delta-2*tol,np.inf),LinearConstraint(np.c_[R,R*0],-np.inf,slope*dist.ravel())])
    graph=delta[None,5:]-delta[:5,None]>4*tol+slope*dist[:5,5:]
    assert res.success and abs(res.fun-sum(match(csr_matrix(graph))>=0))<1e-5
print('LIQ 50 MILP passed')
for side,region in [('W',x[:,0]<=west),('E',x[:,0]>=east),('all',d>=-np.inf)]:
    for width in [100,250,500]:
        cell=np.floor(x/width)
        order=np.argsort(np.linalg.norm(x-(cell+.5)*width,axis=1),kind='stable')
        order=order[region[order]]
        ix=order[np.unique(cell[order],axis=0,return_index=True)[1]]
        for typ in ['ordinal','binary','extreme']:
            v=ix[(y1[ix]!=1)&(y2[ix]!=1)]
            if typ=='extreme':v=v[abs(y1[v]-y2[v])==3]
            h=np.sign(y2-y1)
            if typ=='binary':v=ix;h=np.sign((y2>0)*1.-(y1>0))
            i=v[h[v]>0];j=v[h[v]<0]
            dist=cdist(x[i],x[j])/1000
            gap=d[None,j]-d[i,None]
            def count(m):return int(sum(match(csr_matrix(m))>=0)) if m.size else 0
            print('LIQ thin',side,width,typ,len(ix),len(i),len(j),*[count((gap>8+5*dist)&(dist<=r)) for r in [.5,1,100]],count((gap>8+20*dist)&(dist<=.5)))
