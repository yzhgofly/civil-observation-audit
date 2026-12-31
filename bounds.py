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
from scipy.sparse.csgraph import maximum_flow
from scipy.sparse import bmat
from scipy.optimize import milp, Bounds,LinearConstraint
from scipy.sparse import coo_matrix
valid=(y1!=1)&(y2!=1)
cost=abs(np.maximum(0,y1-1)-np.maximum(0,y2-1)).astype(int)
def flow(m,u,v):
    g=bmat([[csr_matrix((1,1)),csr_matrix(u[None,:]),None,None],[None,None,csr_matrix(m,dtype=np.int32)*100000,None],[None,None,None,csr_matrix(v[:,None])],[None,None,None,csr_matrix((1,1))]],format='csr',dtype=np.int32)
    assert g.shape==(2+len(u)+len(v),)*2
    return maximum_flow(g,0,g.shape[0]-1).flow_value
rng=np.random.default_rng(77)
for _ in range(60):
    m=rng.random((7,8))<.25
    c=rng.integers(1,3,15)
    i,j=np.where(m)
    A=np.eye(15)[i]+np.eye(15)[7+j]
    r=milp(c,integrality=1,bounds=Bounds(0,1),constraints=LinearConstraint(A,1,np.inf))
    assert r.success and abs(flow(m,c[:7],c[7:])-r.fun)<1e-6
print('LIQ weighted 60 MILP checks passed')
i=np.where(valid&(y2>y1))[0];j=np.where(valid&(y2<y1))[0]
dist=cdist(x[i],x[j])/1000
for r in [0,.1,.2]:
    for k in [0,5,20]:
        def solve(a,strict=False,clip=True):
            lo1=d1*(1-r)-a;lo2=d2*(1-r)-a
            if clip:lo1=lo1.clip(0);lo2=lo2.clip(0)
            U=d2*(1+r)+a-lo1
            L=lo2-d1*(1+r)-a
            gap=L[j][None,:]-U[i,None]-k*dist
            edge=gap>=0 if strict else gap>0
            return int(sum(match(csr_matrix(edge))>=0)),int(flow(edge,cost[i],cost[j])),int(sum((gap==0).ravel()))
        print('LIQ clipped',r,k,'relaxed weak',solve(2,clip=False),'nonnegative weak',solve(2),'nonnegative strict',solve(2,True))
        if k==5 and r==0:
            for a0 in [0,1,5]:print('LIQ sensitivity',a0,solve(a0),solve(a0,True))
            for target in [0,10,50,100]:
                lo,hi=0,30
                for _ in range(18):
                    mid=(lo+hi)/2
                    if solve(mid)[1]>target:lo=mid
                    else:hi=mid
                print('LIQ corrected inverse',target,round(lo,5),round(hi,5))
