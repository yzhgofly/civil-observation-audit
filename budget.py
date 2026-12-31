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
for side,reg in [('all',valid),('W',valid&(x[:,0]<=west)),('E',valid&(x[:,0]>=east))]:
    i=np.where(reg&(y2>y1))[0];j=np.where(reg&(y2<y1))[0]
    dist=cdist(x[i],x[j])/1000
    g=d[j][None,:]-d[i][:,None]
    t=d1+d2
    total=t[i,None]+t[None,j]
    for k in [0,5,20]:
        slack=g-k*dist
        for rel in [0,.1,.2]:
            h=slack-rel*total
            def weights(a):
                m=h>4*a
                return (int(sum(match(csr_matrix(m))>=0)),int(flow(m,cost[i],cost[j])))
            print('LIQ frontier',side,k,rel,round(max(h.max(),0)/4,4),*[weights(a) for a in [0,1,2,5]])
        print('LIQ relonly',side,k,round(max(0,(slack/np.maximum(total,1e-10)).max()),5))
        if k==5:
            def req(a):return flow(slack>4*a,cost[i],cost[j])
            for target in [10,50,100]:
                lo,hi=0,20
                for t0 in range(18):
                    mid=(lo+hi)/2
                    if req(mid)>target:lo=mid
                    else:hi=mid
                print('LIQ inverse',side,target,round(hi,4))
