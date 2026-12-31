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
fields=['PGA_UCg','WTD_','HH_COSEIS','CPT_DEPTH']
def env(frame):
    return np.column_stack([frame.set_index('ID_CGD').loc[z.index].filter(regex='^'+key).iloc[:,0].to_numpy(float) for key in fields])
v=env(a);w=env(b)
for name,m in [('ordinal',(y1!=1)&(y2!=1)),('extreme',abs(y1-y2)==3)]:
    i=np.where(m&(y2>y1))[0];j=np.where(m&(y2<y1))[0]
    dist=cdist(x[i],x[j])
    aa,bb=np.where(d[j][None,:]-d[i][:,None]>8+0.005*dist)
    print('LIQ geological graph',name,len(aa),len(np.unique(aa)),len(np.unique(bb)),int(sum(dist[aa,bb]<=500)))
    def check(c):
        ii,jj=i[aa[c]],j[bb[c]]
        k=match(csr_matrix((np.ones(len(ii)),(aa[c],bb[c])),shape=dist.shape))
        return int(sum(k>=0))
    for depth in [5,10,15,20]:
        ok=(v[:,3]>=depth)&(w[:,3]>=depth)
        print('LIQ CPT depth',name,depth,int(ok[i].sum()),int(ok[j].sum()),check(ok[i[aa]]&ok[j[bb]]))
    for k,tol in enumerate([.02,.5,1.0]):
        f=i[aa];g=j[bb]
        ok=np.ones(len(aa),bool)
        for val in (v,w):
            ok&=(val[f,k]>-900)&(val[g,k]>-900)&(abs(val[f,k]-val[g,k])<=tol)
        print('LIQ similar',name,fields[k],tol,check(ok))
        if k==0:joint=ok.copy()
        else:joint &=ok
    print('LIQ joint',name,check(joint),check(joint&(dist[aa,bb]<=500)))
