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
rng=np.random.default_rng(2026)
h=np.sign(y2-y1)
h[(y1==1)|(y2==1)]=0
i=np.where(h>0)[0];j=np.where(h<0)[0]
row,col=np.where(d[None,j]-d[i,None]>8+5*cdist(x[i],x[j])/1000)
u=i[row];v=j[col]
def score(ix):
    ok=np.zeros(len(x),bool)
    ok[ix]=True
    m=ok[u]&ok[v]
    if not m.any():return 0
    return int(sum(match(csr_matrix((np.ones(int(m.sum())),(row[m],col[m])),shape=(len(i),len(j))),perm_type='column')>=0))
def summary(z):return np.percentile(z,[0,5,50,95,100]).round(2).tolist()
print('LIQ edges endpoints',len(u),len(np.unique(u)),len(np.unique(v)))
for width in [100,250,500]:
    records=[]
    for rep in range(300):
        cell=np.floor((x+rng.uniform(0,width,2))/width)
        key=cell[:,0].astype(int)*1000000+cell[:,1].astype(int)
        within=len(np.unique(key[u[key[u]==key[v]]]))
        order=rng.permutation(len(x))
        ix=order[np.unique(key[order],return_index=True)[1]]
        uniform=rng.choice(len(x),len(ix),replace=False)
        records.append([len(ix),within,score(ix),score(uniform)])
    print('LIQ shift',width,*[summary(q) for q in zip(*records)])
