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
ok=(y1!=1)&(y2!=1)
l=np.maximum(y1[ok]-1,0)
r=np.maximum(y2[ok]-1,0)
d=d[ok];x=x[ok]
rng=np.random.default_rng(734)
def metric(l,r):
    i=np.where(r>l)[0];j=np.where(r<l)[0]
    if not len(j)*len(i):return 0
    i=i[d[i]<d[j].max()-8]
    if not len(i):return 0
    j=j[d[j]>d[i].min()+8]
    if not len(j):return 0
    a,b=np.where(d[j][None,:]-d[i][:,None]>8)
    mask=(d[j[b]]-d[i[a]]-8)**2>25e-6*((x[i[a]]-x[j[b]])**2).sum(1)
    graph=csr_matrix((np.ones(int(mask.sum())),(a[mask],b[mask])),shape=(len(i),len(j)))
    return int(sum(match(graph,perm_type='column')>=0))
assert metric(l,r)==93
def perturb(y,p):
    m=rng.random(len(y))<p
    z=y.copy()
    z[m]=np.where(y[m]==1,rng.integers(0,2,m.sum())*2,1)
    return z
for baseline in ['sorted','tie']:
    swap=((r-l)*(d-4)<0)
    if baseline=='tie':swap=swap&(abs(d-4)>4)
    first=np.where(swap,r,l)
    second=np.where(swap,l if baseline=='sorted' else r,r)
    assert metric(first,second)==0
    print('LIQ null',baseline,len(l),int(swap.sum()),int(sum(second>first)),int(sum(second<first)))
    for p in [.005,.01,.02,.05,.10]:
        z=[metric(perturb(first,p),perturb(second,p)) for trial in range(100)]
        print('LIQ noise',baseline,p,np.percentile(z,[5,50,95]).round(2).tolist(),sum(v>=93 for v in z))
