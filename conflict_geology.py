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

from scipy.optimize import linear_sum_assignment
def env(f):
    return np.column_stack([f.set_index('ID_CGD').loc[z.index].filter(regex='^'+key).iloc[:,0].to_numpy(float) for key in ['PGA_UCg','WTD_','HH_COSEIS','CPT_DEPTH','ISOPACH','Ic10','HvGRD']])
v,w=env(a),env(b)
features=np.c_[v[:,3:6],v[:,1],w[:,1]-v[:,1],v[:,2],w[:,2]-v[:,2],v[:,6],w[:,6]-v[:,6],w[:,0]-v[:,0]]
features[~np.isfinite(features)|(abs(features)>900)]=np.nan
i=np.where(valid&(y2>y1))[0];j=np.where(valid&(y2<y1))[0]
dist=cdist(x[i],x[j])/1000
def forced(edge):
    # right vertices reachable from unmatched left in alternating paths
    mate=match(csr_matrix(edge),perm_type='column')
    left=mate<0
    while True:
        right=edge[left].any(axis=0)
        update=left|right[mate]
        if np.array_equal(update,left):break
        left=update
    assert right.sum()+(~left).sum()==sum(mate>=0)
    return right
for r in [0,.1,.2]:
    u=d2*(1+r)+2-np.maximum(0,d1*(1-r)-2)
    l=np.maximum(0,d2*(1-r)-2)-d1*(1+r)-2
    E=l[j][None,:]-u[i,None]>5*dist
    fr=forced(E);fl=forced(E.T)
    print('LIQ core',r,E.sum(),E.any(1).sum(),E.any(0).sum(),fl.sum(),fr.sum(),sum(match(csr_matrix(E))>=0))
    for label,rows,mask in [('drop',j,fr),('rise',i,fl)]:
        q=rows[mask];ref=rows[~mask]
        if not len(q):continue
        print('LIQ group',label,len(q),int(sum(y1[q]==3)),int(sum(abs(y2[q]-y1[q])==3)),len(np.unique(np.floor(x[q]/500),axis=0)),np.nanmedian(features[q],0).round(4).tolist())
        xy=cdist(x[q],x[ref])/1000
        for mode in [0,1]:
            gap=cdist(np.c_[d1,d2][q],np.c_[d1,d2][ref],metric='chebyshev')
            ok=(y1[q,None]==y1[ref])&(y2[q,None]==y2[ref])&(xy<=2)
            if mode:ok &= gap<=3
            idx,col=linear_sum_assignment(np.where(ok,xy+mode*gap/3,1e6))
            ix=ok[idx,col]
            t=q[idx[ix]];c=ref[col[ix]]
            if not len(t):continue
            dif=features[t]-features[c]
            print('LIQ compare',label,mode,len(t),round(np.median(xy[idx[ix],col[ix]]),3),np.nanmedian(dif,0).round(4).tolist(),np.isfinite(dif).sum(0).tolist())
