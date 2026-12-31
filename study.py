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
for j,(v,y) in enumerate([(d1,y1),(d2,y2)]):
    for t in [5,15]:
        print('LIQ event threshold TP FP FN TN',j,t,*[int(sum(((v>t)==p)&((y>0)==q))) for p,q in [(1,1),(1,0),(0,1),(0,0)]])
def audit(mask,label,mode):
    h=np.sign(y2-y1)
    if mode=='binary':h=np.sign((y2>0)*1.-(y1>0))
    if mode=='ordinal':mask=mask&(y1!=1)&(y2!=1)
    if mode=='extreme':mask=mask&(abs(y2-y1)==3)
    i=np.where(mask&(h>0))[0];j=np.where(mask&(h<0))[0]
    if not len(i)*len(j):print('LIQ empty',label,mode,len(i),len(j));return
    dist=cdist(x[i],x[j])/1000
    g=d[j][None,:]-d[i][:,None]
    def k(m):return int(sum(match(csr_matrix(m),perm_type='column')>=0))
    print('LIQ sample rise fall opposite0 opposite2',label,mode,len(i),len(j),*[int(sum(d[i]<-2*r)+sum(d[j]>2*r)) for r in [0,2]])
    for slope in [0,5,20]:
        w=g-slope*dist
        out=[k(w>4*r) for r in [0,1,2,5]]
        edge=(w>8)&(dist<=.5)
        cell=np.floor(x/500)
        inside=edge&(cdist(cell[i],cell[j])==0)
        print('LIQ audit',label,mode,slope,round(max(w.max(),0)/4,3),out,k(edge),len(np.unique(cell[j[inside.any(axis=0)]],axis=0)))
    if mode=='ordinal':
        test=np.arange(-40,40.01,.1)
        loss=lambda c:int(sum(d[i]+c< -4)+sum(d[j]+c>4))
        if label=='W':globals()['offset']=min(test,key=lambda c:(loss(c),abs(c)))
        print('LIQ frozen',label,round(offset,2),loss(offset))
        if label=='E':
            for r in [0,1,2,5]:
                best=min(int(sum(d[i]<t-2*r)+sum(d[j]>t+2*r)) for t in np.unique(np.r_[d[i]+2*r,d[j]-2*r]))
                assert best==k(g>4*r)
            print('LIQ exact sweep passed')
for label,mask in [('W',x[:,0]<=west),('E',x[:,0]>=east),('all',d>=-np.inf)]:
    for m in ['ordinal','binary','extreme']:audit(mask,label,m)
