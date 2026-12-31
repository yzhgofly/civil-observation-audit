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
from scipy.special import expit
from scipy.optimize import minimize
from scipy.stats import rankdata
def env(frame):
    return np.column_stack([frame.set_index('ID_CGD').loc[z.index].filter(regex='^'+key).iloc[:,0].to_numpy(float) for key in ['PGA_UCg','WTD_','HH_COSEIS','CPT_DEPTH']])
v=env(a);w=env(b)
ok=(v.min(1)>-900)&(w.min(1)>-900)&np.isfinite((v+w).sum(1))
X=np.column_stack([d,(w-v)[:,:3]])

def fit(A,y,t,f):
    A=np.column_stack([np.ones(len(y)),(A-A[t].mean(0))/np.maximum(A[t].std(0),1e-8)])
    T=A[t]
    def obj(beta):
        s=T@beta
        return (np.logaddexp(0,s)-y[t]*s).sum()+.5*beta[1:]@beta[1:],T.T@(expit(s)-y[t])+np.r_[0,beta[1:]]
    res=minimize(obj,np.zeros(A.shape[1]),jac=True,method='L-BFGS-B')
    assert res.success
    return expit(A[f]@res.x)
def calc(name,Y,m):
    for k in [0,1]:
        for sign in [1,-1]:
            q=x[:,k]*sign
            t=m&ok&(q<=np.quantile(q,.45));f=m&ok&(q>=np.quantile(q,.55))
            vals=[]
            for A in [d[:,None],X[:,1:2],X[:,:2],np.c_[d1,d2,np.log1p(d1),np.log1p(d2)],np.c_[d1,d2,np.log1p(d1),np.log1p(d2),X[:,1]],np.c_[d1,d2,np.log1p(d1),np.log1p(d2),x],np.c_[d1,d2,np.log1p(d1),np.log1p(d2),x,X[:,1]]]:
                pred=np.column_stack([fit(A,y,t,f) for y in Y])
                vals.append(round(float(np.mean((pred-np.array(Y).T[f])**2)),6))
            print('LIQ ablate',name,k,sign,int(f.sum()),vals)
o=(y1!=1)&(y2!=1)
calc('changed',[(y2>y1)*1],o&(y1!=y2))
calc('all',[(y2>y1)*1,(y2<y1)*1],o)
calc('binary',[(y2>0)*1],np.ones(len(x),bool))
