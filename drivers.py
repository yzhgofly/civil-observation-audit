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
import requests,re
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
try:
    p=requests.get('https://geodb.ingv.it/DSPSPemilia/',timeout=20)
    print('LIQ IT',p.status_code,re.findall(r'(?:src|href)="([^"]+)"',p.text)[:25])
    print('LIQ links',re.findall(r'[a-zA-Z0-9./_-]+\.(?:zip|csv|xlsx|json)',p.text)[:20])
except Exception as e: print('LIQ IT',type(e).__name__)
def env(frame):
    return np.column_stack([frame.set_index('ID_CGD').loc[z.index].filter(regex='^'+key).iloc[:,0].to_numpy(float) for key in ['PGA_UCg','WTD_','HH_COSEIS','CPT_DEPTH']])
v=env(a);w=env(b)
ok=(v.min(1)>-900)&(w.min(1)>-900)&np.isfinite((v+w).sum(1))
X=np.column_stack([d,(w-v)[:,:3]])
def test(name,y,m,axis):
    t=m&ok&(x[:,axis]<=np.quantile(x[:,axis],.45))
    f=m&ok&(x[:,axis]>=np.quantile(x[:,axis],.55))
    print('LIQ split',name,axis,t.sum(),f.sum(),y[t].sum(),y[f].sum())
    cell=np.unique(np.floor(x[f]/1000),axis=0,return_inverse=True)[1].ravel()
    r=np.random.default_rng(90)
    n=cell.max()+1
    reps=r.multinomial(n,np.full(n,1/n),size=1500)
    weights=reps@np.bincount(cell)
    for var in [[0],[0,1],[0,1,2],[0,1,2,3],[0,2],[0,3]]:
        a=X[:,var];A=np.column_stack([np.ones(len(a)),(a-a[t].mean(0))/a[t].std(0)])
        def obj(beta):
            s=A[t]@beta
            return (np.logaddexp(0,s)-y[t]*s).sum()+.5*beta[1:]@beta[1:],A[t].T@(expit(s)-y[t])+np.r_[0,beta[1:]]
        fit=minimize(obj,np.zeros(A.shape[1]),jac=True,method='L-BFGS-B')
        assert fit.success
        p=expit(A[f]@fit.x)
        e=(p-y[f])**2
        if len(var)==1:base=e
        if var==[0,1,2]:pre=e
        gain=reps@np.bincount(cell,weights=base-e)/weights
        pos=y[f]==1;count=pos.sum()
        auc=(rankdata(p)[pos].sum()-count*(count+1)/2)/(count*(len(p)-count))
        print('LIQ model',name,axis,var,fit.x[1:].round(3).tolist(),round(auc,4),round(e.mean(),6),np.percentile(gain,[2.5,97.5]).round(6).tolist())
        if len(var)==4:print('LIQ head gain',name,axis,np.percentile(reps@np.bincount(cell,weights=pre-e)/weights,[2.5,50,97.5]).round(6).tolist())
for axis in [0,1]:
    test('ord',(y2>y1)*1,(y1!=1)&(y2!=1)&(y1!=y2),axis)
    test('bin',(y2>0)*1,(y1==0)!=(y2==0),axis)
    test('deep',(y2>y1)*1,(y1!=1)&(y2!=1)&(y1!=y2)&(v[:,3]>=15)&(w[:,3]>=15),axis)
