import os,requests,subprocess,re,numpy as np
assert os.getenv('GITHUB_ACTIONS')=='true'
# Minarelli et al. 2022 doi:10.1007/s10518-022-01338-7 Table 1
from bs4 import BeautifulSoup
r=requests.get('https://link.springer.com/article/10.1007/s10518-022-01338-7/tables/1',timeout=40)

from scipy.stats import kendalltau,rankdata
from collections import Counter
r.raise_for_status()
def rows(tab):
    return [[v.get_text(strip=True) for v in row.select('th,td')] for row in tab.select('tbody tr')]
a,b=map(rows,BeautifulSoup(r.content,'html.parser').select('table')[:2])
print('LIQ format',len(a),len(b),Counter(map(len,a)),Counter(map(len,b)),Counter(row[10] for row in a))
def ident(s):return re.sub(r'[^a-z0-9]','',s.lower())
print('LIQ ids',len(set(ident(t[0]) for t in a)),sum(ident(t[0])==ident(u[0]) for t,u in zip(a,b)))
def num(x):
    try:return float(x.strip().replace(',','.'))
    except:return np.nan
out=[]
for t,u in zip(a,b):
    if ident(t[0])!=ident(u[0]):continue
    out.append([num(t[10])]+[num(u[j]) for j in [4,5,6,7,9,10,3,2]])
allrows=np.array(out)
print('LIQ complete',np.isfinite(allrows).sum(0).tolist(),np.nanmin(allrows,0).tolist(),np.nanmax(allrows,0).tolist())
z=allrows[np.isfinite(allrows[:,:7]).all(1)]
y,m,l,n,s,h2,h1,p,w=z.T

assert len(a)==120 and len(b)==120 and all(ident(t[0])==ident(u[0]) for t,u in zip(a,b))
ok=np.isfinite(allrows[:,:7]).all(1)
town=np.array([ident(t[1]) for t in a])[ok]
geo=np.array([ident(t[3]) for t in a])[ok]
assert len(y)==45 and np.isfinite(z).all()
from collections import defaultdict
def groups(keys):
    D=defaultdict(list)
    for i,k in enumerate(zip(*keys)):D[k].append(i)
    return list(D.values())
for name,key in [('grade',[y]),('event',[y,m]),('town',[y,m,town]),('geo',[y,m,geo]),('townGeo',[y,m,town,geo])]:
    G=groups(key)
    print('LIQ span',name,len(G),sum(len(g)>1 for g in G),sum(len(g) for g in G if len(g)>1),*[round(max(np.ptp(t[g]) for g in G)/2,4) for t in [h2,h1,l]])
    if name=='grade':
        for g in G:print('LIQ class',y[g[0]],len(g),[(float(min(t[g])),float(max(t[g]))) for t in [h2,h1,l]])
for name,key in [('common',[]),('grade',[y]),('event',[m]),('gradeEvent',[y,m]),('land',[y,m,geo])]:
    preds=[];fallback=0
    for i in range(len(y)):
        train=town!=town[i];sub=train.copy()
        for v in key:sub &=v==v[i]
        if not sub.any():fallback+=1;sub=train
        preds.append(np.median(h2[sub]))
    err=abs(np.array(preds)-h2)
    print('LIQ left out',name,fallback,round(err.mean(),4),round(np.mean([err[town==u].mean() for u in np.unique(town)]),4),int(sum(err<=1)),round(err.max(),4))
for tol in [0,.25,.5,1]:
    for group in [False,True]:
        i,j=np.triu_indices(len(y),1)
        mask=(m[i]==m[j])&(y[i]==y[j])&(abs(h1[i]-h1[j])<=2*tol)
        if group:mask&=(town[i]==town[j])
        print('LIQ cap',tol,group,int(sum(mask)),len(np.unique(np.r_[i[mask],j[mask]])),np.max(abs(h2[i]-h2[j])[mask],initial=0)/2)
