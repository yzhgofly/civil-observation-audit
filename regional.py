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
print('LIQ valid',len(y),Counter(y.tolist()),Counter(m.tolist()),int(sum(l<=5)),int(sum(l<=15)))
assert len(z)>8

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching as match
assert len(a)==len(b)==120 and all(ident(t[0])==ident(u[0]) for t,u in zip(a,b))
c=np.array([ident(t[1]) for t in a])[np.isfinite(allrows[:,:7]).all(1)]
assert set(y)=={3,4}
rng=np.random.default_rng(722)
def count(v,lab,eps,area):
    i=np.where(lab==4)[0];j=np.where(lab==3)[0]
    edge=(m[i,None]==m[j][None,:])&(v[j][None,:]-v[i,None]>2*eps)
    if area:edge&=c[i,None]==c[j][None,:]
    return int(sum(match(csr_matrix(edge))>=0))
groups=[np.where((c==u)&(m==v))[0] for u,v in set(zip(c,m))]
groups=sorted(groups,key=lambda ix:ix[0])
print('LIQ groups',len(set(c)),len(groups),sum(len(set(y[g]))>1 for g in groups))
for area in [False,True]:
    print('LIQ edit',area,[count(l,y,e,area) for e in [0,1,2,5]])
    def shuffled():
        t=y.copy()
        for ids in groups:t[ids]=rng.permutation(y[ids])
        return t
    obs=count(l,y,2,area)
    draws=[count(l,shuffled(),2,area) for _ in range(1999)]
    print('LIQ random',area,obs,np.percentile(draws,[5,50,95]).tolist(),(1+sum(k>=obs for k in draws))/2000)
for reg in [m>0,m==6.1,m==5.9]:
    pairs=(m[:,None]==m[None,:])&(y[:,None]>y[None,:])&reg[:,None]
    for sub in [pairs,pairs&(c[:,None]==c[None,:])]:
        i,j=np.where(sub)
        print('LIQ pair skill',len(i),[int(sum(v[i]>v[j])) for v in [l,n,s,-h1,h2,h2/h1]],int(sum(l[i]==l[j])))
# Source check; derived parameters cannot be treated as observed outcomes.
import requests,os
from collections import Counter
assert os.getenv('GITHUB_ACTIONS')=='true'
# Rollins et al. DSPSPemilia CC BY 4.0 doi:10.13127/DSPSPemilia
u='https://geodb.ingv.it/DSPSPemilia/data/DSPSPemilia_output.geojson'
p=requests.get(u,timeout=120)
p.raise_for_status()
rows=[r['properties'] for r in p.json()['features']]

print('LIQ identical normalized ids',len(set(ident(t[0]) for t in a)&set(ident(str(t['site'])) for t in rows)))
for key in ['LPI','LD','CR','h1_basic','h2_basic','h1_k (m/s)_equivalent']:
    vals=np.array([num(str(q[key])) for q in rows])
    print('LIQ derived',key,int(np.isfinite(vals).sum()),np.nanpercentile(vals,[0,10,50,90,100]).tolist())
