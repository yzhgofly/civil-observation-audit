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
for mask in [m>0,m==6.1,m==5.9]:
    print('LIQ subset',mask.sum(),Counter(y[mask].tolist()))
    if mask.sum()<4:continue
    for name,var in [('LPI',l),('LSN',n),('S',s),('H1',h1),('H2',h2),('ratio',h2/np.maximum(h1,.01))]:
        print('LIQ rank',name,np.round(kendalltau(var[mask],y[mask]),4).tolist())
same=(m[:,None]==m[None,:])&(y[:,None]>y[None,:])
i,j=np.where(same)
print('LIQ pairs',len(i),[int(sum(l[j]-l[i]>2*a)) for a in [0,1,2,5]],round(max(0,(l[j]-l[i]).max()/2),3))
for band in [2,5,10]:
    k=abs(l[j]-l[i])<=band
    print('LIQ close',band,int(k.sum()),*[int(sum(v[i[k]]>v[j[k]])) for v in [-h1,h1,h2,-h2]])
# rank correlations after removing magnitude and LPI rank, no predictive fit
A=np.column_stack([np.ones(len(y)),m,rankdata(l)])
res=lambda v:rankdata(v)-A@np.linalg.lstsq(A,rankdata(v),rcond=None)[0]
for v in [h1,h2,h2/np.maximum(h1,.01)]:
    a,b=res(v),res(y)
    rho=np.corrcoef(a,b)[0,1]
    print('LIQ partial',round(rho,4))
