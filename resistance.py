import requests,os
from collections import Counter
assert os.getenv('GITHUB_ACTIONS')=='true'
# Rollins et al. DSPSPemilia CC BY 4.0 doi:10.13127/DSPSPemilia
u='https://geodb.ingv.it/DSPSPemilia/data/DSPSPemilia_output.geojson'
p=requests.get(u,timeout=120)
p.raise_for_status()
rows=[r['properties'] for r in p.json()['features']]

import numpy as np
from scipy.spatial.distance import pdist
from scipy.integrate import solve_ivp
def numeric(x):
    try:return float(x)
    except:return np.nan
cols=['LPI','h1_basic','h2_basic','h1_k (m/s)_equivalent','h1_k (m/s)_median','lat_wgs84','lon_wgs84']
data=np.array([[numeric(r[k]) for k in cols] for r in rows])
data=data[np.isfinite(data).all(1)&(data[:,:5]>0).all(1)&(data[:,1]<20)]
_,ix,n=np.unique(data[:,5:],axis=0,return_index=True,return_counts=True)
data=data[ix[n==1]]
print('LIQ eligible',len(data))
l,h,b,k,km,lat,lon=data.T
coords=data[:,5:]*[111,79]
a,j=np.triu_indices(len(l),1)
dist=pdist(coords)
for tol in [[1,.5,.5],[.5,.25,.25],[2,1,1]]:
    delta=abs(data[a,:3]-data[j,:3])/tol
    sc=np.linalg.norm(delta,axis=1)
    for local in [False,True]:
        ok=(delta.max(1)<=1)&(dist>=.05)&(dist<=(5 if local else 999))
        q=np.where(ok)[0]
        used=set();pairs=[]
        for ix in q[np.argsort(sc[q],kind='stable')]:
            if a[ix] in used or j[ix] in used:continue
            pairs.append(ix);used.update([a[ix],j[ix]])
        print('LIQ match',tol,local,len(q),len(pairs))
        if not pairs:continue
        for name,perm in [('equivalent',k),('median',km)]:
            resistance=h/perm
            ratio=np.exp(abs(np.log(resistance[a[pairs]])-np.log(resistance[j[pairs]])))
            print('LIQ contrast',name,np.percentile(ratio,[50,75,90]).round(3).tolist(),int(sum(ratio>=10)),int(sum(ratio>=100)))
for tau in [.01,.1,1,10,100]:
    for t in [.001,.1,1,10]:
        r=solve_ivp(lambda t,y:[-y[0]/tau,y[0]/tau],[0,t],[1.,0.],rtol=1e-10,atol=1e-12)
        assert abs(r.y[1,-1]+np.expm1(-t/tau))<1e-8
print('LIQ closed form checks 20 passed')
