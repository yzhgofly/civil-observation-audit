from wildlife_inventory import get
from transfer_guard import prepare,evaluate
import numpy as np,collections
z=get()
groups=collections.defaultdict(dict)
for name in z.namelist():
    if '/Dissipation/' not in name or not name.lower().endswith('.txt'):continue
    lines=z.read(name).decode('latin1').splitlines()
    if not any('PORE PRESSURE' in s.upper() and 'KPA' in s.upper() for s in lines):continue
    key=name.split('/')[-1].split('_')[0].lower()
    rows=[]
    for row in lines:
        try:
            depth,t,val=map(float,row.split())
            if np.isfinite([depth,t,val]).all():rows.append((depth,t,val))
        except ValueError:pass
    if len(rows)>2:
        groups[key][rows[0][0]]=dict((t,v) for dep,t,v in rows)
from itertools import combinations
data={}
for key,S in groups.items():
    T=sorted(set.intersection(*(set(v) for v in S.values())))
    if len(S)<5 or not T:continue
    depths=np.array(sorted(S))
    data[key]=[(np.array(h),np.array([[S[x][t] for x in h] for t in T])) for h in combinations(depths,5)]
for j in [1,2,3]:
    for key,batch in data.items():
        other=[]
        for k,train in data.items():
            if k==key:continue
            for dd,Z in train:
                y,_,a=prepare(Z,dd,j)
                other.append(abs(a-y).max(0))
        E=np.max(other,axis=0)+.1
        rows=[];stats=[]
        for d,X in batch:
            err,mask=evaluate(X,d,j,E)
            rows.append(err);stats.append(mask)
        U=np.hstack(rows);V=np.hstack(stats)
        print("LIQ pooled",key,j,len(batch),U.shape[1],U.mean(1).round(4).tolist(),V.sum(1).tolist())
