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
data={}
for key,S in groups.items():
    T=sorted(set.intersection(*(set(v) for v in S.values())))
    print('LIQ borehole',key,len(S),len(T),T[:6])
    if len(S)<5 or not T:continue
    # use common elapsed times only, no temporal or spatial interpolation in matching
    depths=np.array(sorted(S))
    pos=np.round(np.linspace(0,len(depths)-1,5)).astype(int)
    depths=depths[pos]
    data[key]=(depths,np.array([[S[h][t] for h in depths] for t in T[:6]]))
for j in [1,2,3]:
    for key,(d,X) in data.items():
        other=[]
        for k,(dd,Z) in data.items():
            if k==key:continue
            y,_,a=prepare(Z,dd,j)
            other.append(abs(a-y).max(0))
        if not other:continue
        E=np.max(other,axis=0)+.1
        err,mask=evaluate(X,d,j,E)
        print('LIQ probe',key,j,len(X),err.mean(1).round(3).tolist(),mask.sum(1).tolist())
