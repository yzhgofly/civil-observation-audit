from drain_schema import read
import numpy as np
from concurrent.futures import ThreadPoolExecutor
def study(id):
    for name,w in read([id]):
        s=w['test data']
        rows=s.iter_rows(values_only=True)
        head=[next(rows) for _ in range(23)]
        for i,row in enumerate(head[20:]):
            print('LIQ head',id,i+21,[(k,v[:26]) for k,v in enumerate(row) if isinstance(v,str)])
        a=np.array([[float(z) if isinstance(z,(float,int)) else np.nan for z in row] for row in rows])
        for k in range(a.shape[1]):
            z=a[:,k];z=z[np.isfinite(z)]
            if len(z)<1000:continue
            l=np.median(z[:500]);y=z-l
            print('LIQ range',id,k,len(y),np.round([l,np.min(y),np.max(y),np.median(y[-500:]),np.argmax(y)/len(y)],5).tolist())
with ThreadPoolExecutor(2) as pool:list(pool.map(study,['03','16','18']))
