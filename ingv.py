import requests,os
from collections import Counter
assert os.getenv('GITHUB_ACTIONS')=='true'
# Rollins et al. DSPSPemilia CC BY 4.0 doi:10.13127/DSPSPemilia
u='https://geodb.ingv.it/DSPSPemilia/data/DSPSPemilia_output.geojson'
p=requests.get(u,timeout=120)
p.raise_for_status()
rows=[r['properties'] for r in p.json()['features']]
print('LIQ ingv',len(rows),list(rows[0])[:100])
for k in rows[0]:
    v=Counter(str(r.get(k)) for r in rows)
    if len(v)<=12 and max(map(len,v))<=28:print('LIQ class',k,v.most_common(8))
