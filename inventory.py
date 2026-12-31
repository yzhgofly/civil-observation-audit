import requests, numpy as np,os,re
assert os.getenv("GITHUB_ACTIONS")=="true"
# Saade et al 2025 doi:10.57745/FLR3HY
api='https://entrepot.recherche.data.gouv.fr/api/'

for url in [api+'datasets/:persistentId/versions/:latest/files?persistentId=doi:10.57745/FLR3HY','https://api.datacite.org/dois/10.57745/flr3hy']:
    try:
        p=requests.get(url,timeout=30)
        print('LIQ endpoint',p.status_code)
        if not p.ok:continue
        d=p.json()['data']
        if isinstance(d,list):
            print('LIQ files',len(d),[t['label'] for t in d][:40])
            break
        ids=[x['relatedIdentifier'] for x in d['attributes']['relatedIdentifiers'] if x['relationType']=='HasPart']
        print('LIQ entries',len(ids))
        for id in ids[:6]:
            sub=requests.get('https://api.datacite.org/dois/'+id,timeout=15)
            if sub.ok:print('LIQ title',sub.json()['data']['attributes']['titles'][0]['title'][:110])
    except Exception as er:print('LIQ retrieval',type(er).__name__)
