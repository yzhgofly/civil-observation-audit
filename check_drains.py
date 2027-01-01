import requests,os
assert os.getenv("GITHUB_ACTIONS")=="true"
for id in ['1281598']:
    r=requests.get('https://zenodo.org/api/records/'+id,timeout=40)
    print('LIQ zenodo',r.status_code)
    if r.ok:
        j=r.json()
        print('LIQ title',j['metadata']['title'],j['links'].get('latest'))
        for e in j['files'][:30]: print('LIQ file',e['key'],e['size'])
    else:
        r=requests.get('https://api.datacite.org/dois/10.5281/zenodo.'+id,timeout=45)
        if r.ok:
            d=r.json()['data']['attributes']
            print('LIQ meta',d['titles'],d['relatedIdentifiers'][:5])
