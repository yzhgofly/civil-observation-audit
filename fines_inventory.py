import requests,os,io,zipfile,hashlib,re
assert os.getenv('GITHUB_ACTIONS')=='true'
r=requests.get('https://zenodo.org/api/records/15276315',timeout=40)
r.raise_for_status()
d=r.json()
print('LIQ source',d['metadata']['title'],d['metadata'].get('license'),re.sub('<[^>]*>','',d['metadata']['description'])[:450])
for e in d['files'][:15]:
    print('LIQ file',e['key'],e['size'])
    if e['key'].lower().endswith('.zip') and e['size']<150000000:
        a=requests.get(e['links']['self'],timeout=90)
        assert 'md5:'+hashlib.md5(a.content).hexdigest()==e['checksum']
        z=zipfile.ZipFile(io.BytesIO(a.content))
        print('LIQ entries',len(z.namelist()),z.namelist()[:9])
