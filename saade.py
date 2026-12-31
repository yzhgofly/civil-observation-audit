import requests, numpy as np,os,re
assert os.getenv("GITHUB_ACTIONS")=="true"
# Saade et al 2025 doi:10.57745/FLR3HY
api='https://entrepot.recherche.data.gouv.fr/api/'
r=requests.get(api+'datasets/:persistentId/?persistentId=doi:10.57745/FLR3HY',timeout=45)
print('LIQ source',r.status_code)
r.raise_for_status()
ds=r.json()['data']['latestVersion']
files=ds['files']
def get(f):
    res=requests.get(api+'access/datafile/'+str(f['dataFile']['id'])+'?format=original',timeout=90)
    res.raise_for_status()
    return res.content
if __name__=='__main__':
    print('LIQ catalog',ds.get('license'),len(files))
    for n,f in enumerate(files[:40]):
        d=f['dataFile']
        print('LIQ file',n,f.get('directoryLabel'),d['filename'],d['filesize'],f.get('restricted'))
    for f in files:
        if f.get('restricted') or not re.search(r'\.(txt|csv|tab|dat)$',f['label'],re.I) or f['dataFile']['filesize']>100000000:continue
        if 'readme' in f['label'].lower():continue
        b=get(f)
        print('LIQ header',f['label'],[ln[:350] for ln in b[:3000].decode('latin1').splitlines()[:12] if not re.search(r'\d+\.\d+',ln)][:4])
        break
