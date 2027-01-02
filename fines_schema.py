# Zheng Li, CC BY 4.0, https://doi.org/10.5281/zenodo.15276315
import os,requests,hashlib,io
assert os.getenv('GITHUB_ACTIONS')=='true'
from scipy.io import loadmat
import numpy as np
def inventory():
    r=requests.get('https://zenodo.org/api/records/15276315',timeout=40)
    r.raise_for_status()
    return {e['key']:e for e in r.json()['files']}
def fetch(e):
    r=requests.get(e['links']['self'],timeout=120)
    r.raise_for_status()
    assert 'md5:'+hashlib.md5(r.content).hexdigest()==e['checksum']
    return r.content
if __name__=='__main__':
    d=inventory()
    print('LIQ files',sorted(k for k in d if not k.endswith('.mat') or '01.mat' in k))
    for k in ['main_medium_dense_clean_sand.m','main_medium_dense_silty_sand.m']:
        for s in fetch(d[k]).decode('latin1').splitlines():
            if any(x in s.lower() for x in ['depth','ppt','pwp','height','kpa','press','time','acc','sensor']):print('LIQ meta',s.strip()[:140])
    for k in ['loose_sand_acc_upwp_data_01.mat','dense_sand_fines_acc_upwp_data_01.mat']:
        z=loadmat(io.BytesIO(fetch(d[k])))
        print('LIQ schema',k,[(s,a.shape,str(a.dtype)[:90]) for s,a in z.items() if not s.startswith('_')][:20])
