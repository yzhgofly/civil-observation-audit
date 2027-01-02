import requests,os,hashlib
assert os.getenv('GITHUB_ACTIONS')=='true'
def files(url):
    assert url.startswith('https://api.osf.io/')
    r=requests.get(url,timeout=45);r.raise_for_status()
    return {d['attributes']['name']:d for d in r.json()['data']}
d=files('https://api.osf.io/v2/nodes/zfnh9/files/osfstorage/')['experiments']
f=files(d['relationships']['files']['links']['related']['href'])['exp_pub.mat']
url=f['links']['download']
assert url.startswith('https://') and f['attributes']['size']<200000000
for link in ['https://files.osf.io/v1/resources/zfnh9/providers/osfstorage/64c797f2c7ab291117d4dfc4','https://osf.io/y7zpd/download/','https://osf.io/download/y7zpd/?direct=1']:
    try:
        r=requests.get(link,timeout=55,stream=True)
        print('LIQ archive',r.status_code)
        if r.ok and 'html' not in r.headers.get('Content-Type',''):break
    except requests.RequestException:print('LIQ unavailable')
assert r.ok
h=hashlib.sha256()
with open('public.mat','wb') as w:
    for data in r.iter_content(1<<18):
        h.update(data);w.write(data)
        assert w.tell()<=200000000
assert h.hexdigest()==f['attributes']['extra']['hashes']['sha256']
import scipy.io as io
try:
    print('LIQ fields',io.whosmat('public.mat')[:24])
    data=io.loadmat('public.mat',simplify_cells=True)
    def visit(v,key,depth):
        if depth>3:return
        if isinstance(v,dict):
            print('LIQ schema',key,list(v)[:30])
            for n,d in list(v.items())[:12]:visit(d,n,depth+1)
        if isinstance(v,list) and len(v):visit(v[0],key,depth+1)
        if hasattr(v,'shape'):print('LIQ dims',key,v.shape)
    visit(data,'root',0)
except NotImplementedError:
    import h5py
    with h5py.File('public.mat') as f:
        print('LIQ keys',list(f)[:25])
        for n in list(f)[:25]:
            if n.startswith('#'):continue
            a=f[n]
            if hasattr(a,'keys'):print('LIQ schema',n,list(a)[:30])
            else:print('LIQ dims',n,a.shape)