import os,requests,io,zipfile,hashlib
assert os.getenv('GITHUB_ACTIONS')=='true'
def get():
    a=requests.get('https://nees.ucsb.edu/sites/default/files/facilities/docs/wla-usgs-data.zip',timeout=50)
    a.raise_for_status()
    print('LIQ archive',len(a.content),hashlib.sha256(a.content).hexdigest())
    return zipfile.ZipFile(io.BytesIO(a.content))
if __name__=='__main__':
    z=get()
    print('LIQ files',len(z.namelist()),z.namelist()[:40])
    for s in z.namelist():
        if 'readme' in s.lower() and not s.endswith('/'):
            print('LIQ description',z.read(s)[:600])
