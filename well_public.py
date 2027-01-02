# Public metadata and channel audit https://doi.org/10.17632/hjtmh3gyhy.1
import os,requests,io,zipfile,hashlib
assert os.getenv("GITHUB_ACTIONS")=="true"
def archive():
    url="https://data.mendeley.com/public-api/"
    m=requests.get(url+"datasets/hjtmh3gyhy/files?folder_id=root&version=1",headers={'Accept':'application/vnd.mendeley-public-dataset.1+json'},timeout=40).json()[0]["content_details"]
    for link in [url+"zip/hjtmh3gyhy/download/1",m["download_url"]]:
        r=requests.get(link,timeout=100)
        print('LIQ status',r.status_code,len(r.content))
        if not r.ok:continue
        b=r.content
        if hashlib.sha256(b).hexdigest()!=m["sha256_hash"]:
            z=zipfile.ZipFile(io.BytesIO(b))
            b=z.read(next(i for i in z.namelist() if i.endswith("Research data.zip")))
        assert hashlib.sha256(b).hexdigest()==m["sha256_hash"]
        return zipfile.ZipFile(io.BytesIO(b))
    raise ValueError("not available")
if __name__=="__main__":
    z=archive()
    names=[i for i in z.namelist() if not i.endswith('/') and not i.startswith('__MACOSX')]
    print("LIQ names",len(names),[n.split('/')[-1] for n in names[:6]+names[-4:]])
    for n in names[::20]:
        v=z.read(n)
        print('LIQ type',n.split('/')[-1],len(v),v[:5].hex())
        if n.lower().endswith(('.txt','.csv')):
            print('LIQ widths',[len(row.split()) for row in v.splitlines()[:10]])
