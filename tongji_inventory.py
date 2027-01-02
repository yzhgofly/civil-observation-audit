# Chen, 2026, CC BY 4.0 https://doi.org/10.17632/mmkvpf84w3.2
import os,requests,zipfile,io,openpyxl,hashlib
assert os.getenv('GITHUB_ACTIONS')=='true'
def get():
    r=requests.get('https://data.mendeley.com/public-api/zip/mmkvpf84w3/download/2',stream=True,timeout=100)
    print('LIQ download',r.status_code,r.headers.get('Content-Type'))
    if r.status_code!=200:return
    meta=requests.get('https://data.mendeley.com/public-api/datasets/mmkvpf84w3/files?folder_id=root&version=2',headers={'Accept':'application/vnd.mendeley-public-dataset.1+json'},timeout=40).json()
    z=zipfile.ZipFile(io.BytesIO(r.content))
    for e in meta:
        name=e['filename']
        if not name.startswith(('S1_','S2_','S3_')):continue
        entry=next(i for i in z.namelist() if i.endswith(name))
        v=z.read(entry)
        assert hashlib.sha256(v).hexdigest()==e['content_details']['sha256_hash']
        yield name[:2],openpyxl.load_workbook(io.BytesIO(v),read_only=True,data_only=True)
if __name__=='__main__':
    for code,w in get():
        print('LIQ tables',code,w.sheetnames[:12])
        for s in list(w)[:2]:
            print('LIQ fields',code,s.title,s.max_column,s.max_row,[v[:80] for row in s.iter_rows(max_row=6,values_only=True) for v in row if isinstance(v,str)][:18])
