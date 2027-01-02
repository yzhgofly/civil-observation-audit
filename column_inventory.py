# Yang, 2020, CC BY 4.0 https://doi.org/10.17632/bj459ydwsn.3
import os,requests,zipfile,io,openpyxl,hashlib
assert os.getenv('GITHUB_ACTIONS')=='true'
def get():
    r=requests.get('https://data.mendeley.com/public-api/zip/bj459ydwsn/download/3',stream=True,timeout=100)
    print('LIQ download',r.status_code,r.headers.get('Content-Type'))
    if r.status_code!=200:return
    meta=requests.get('https://data.mendeley.com/public-api/datasets/bj459ydwsn/files?folder_id=root&version=3',headers={'Accept':'application/vnd.mendeley-public-dataset.1+json'},timeout=40).json()
    z=zipfile.ZipFile(io.BytesIO(r.content))
    for e in meta:
        name=e['filename']
        if not name.endswith('.xlsx'):continue
        entry=next(i for i in z.namelist() if i.endswith(name))
        v=z.read(entry)
        assert hashlib.sha256(v).hexdigest()==e['content_details']['sha256_hash']
        yield name[:2],openpyxl.load_workbook(io.BytesIO(v),read_only=True,data_only=True)
if __name__=='__main__':
    for code,w in get():
        print('LIQ tables',code,w.sheetnames[:12])
        for s in list(w)[:6]:
            print('LIQ fields',code,s.title,s.max_column,s.max_row,[v[:80] for row in s.iter_rows(max_row=6,values_only=True) for v in row if isinstance(v,str)][:18])
