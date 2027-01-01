import requests,os,io,openpyxl,hashlib
assert os.getenv("GITHUB_ACTIONS")=="true"
def read(ids):
    r=requests.get('https://zenodo.org/api/records/1281598',timeout=40)
    r.raise_for_status()
    for e in sorted(r.json()['files'],key=lambda f:f['key']):
        if e['key'][:2] not in ids:continue
        a=requests.get(e['links']['self'],timeout=90)
        print('LIQ status',e['key'],a.status_code)
        if not a.ok:continue
        assert 'md5:'+hashlib.md5(a.content).hexdigest()==e['checksum']
        yield e['key'][:2],openpyxl.load_workbook(io.BytesIO(a.content),read_only=True,data_only=True)
if __name__=='__main__':
    for name,w in read(['03','16','18']):
        for s in w:
            print('LIQ sheet',name,s.title,s.max_row,s.max_column)
            if name!='03':continue
            for i,row in enumerate(s.iter_rows(max_row=20,values_only=True)):
                labels=[str(c)[:30] for c in row if isinstance(c,str)]
                if labels: print('LIQ fields',i,labels[:36])
