# Chen, 2026, CC BY 4.0 https://doi.org/10.17632/mmkvpf84w3.2
import os,requests,zipfile,io,openpyxl,hashlib
assert os.getenv('GITHUB_ACTIONS')=='true'
def get():
    r=requests.get('https://data.mendeley.com/public-api/zip/mmkvpf84w3/download/2',stream=True,timeout=100)
    print('LIQ download',r.status_code,r.headers.get('Content-Type'))
    if r.status_code!=200:return
    meta=requests.get('https://data.mendeley.com/public-api/datasets/mmkvpf84w3/files?folder_id=root&version=2',headers={'Accept':'application/vnd.mendeley-public-dataset.1+json'},timeout=40).json()
    z=zipfile.ZipFile(io.BytesIO(r.content))
    import xml.etree.ElementTree as ET
    doc=next(k for k in z.namelist() if k.endswith('Datasets.docx'))
    tree=ET.fromstring(zipfile.ZipFile(io.BytesIO(z.read(doc))).read('word/document.xml'))
    print('LIQ doc',len([k for k in tree.iter() if k.tag.endswith('}drawing')]))
    for para in tree.iter():
        if para.tag.endswith('}p'):
            s=''.join(e.text or '' for e in para.iter() if e.tag.endswith('}t'))
            if any(v in s.lower() for v in ['sensor','rp','unit','time','sampl','pressure','frequency','acceleration','case','fig.']):print('LIQ note',s[:170])
    for e in meta:
        name=e['filename']
        if not name.startswith(('S1_','S2_','S3_')):continue
        entry=next(i for i in z.namelist() if i.endswith(name))
        v=z.read(entry)
        assert hashlib.sha256(v).hexdigest()==e['content_details']['sha256_hash']
        yield name[:2],openpyxl.load_workbook(io.BytesIO(v),read_only=True,data_only=True)
import numpy as np
for code,w in get():
    for sheet in w:
        rows=list(sheet.values)
        n={'S1':9,'S2':9,'S3':8}[code]
        x=np.array([[float(a) if isinstance(a,(int,float)) else np.nan for a in row[:n]] for row in rows])
        x=x[np.isfinite(x[:,0])]
        print('LIQ times',code,sheet.title,len(x),x[0,0],x[-1,0],np.quantile(np.diff(x[:,0]),[0,.5,1]).round(7).tolist(),np.isfinite(x).sum(0).tolist())
