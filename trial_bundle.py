from trial_catalog import catalog,requests
import io,openpyxl,hashlib,zipfile,re
from functools import lru_cache
@lru_cache
def bundle(key,v):
    r=requests.get(f'https://data.mendeley.com/public-api/zip/{key}/download/{v}',timeout=70)
    print('LIQ package',key,v,r.status_code,len(r.content))
    r.raise_for_status()
    return zipfile.ZipFile(io.BytesIO(r.content))
def file(key,v,tag):
    f=next(i for i in catalog(key,v) if i['filename'].startswith(tag))
    z=bundle(key,v)
    data=z.read(next(x for x in z.namelist() if x.split('/')[-1]==f['filename']))
    assert hashlib.sha256(data).hexdigest()==f['content_details']['sha256_hash']
    return io.BytesIO(data)
def book(k,v,t):return openpyxl.load_workbook(file(k,v,t),read_only=True,data_only=True)
if __name__=='__main__':
    for key,v,tag in [('bj459ydwsn',2,'exp'),('bj459ydwsn',4,'exp'),('mmkvpf84w3',3,'S1'),('mmkvpf84w3',3,'Datasets')]:
        try:
            if tag=='Datasets':
                import xml.etree.ElementTree as ET
                root=ET.fromstring(zipfile.ZipFile(file(key,v,tag)).read('word/document.xml'))
                print('LIQ labels',[s.text[:120] for s in root.iter() if s.tag.endswith('}t') and s.text and re.search('pore|depth|sensor|PPT|kPa|column',s.text,re.I)][:12])
                continue
            b=book(key,v,tag)
            print("LIQ layout",[(s.title,s.max_row,s.max_column) for s in list(b)[:16]])
            for s in list(b)[:3]:
                for row in s.iter_rows(max_row=6,max_col=26,values_only=True):
                    labels=[(i,x[:65]) for i,x in enumerate(row) if type(x)==str and re.search('[a-zA-Z]',x)]
                    if labels:print('LIQ header',s.title,labels[:18])
        except Exception as e:print("LIQ issue",key,type(e).__name__)
