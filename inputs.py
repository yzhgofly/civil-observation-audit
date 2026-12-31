import requests as r, os, io, zipfile, openpyxl as xl
from bs4 import BeautifulSoup
assert os.getenv('GITHUB_ACTIONS')=='true'
def cox():
    # Cox et al. 2021 Zenodo 4391461
    entry=r.get('https://zenodo.org/api/records/4391461',timeout=40).json()['files'][0]
    p=r.get(entry['links']['self'],timeout=140)
    p.raise_for_status()
    return zipfile.ZipFile(io.BytesIO(p.content))
if __name__=='__main__':
    z=cox()
    print('LIQ excel',[(x.filename,x.file_size) for x in z.infolist() if x.filename.lower().endswith(('.xlsx','.csv','.xls'))][:23])
    for f in z.namelist():
        if f.endswith('xlsx') and not '__MACOSX' in f:
            w=xl.load_workbook(io.BytesIO(z.read(f)),read_only=True,data_only=True)
            print('LIQ sheets',w.sheetnames[:15])
            for s in list(w)[:5]:
                print('LIQ schema',s.title,s.max_row,s.max_column,[str(v)[:60] for row in s.iter_rows(max_row=8,max_col=24,values_only=True) for v in row if isinstance(v,str)][:26])
