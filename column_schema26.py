# Public experiment archive https://doi.org/10.5683/SP3/EECSU9
import os,requests,hashlib,numpy as np,io
from concurrent.futures import ThreadPoolExecutor
assert os.getenv('GITHUB_ACTIONS')=='true'
base='https://borealisdata.ca/api/'
def inventory():
    r=requests.get(base+'datasets/:persistentId/?persistentId=doi:10.5683/SP3/EECSU9',timeout=45);r.raise_for_status()
    return {d['dataFile']['id']:d['dataFile'] for d in r.json()['data']['latestVersion']['files']}
def read(d):
    r=requests.get(base+'access/datafile/'+str(d['id']),timeout=90)
    r.raise_for_status()
    assert hashlib.new(d['checksum']['type'].replace('-','').lower(),r.content).hexdigest().lower()==d['checksum']['value'].lower()
    return r.content
ids=[846644,846640,846642,846643,846645]
if __name__=='__main__':
    import fitz
    files=inventory()
    doc=fitz.open(stream=read(files[854623]),filetype='pdf')
    for page in doc:
        for line in page.get_text().splitlines():
            if any(a in line.lower() for a in ['ppt','depth','pressure','second','hz','column','elevation','unit','height']): print('LIQ field',line[:145])
    with ThreadPoolExecutor(3) as pool:
        for i,b in zip(ids,pool.map(read,[files[i] for i in ids])):
            lines=b.decode('latin1').splitlines()
            print('LIQ file',i,len(lines))
            for s in lines[:16]:
                if any(c in s.lower() for c in ['time','ppt','press','kpa','sec','volt','hz','mm','channel','zeit']):print('LIQ label',i,s[:170])
            print('LIQ widths',i,[(j,lines[-5].count(j)) for j in [',',';','\t',' ']])
