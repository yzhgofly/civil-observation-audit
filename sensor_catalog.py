import requests,os
from bs4 import BeautifulSoup
assert os.getenv("GITHUB_ACTIONS")=="true"
def catalog(key):
    base='https://entrepot.recherche.data.gouv.fr/api/'
    r=requests.get(base+'datasets/:persistentId/versions/:latest/files?persistentId=doi:10.57745/'+key,timeout=35)
    print("LIQ catalog",key,r.status_code)
    if r.ok:
        a=r.json()['data']
        print("LIQ files",len(a),[(i['label'],i['dataFile']['filesize'],i['dataFile']['id'],i['restricted']) for i in a[:15]])
        for f in a:
            if not f['restricted'] and f['label'].lower().endswith(('.txt','.csv','.tab')) and 'read' not in f['label'].lower():
                s=requests.get(base+'access/datafile/'+str(f['dataFile']['id'])+'?format=original',timeout=35,stream=True)
                print('LIQ status',s.status_code)
                if s.ok:
                    t=next(s.iter_content(8192)).decode('latin1')
                    print("LIQ schema",[l[:260] for l in t.splitlines() if sum(c.isalpha() for c in l)>8 and l.count('.')<4][:4])
                break
if __name__=='__main__':
    for key in ['LDNZR9','FLR3HY']:
        try:catalog(key)
        except Exception as ex:print('LIQ err',type(ex).__name__)
    u='https://discovery.dundee.ac.uk/en/datasets/centrifuge-test-data-influence-of-initial-stress-distribution-on-/'
    p=requests.get(u,timeout=40)
    print("LIQ dundee",p.status_code,[a.get('href','')[:140] for a in BeautifulSoup(p.content,'html.parser').select('a') if any(w in a.get('href','').lower() for w in ['.zip','.xlsx','/files/','doi.org/10.15'])][:12])
