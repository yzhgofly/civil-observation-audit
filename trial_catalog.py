import os,requests
assert os.getenv('GITHUB_ACTIONS')=='true'
base="https://data.mendeley.com/public-api/datasets/"
def req(path):
    r=requests.get(base+path,headers={'Accept':'application/vnd.mendeley-public-dataset.1+json'},timeout=40)
    r.raise_for_status()
    return r.json()
def catalog(key,v):
    return req(key+'/files?folder_id=root&version='+str(v))
if __name__=='__main__':
    for key,v in [('bj459ydwsn',2),('mmkvpf84w3',3),('c9s9zjxy9v',1)]:
        try:
            d=catalog(key,v)
            print('LIQ entry',key,len(d),list(d[0]),[(x.get('filename'),x.get('content_details',{}).get('size')) for x in d[:12]],list(d[0].get('content_details',{})))
        except Exception as e:print('LIQ failure',key,str(e)[:120])
        r=requests.get('https://data.mendeley.com/datasets/'+key+'/'+str(v),timeout=30)
        from bs4 import BeautifulSoup
        p=BeautifulSoup(r.content,'html.parser')
        print("LIQ landing",r.status_code,[(a.get_text(strip=True)[:40],a.get('href','')[:140]) for a in p.select('a') if 'download' in a.get('href','') or '/files/' in a.get('href','')][:9],[(len(a.text),a.text[:29]) for a in p.select('script') if len(a.text)>4000])
