import os,requests
assert os.getenv('GITHUB_ACTIONS')=='true'
base="https://data.mendeley.com/public-api/datasets/"
def req(path):
    r=requests.get(base+path,headers={'Accept':'application/vnd.mendeley-public-dataset.1+json'},timeout=40)
    r.raise_for_status()
    return r.json()
if __name__=='__main__':
    for key,v in [('mmkvpf84w3',2),('bj459ydwsn',1),('c9s9zjxy9v',1)]:
        try:
            d=req(key+'/versions/'+str(v))
            print('LIQ entry',key,list(d),str(d.get('licence'))[:100])
            print('LIQ tree',key,[(x.get('name'),x.get('id')) for x in d.get('folders',[])[:12]])
            print('LIQ files',key,[(x.get('filename'),x.get('content_details',{}).get('size')) for x in d.get('files',[])[:16]])
        except Exception as e:print('LIQ failure',key,str(e)[:120])
