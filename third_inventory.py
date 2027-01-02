import os,requests
assert os.getenv('GITHUB_ACTIONS')=='true'
for doi in ['LDNZR9','FLR3HY','KVAGUH']:
    try:
        a=requests.get("https://entrepot.recherche.data.gouv.fr/api/datasets/:persistentId/",params={'persistentId':'doi:10.57745/'+doi},timeout=25)
        print('LIQ status',doi,a.status_code)
        if a.ok:
            f=a.json()['data']['latestVersion']['files']
            print('LIQ listing',doi,len(f),[(e['dataFile']['id'],e['label'],e['dataFile']['filesize']) for e in f[:12]])
    except Exception as e:print('LIQ exception',type(e).__name__)
for id,v in [('mmkvpf84w3',2),('bj459ydwsn',3)]:
    try:
        r=requests.get("https://data.mendeley.com/public-api/datasets/"+id+"/files?folder_id=root&version="+str(v),headers={"Accept":"application/vnd.mendeley-public-dataset.1+json"},timeout=25)
        print('LIQ files',id,[(e.get("filename"),e.get("size")) for e in r.json()][:15])
        for e in r.json()[:6]:
            if e['size']<30000000 and e['filename'].lower().endswith(('zip','xlsx','csv','.mat','.txt')):
                z=requests.get(e['content_details']['download_url'],timeout=30)
                print('LIQ availability',e['filename'],z.status_code,len(z.content))
    except Exception as e:print('LIQ issue',type(e).__name__)
