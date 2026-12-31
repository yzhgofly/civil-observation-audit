import os,requests as r
from bs4 import BeautifulSoup
assert os.getenv('GITHUB_ACTIONS')=='true'
urls=['https://www.geocasehistoriesjournal.org/issues/volume-6-3/liquefaction-ejecta-case-histories-for-2010-11-canterbury-earthquakes','https://doi.org/10.17603/ds2-tygh-ht91','https://zenodo.org/api/records/4391461','https://gckc.cbpt.cnki.net/portal/journal/portal/client/guokan_list?year=2025&issue=06','https://api.datacite.org/dois/10.17603/ds2-tygh-ht91']
for url in urls:
    try:
        p=r.get(url,timeout=25);s=BeautifulSoup(p.content,'html.parser') if 'json' not in p.headers.get('Content-Type','') else None
        print('LIQ',p.status_code,p.url.split('?')[0],len(p.content),s.title.get_text(strip=True)[:80] if s and s.title else None)
        if s:print('LIQ links',[(x.get('href','')[:150]) for x in s.select('a') if 'download' in x.text.lower() or 'data' in x.text.lower()][:8],len(s.select('a[href*="/paper/"]')))
        elif 'zenodo' in url:print('LIQ files',[(x['key'],x['size']) for x in p.json()['files']])
        elif 'datacite' in url:print('LIQ data',p.json()['data']['attributes']['url'])
    except Exception as e:print('LIQ err',type(e).__name__)
