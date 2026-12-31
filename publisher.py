import os,requests,subprocess,re,numpy as np
assert os.getenv('GITHUB_ACTIONS')=='true'
# Minarelli et al. 2022 doi:10.1007/s10518-022-01338-7 Table 1
from bs4 import BeautifulSoup
r=requests.get('https://link.springer.com/article/10.1007/s10518-022-01338-7/tables/1',timeout=40)
print('LIQ publisher table',r.status_code)
if r.ok:
    for tab in BeautifulSoup(r.content,'html.parser').select('table'):
        print('LIQ headings',len(tab.select('tr')),[x.get_text(strip=True)[:30] for x in tab.select('thead th')][:34])
p=requests.get('https://link.springer.com/content/pdf/10.1007/s10518-022-01338-7.pdf',timeout=75)
p.raise_for_status()
import fitz
doc=fitz.open(stream=p.content,filetype='pdf')
for k in range(16,24):
    pg=doc[k]
    print('LIQ schema',k,pg.rotation,pg.rect,pg.get_text()[:90].replace('\n',' '),len(pg.get_text('words')))
    if k==18:
        print('LIQ position',[(int(v[0]),int(v[1]),v[4]) for v in pg.get_text('words') if v[4] in ('LPI','LSN','H1','H2','Mw','amax','GWT','Test','Ic')][:20])
