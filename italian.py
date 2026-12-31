import os,requests,subprocess,re,numpy as np
assert os.getenv('GITHUB_ACTIONS')=='true'
# Minarelli et al. 2022 doi:10.1007/s10518-022-01338-7 Table 1
p=requests.get('https://iris.cnr.it/retrieve/d8992d2c-ce84-4231-995b-6d765780d27c/Minarelli2022_Article_LiquefiedSitesOfThe2012EmiliaE.pdf',timeout=75)
p.raise_for_status()
import fitz
doc=fitz.open(stream=p.content,filetype='pdf')
for k in range(16,24):
    pg=doc[k]
    print('LIQ schema',k,pg.rotation,pg.rect,pg.get_text()[:90].replace('\n',' '),len(pg.get_text('words')))
    if k==18:
        print('LIQ position',[(int(v[0]),int(v[1]),v[4]) for v in pg.get_text('words') if v[4] in ('LPI','LSN','H1','H2','Mw','amax','GWT','Test','Ic')][:20])
