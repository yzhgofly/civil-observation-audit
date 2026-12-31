import os,re,requests as r,time,collections
from bs4 import BeautifulSoup
assert os.getenv('GITHUB_ACTIONS')=='true'
base='https://gckc.cbpt.cnki.net/portal/journal/portal/client/'
s=r.get(base+'index',timeout=22).content.decode('utf8')
issues=re.findall(r"guokanTurnPageList\('(202[56])',\s*'(\d+)',\s*'([^']+)','([^']+)'\)",s)
pool={}
for year,month,a,b in sorted(set(issues)):
    seen=set()
    try:
        for pg in range(1,6):
            time.sleep(1.1)
            url=f'{base}paperPage_list?issue={month}&issueId={b}&pageNum={pg}&pageSize=50&year={year}&yearId={a}'
            page=r.get(url,timeout=25)
            page.raise_for_status()
            doc=BeautifulSoup(page.content.decode('utf8'),'html.parser')
            papers=doc.select('h3 a[href*="/paper/"]')
            if not papers:break
            for t in papers:
                p=t.parent.parent.find('p')
                key=t['href'].split('?')[0]
                seen.add(key)
                pool[key]=(year,t.get_text(strip=True),p.get_text(strip=True) if p else '')
            if not any('pageNum='+str(pg+1) in a['href'] for a in doc.select('a[href*="paperPage_list"]')):break
        print('LIQ issue',year,month,len(seen),pg)
    except Exception as e:print('LIQ issue error',year,month,type(e).__name__)
for yr in ['2025','2026']:
    rec=[(t,p) for y,t,p in pool.values() if y==yr]
    print('LIQ journal',yr,len(rec),sum(bool(p) for t,p in rec))
    for i,regex in enumerate(['\u73b0\u573a|\u5de5\u7a0b\u5b9e\u4f8b|\u5b9e\u6d4b|\u5b9e\u9645\u5de5\u7a0b|\u5de5\u7a0b\u6848\u4f8b|\u5de5\u7a0b\u5b9e\u8df5|\u539f\u4f4d|\u76d1\u6d4b\u6570\u636e','\u8bd5\u9a8c|\u6d4b\u8bd5','\u6db2\u5316','\u5730\u9707|\u6297\u9707|\u9707\u5bb3','\u5730\u57fa|\u57fa\u5751|\u6869\u57fa','\u6570\u503c\u6a21\u62df|\u6709\u9650\u5143','\u9a8c\u8bc1|\u5bf9\u6bd4']):
        print('LIQ keywords',i,sum(bool(re.search(regex,t)) for t,p in rec),sum(bool(re.search(regex,t+p)) for t,p in rec))
