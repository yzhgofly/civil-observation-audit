import os,re,requests as r,time,collections
from bs4 import BeautifulSoup
assert os.getenv('GITHUB_ACTIONS')=='true'
base='https://gckc.cbpt.cnki.net/portal/journal/portal/client/'
s=r.get(base+'index',timeout=22).content.decode('utf8')
issues=re.findall(r"guokanTurnPageList\('(202[56])',\s*'(\d+)',\s*'([^']+)','([^']+)'\)",s)
print('LIQ issues',len(issues))
for year,month,a,b in issues:
    try:
        time.sleep(1.2)
        url=f'{base}guokan_list?year={year}&issue={month}&yearId={a}&issueId={b}'
        p=r.get(url,timeout=20)
        doc=BeautifulSoup(p.content.decode('utf8'),'html.parser')
        papers=doc.select('h3 a[href*="/paper/"]')
        if not papers: print('LIQ missing',year,month,p.status_code); continue
        if year+month==''.join(issues[0][:2]):print('LIQ structure',[(x.name,x.get('class')) for x in papers[0].parent.parent.find_all(limit=14)])
        titles=[x.get_text(strip=True) for x in papers]
        print('LIQ issue',year,month,len(titles),len(doc.select('p')),len(doc.select('h2')),len(doc.select('h4')),len([x for x in titles if re.search('液化|地震|抗震|砂土|喷砂|震害',x)]))
    except Exception as e:print('LIQ issue err',year,month,type(e).__name__)
