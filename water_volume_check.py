import os,fitz,requests,re,numpy as np
assert os.getenv('GITHUB_ACTIONS')=='true'
url='https://rosap.ntl.bts.gov/view/dot/66341/dot_66341_DS1.pdf'
a=requests.get(url,timeout=70)
print('LIQ pdf',a.status_code,len(a.content))
a.raise_for_status()
doc=fitz.open(stream=a.content,filetype='pdf')
for pg in doc:
    s=pg.get_text()
    if 'sondex' not in s.lower() or 'water volume' not in s.lower():continue
    rows=re.findall(r'(?i)Round\s*[123]\s+0\.\d+\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)',s)
    print('LIQ section',pg.number+1,len(rows))
    if rows:
        x=np.array(rows,float)
        for col in [0,1]:
            err=x[:,col]-x[:,2]
            print('LIQ comparison',pg.number+1,col,np.round([err.mean(),abs(err).mean(),abs(err).max(),np.mean(abs(err)/x[:,2])],5).tolist())
    elif 'average' in s.lower():
        print('LIQ structure',re.sub(r'[0-9]+','N',s.lower().split('water volume')[-1])[:145].replace('\n',' '))
