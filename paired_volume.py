import os,fitz,requests,re,numpy as np
assert os.getenv('GITHUB_ACTIONS')=='true'
url='https://rosap.ntl.bts.gov/view/dot/66341/dot_66341_DS1.pdf'
a=requests.get(url,timeout=70)
print('LIQ pdf',a.status_code,len(a.content))
a.raise_for_status()
doc=fitz.open(stream=a.content,filetype='pdf')
tables=[]
for page in [92,141]:
    words=doc[page-1].get_text("words")
    result=[]
    for x,y,_,_,z,*_ in words:
        if page==92 and y<400: continue
        if not re.fullmatch(r'0\.(05|10?|20?)',z):continue
        row=sorted((w[0],float(w[4])) for w in words if w[0]>x+10 and abs(w[1]-y)<4 and re.fullmatch(r'\d+\.?\d*',w[4]))
        if len(row)==3: result.append((y,[t[1] for t in row]))
    print("LIQ parsed",page,len(result))
    if len(result)!=(8 if page==92 else 9):
        print("LIQ layout",page,[(round(w[0]),round(w[1]),re.sub(r'\d','N',w[4])) for w in words if w[1]>400 and re.fullmatch(r'\d+\.\d+',w[4])][-40:])
        continue
    t=np.array([a[1] for a in sorted(result)])
    assert np.allclose(t[-1],([1.08,1.19,1.02] if page==92 else [.78,1.29,1.15]))
    assert np.allclose(t[0],([1.80,2.03,1.94] if page==92 else [1.74,1.83,2.14]))
    tables.append(t)
    for col in [0,1]:
        err=t[:,col]-t[:,2]
        print("LIQ water",page,col,np.round([err.mean(),abs(err).mean(),max(abs(err)),(abs(err)/t[:,2]).mean()],5).tolist())
assert len(tables)==2
for col in [0,1]:
    e=[abs(t[:,col]-t[:,2]) for t in tables]
    print("LIQ heldout",col,(e[1]>e[0].max()+1e-8).sum(),len(e[1]))
