# Public FHWA NBI, reporting years, not exact event times.
import os,urllib.request as u,csv,io,collections
assert os.getenv('GITHUB_ACTIONS')=='true'
def read(st,yr):
    url=f'https://www.fhwa.dot.gov/bridge/nbi/{yr}/delimited/{st}{yr%100}.txt'
    raw=u.urlopen(url,timeout=35).read()
    d=csv.DictReader(io.StringIO(raw.decode('latin1')))
    if not 'STRUCTURE_NUMBER_008' in d.fieldnames:
        print('AUDIT schema',st,yr,len(raw),[s for s in d.fieldnames if 'COND' in s or '008' in s][:6])
        raise ValueError()
    a={}
    for x in d:
        k=x['STRUCTURE_NUMBER_008'].strip()
        r=[x[s].strip() for s in ['DECK_COND_058','SUPERSTRUCTURE_COND_059','SUBSTRUCTURE_COND_060']]
        if all(z.isdigit() and len(z)==1 for z in r):
            a[k]=tuple(map(int,r)) if k not in a else None
    return {k:v for k,v in a.items() if v}
for st in (['PA','OH','TX'] if __name__=='__main__' else []):
    try:
        data=[read(st,y) for y in range(2018,2025)]
        ids=set.intersection(*map(set,data))
        print('AUDIT complete',st,len(ids))
        for th in [4,5]:
            for i,j in [(0,1),(0,2),(1,2)]:
                z=collections.Counter()
                for k in ids:
                    a,b=[[d[k][v] for d in data] for v in (i,j)]
                    if min(a[0],b[0])<=th or max(a[-1],b[-1])>th: continue
                    z['both']+=1
                    if any(t>s for row in (a,b) for s,t in zip(row,row[1:])):continue
                    p,q=[next(h for h,t in enumerate(row) if t<=th) for row in (a,b)]
                    z['A' if p<q else 'B' if p>q else 'tie']+=1
                    p,q=(p+1)//2,(q+1)//2
                    z['A2' if p<q else 'B2' if p>q else 'tie2']+=1
                print('AUDIT pair',st,th,i,j,dict(z))
    except Exception as e:print('AUDIT error',st,type(e).__name__,str(e)[:80])
