import os,urllib.request as u,json,collections,itertools,statistics
assert os.getenv('GITHUB_ACTIONS')=='true'
def get(st):
    url='https://api.waterdata.usgs.gov/ogcapi/v0/collections/field-measurements/items?f=json&limit=10000&monitoring_location_id=USGS-'+st
    visits=collections.defaultdict(dict)
    meta=collections.Counter()
    for pg in range(8):
        obj=json.load(u.urlopen(url,timeout=60))
        for f in obj['features']:
            p=f['properties']; code=p['parameter_code']
            if code not in ('00060','00061','00065'): continue
            meta[code,p['unit_of_measure'],p['approval_status']]+=1
            if not p['field_visit_id'] or not p['value'] or str(p['approval_status']).lower() not in ['a','approved']:continue
            try:
                key=(p['field_visit_id'],p['time'][:10])
                d=visits[key]
                k='h' if code=='00065' else 'q'
                if k in d:d['dup']=True
                d[k]=float(p['value'])
            except (ValueError,TypeError):pass
        nxt=next((l['href'] for l in obj['links'] if l['rel']=='next'),None)
        if not nxt:break
        assert nxt.startswith('https://api.waterdata.usgs.gov/')
        url=nxt
    else:raise ValueError('pagination')
    print('AUDIT meta',st,meta.most_common(5))
    return [(int(t[:4]),int(t[5:7]),d['q'],d['h']) for (_,t),d in visits.items() if len(d)==2 and 'h' in d and d.get('q',0)>0]
def match(edges):
    adj=collections.defaultdict(list)
    for i,j in edges:adj[i].append(j)
    owner={}
    def augment(i,seen):
        for j in adj[i]:
            if j in seen:continue
            seen.add(j)
            if j not in owner or augment(owner[j],seen):
                owner[j]=i;return True
        return False
    return sum(augment(i,set()) for i in adj)
def audit(a,b,lo,hi,r,same):
    L=[];H=[]
    for i,(_,m,x,h) in enumerate(a):
        for j,(_,n,y,g) in enumerate(b):
            if same and m!=n:continue
            if max(x,y)>1.25*min(x,y):continue
            if max(x,y)<=lo and x*(1+r)<=y*(1-r):L.append((g-h,i,j))
            if min(x,y)>=hi and y*(1+r)<=x*(1-r):H.append((g-h,i,j))
    if not L or not H:return [len(L),len(H),None]
    # h error 0.10 ft per measurement. minimize cover over allowable offset.
    low=[(round(d+.2,6),i,j) for d,i,j in L]
    high=[(round(d-.2,6),i,j) for d,i,j in H]
    x=min(d for d,i,j in low);y=max(d for d,i,j in high)
    def cost(c):return match([(i,j) for d,i,j in low if d<c]+[(i,j) for d,i,j in high if d>c])
    return [len(L),len(H),round(y-x,3),min(cost(c) for c in sorted({x,y}|{d for d,i,j in low+high if x<d<y}))]
for st in (['07010000','06934500','06893000','06610000','07020500','06818000'] if __name__=='__main__' else []):
    try:
        z=get(st)
        a=[x for x in z if 1980<=x[0]<2000]
        b=[x for x in z if 2005<=x[0]<2025]
        print('AUDIT size',st,len(z),len(a),len(b))
        if min(len(a),len(b))<15:continue
        qs=statistics.quantiles([x[2] for x in a],n=10)
        for r,s in [(0,False),(.05,False),(.05,True)]:
            print('AUDIT gap',st,r,s,audit(a,b,qs[2],qs[6],r,s))
    except Exception as e:print('AUDIT error',st,type(e).__name__,str(e)[:50])
