from bridge import read
from itertools import combinations
from collections import Counter
# Preselected primary contrast: deck vs superstructure. Report all thresholds, no state selection.
for st in ['NY','IL','MI','CA','FL','VA','NC','WI','MN','MO']:
    try:
        data=[read(st,y) for y in range(2018,2025)]
        ids=set.intersection(*map(set,data))
        for th in [4,5]:
            c=Counter()
            for k in ids:
                a,b=[[d[k][v] for d in data] for v in (0,1)]
                if min(a[0],b[0])<=th or max(a[-1],b[-1])>th:continue
                c['base']+=1
                p,q=[next(h for h,t in enumerate(row) if t<=th) for row in (a,b)]
                c['fullA' if p<q else 'fullB' if p>q else 'fullT']+=1
                if any(t>s for row in (a,b) for s,t in zip(row,row[1:])):continue
                c['A' if p<q else 'B' if p>q else 'T']+=1
                p,q=(p+1)//2,(q+1)//2
                c['a' if p<q else 'b' if p>q else 't']+=1
            print('AUDIT confirm',st,len(ids),th,*[c[v] for v in ['base','fullA','fullB','fullT','A','B','T','a','b','t']])
    except Exception as e:print('AUDIT error',st,type(e).__name__)
