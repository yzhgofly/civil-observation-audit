from column_schema26 import *
import re
def one(b):
    lines=b.decode('latin1').splitlines()
    j=next(j for j,l in enumerate(lines) if 'time[s]' in l.lower())
    hdr=lines[j].strip().strip(';').split(';')
    dep=np.array([float(re.search(r'([0-9.]+)\s*m',q).group(1)) for q in hdr[1:-1]])
    coef=np.array([float(row.split('/')[-1].strip()) for row in lines[:j] if 'head =' in row.lower()])
    assert len(coef)==len(dep)
    A=np.loadtxt(io.StringIO('\n'.join(lines[j+1:])),delimiter=';',usecols=range(len(hdr)))
    assert np.isfinite(A).all() and np.all(np.diff(A[:,0])>0)
    t=A[:,0];dt=np.median(np.diff(t));P=A[:,1:-1]/coef
    # locally reference each transducer to its pre-event median
    print('LIQ config',dep.tolist(),round(dt,6),round(t[-1],3))
    U=P-np.median(P[t<t[0]+1],axis=0)
    good=dep>=.05
    # first sustained positive pressure rise, tolerate short impulse transient
    z=np.median(U[:,good]/dep[good],axis=1)
    m=max(1,int(round(.04/dt)))
    ix=np.flatnonzero(np.convolve((z>.25).astype(int),np.ones(m,dtype=int),'valid')==m)
    if not len(ix):return print('LIQ no onset',round(z.max(),4))
    a=ix[0]
    if t[a]-t[0]<1.1:return print('LIQ short',t[a])
    U=P-np.median(P[(t>=t[a]-1)&(t<t[a]-.1)],axis=0)
    print('LIQ event',round(t[a],3),'pre',round(np.ptp(np.median(U[(t>=t[a]-1)&(t<t[a]-.1)][:,good]/dep[good],axis=1)),4))
    for mode in [0,1]:
        B=U[:,good]
        if mode:
            if min(dep)>1e-6:continue
            B=B-U[:,[np.argmin(dep)]]
        ratios=B/dep[good]
        for width in [.1,.25]:
            rows=[]
            for sec in [0,1,2,5,10]:
                mask=(t>=t[a]+sec)&(t<t[a]+sec+width)
                rows.append(np.median(ratios[mask],axis=0))
            rows=np.array(rows)
            if not np.isfinite(rows).all():continue
            print('LIQ span',mode,width,len(rows[0]),np.median(rows,axis=1).round(3).tolist(),[(rows>=c).sum(axis=1).tolist() for c in [.5,.75]],int((np.diff(rows,axis=0)>.05).any(0).sum()))
if __name__=='__main__':
    files=inventory()
    with ThreadPoolExecutor(3) as pool:
        for i,b in zip(ids,pool.map(read,[files[i] for i in ids])):
            print('LIQ id',i)
            try:one(b)
            except Exception as e:print('LIQ issue',type(e).__name__,str(e)[:70],next((r for r in b.decode('latin1').splitlines()[:25] if '[V]' in r),''))
