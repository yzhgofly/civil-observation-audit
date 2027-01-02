from well_public import archive
import numpy as np,io
z=archive()
def load(j,n):
    key=next(i for i in z.namelist() if i.endswith(f"Data Set S{j}.txt"))
    b=z.read(key)
    s=b.decode('utf-16' if b.startswith(b'\xff\xfe') else 'latin1')
    r=s.splitlines()
    if j in [1,25,49]:
        print("LIQ header",j,r[0][:130],list(map(len,r[1].split()[:2])),r[1].split()[1][:14])
    a=np.loadtxt(io.StringIO(s),skiprows=1,usecols=range(2,n+2))
    def sec(t):
        h,m,s=t.split(':')
        return int(h)*3600+int(m)*60+float(s)
    def ts(row):return row.split()[1]
    try:
        start=sec(ts(r[1]));end=sec(ts(r[len(a)]))
        duration=(end-start)%86400
    except Exception:start=-1;duration=-1
    return start,duration,a
stats=[]
for i in range(1,25):
    try:
        t,dt,P=load(i,9);u,du,A=load(i+24,5);w,dw,W=load(i+48,3)
        if min(t,u,w)<0:print('LIQ bad clock',i);continue
        mismatch=(u-t+43200)%86400-43200
        print('LIQ timing',i,len(P),len(A),len(W),round(dt,2),round(du,2),round(dw,2),mismatch,round((w-t+43200)%86400-43200,2))
        assert np.isfinite(P).all() and np.isfinite(A).all()
        if abs(dt-len(P)/256)>2 or abs(du-len(A)/256)>2:continue
        def avg(a):
            return a[:len(a)//256*256].reshape(-1,256,a.shape[1]).mean(1)
        event=A[:len(A)//256*256].reshape(-1,256,5).std(axis=1)
        event=np.maximum(event-np.median(event[:15],axis=0),0)
        energy=(event**2).sum(axis=1)
        if energy.sum()==0:continue
        tc=int(round(mismatch))+np.searchsorted(energy.cumsum(),.99*energy.sum())+1
        Y=avg(P)
        if tc<20 or tc+25>len(Y):
            print("LIQ windowout",i,tc,len(Y));continue
        # baseline and clock shift sensitivity
        H=Y-np.median(Y[:15],axis=0)
        noise=np.ptp(H[:15],axis=0)
        scale=np.max(abs(H[:tc]),axis=0)
        slope=(np.median(Y[10:15],axis=0)-np.median(Y[:5],axis=0))/10
        drift=H-(np.arange(len(Y))-7)[:,None]*slope
        for frac in [.02,.05,.1]:
            tol=np.maximum(noise,frac*scale)
            ok=scale>5*noise
            def check(delay,B):
                a=B[tc+delay:tc+delay+20].reshape(4,5,9).mean(1)
                return np.logical_or.reduce([(a[j]-a[l]>tol)&(a[l]>noise) for j in range(1,4) for l in range(j)])
            raw=np.logical_and.reduce([check(k,H) for k in [-2,0,2]])
            robust=raw & np.logical_and.reduce([check(k,drift) for k in [-2,0,2]])
            stats.append([frac,i,int(ok.sum()),int((ok&raw).sum()),int((ok&robust).sum())])
    except Exception as e:print('LIQ issue',i,type(e).__name__,str(e)[:65])
for f in [.02,.05,.1]:
    V=np.array([row[1:] for row in stats if row[0]==f])
    if len(V):print('LIQ check',f,len(V),V[:,1:].sum(0).tolist(),int((V[:,2]>0).sum()),int((V[:,3]>0).sum()))

