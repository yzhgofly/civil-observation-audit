from wave_chart import get,bitmap,np
from scipy.ndimage import median_filter
def extract(d):
    a=bitmap(d,21)<130
    assert a.shape==(4310,3180)
    t=np.arange(0.5,96.1,0.1)
    for lab,center,tick in zip(['P6','P5','P3','P2','P1'],[680,1197,1667,2102,2582],[805,1265,1720,2180,2640]):
        xt=[];yt=[]
        for i in range(2,99):
            row=round(3557-32.67*i)
            yy,xx=np.where(a[row-9:row+10,tick-37:tick+36])
            if len(xx)>50:
                xt.append(np.median(xx)+tick-37);yt.append(np.median(yy)+row-9)
            else:
                xt.append(np.nan);yt.append(np.nan)
        k=np.arange(2,99);ok=np.isfinite(xt)
        assert ok.sum()>85
        skew=np.polyfit(k[ok],np.asarray(xt)[ok],1)
        axis=np.polyfit(k[ok],np.asarray(yt)[ok],1)
        def track(w):
            p=[]
            for y in np.rint(np.polyval(axis,t)).astype(int):
                v,x=np.where(a[y-w:y+w+1,center-123:tick-50])
                p.append(np.median(x) if len(x) else np.nan)
            p=np.array(p);ok=np.isfinite(p)
            assert ok.mean()>.95
            return np.interp(t,t[ok],p[ok])
        p=track(3)
        yield lab,t,p,skew[0],track(6),axis
def norm(t,p,sl,s=9,end=90):
    q=median_filter(-p+sl*t,s)
    q-=np.median(q[(t>=2)&(t<=8)])
    b=np.median(q[(t>end-9)&(t<=end)])
    return q/b,b
if __name__=='__main__':
    d=get(0)
    for lab,t,p,sl,w,axis in extract(d):
        q,b=norm(t,p,sl)
        print("LIQ geometry",lab,axis.round(3).tolist(),round(float(sl),4),round(float(b),2),round(float(np.ptp(p)),1),round(float(np.median(abs(w-p))),2))
        if lab=='P6':continue
        for a in [.15,.3,.5,.7,.85]:
            times=[]
            for y in (p,w):
                for sk in (sl,0):
                    for m in (5,11,21):
                        for end in (80,95):
                            z,_=norm(t,y,sk,m,end)
                            times.append(next((t[i] for i in np.where(z>=a)[0] if i<len(z)-10 and min(z[i:i+10])>=a),99))
            print("LIQ time",lab,a,np.round([min(times),np.median(times),max(times)],2).tolist())
        print("LIQ fractions",lab,[round(float(np.median(q[abs(t-u)<1])),2) for u in [15,20,25,35,55,75]])
