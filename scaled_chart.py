from wave_chart import get,fitz,np
def bitmap(d,k):
    p=d[k];pix=p.get_pixmap(matrix=fitz.Matrix(4310/p.rect.height,4310/p.rect.height),colorspace=fitz.csGRAY)
    print("LIQ size",k,pix.width,pix.height)
    return np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width)
from scipy.ndimage import median_filter
def extract(d):
    a=bitmap(d,21)<130
    assert abs(a.shape[0]-4310)<2
    t=np.arange(0.5,96.1,0.1)
    for lab,center,tick in zip(['P6','P5','P3','P2','P1'],[680,1197,1667,2102,2582],[805,1265,1720,2180,2640]):
        xt=[];yt=[]
        for i in range(2,99):
            row=round(3557-32.67*i)
            yy,xx=np.where(a[row-14:row+15,tick-37:tick+36])
            if len(xx)>24:
                xt.append(np.median(xx)+tick-37);yt.append(np.median(yy)+row-14)
            else:
                xt.append(np.nan);yt.append(np.nan)
        k=np.arange(2,99);ok=np.isfinite(xt)
        print('LIQ ticks',lab,int(ok.sum()))
        if ok.sum()<72:continue
        skew=np.polyfit(k[ok],np.asarray(xt)[ok],1)
        axis=np.polyfit(k[ok],np.asarray(yt)[ok],1)
        def track(w):
            p=[]
            for y in np.rint(np.polyval(axis,t)).astype(int):
                v,x=np.where(a[y-w:y+w+1,center-112:tick-43])
                p.append(np.median(x) if len(x) else np.nan)
            p=np.array(p);ok=np.isfinite(p)
            print('LIQ coverage',lab,round(float(ok.mean()),3));assert ok.mean()>.9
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

from scipy.ndimage import gaussian_filter1d
def wave(d,k,u,v,c):
    a=bitmap(d,k)<130
    assert abs(a.shape[0]-4310)<2
    center=round(c*4310/640)
    val=[];tt=np.arange(.2,19.8,.01)
    for j in np.rint(4310/640*(u+(v-u)*tt/20)).astype(int):
        x=np.where(a[j,center-225:center+225])[0]
        val.append(np.median(x)-225 if len(x) else np.nan)
    val=np.array(val)
    ok=np.isfinite(val)
    print('LIQ axis',k,c,round(float(ok.mean()),4),np.round(np.nanpercentile(val,[0,50,100]),1).tolist())
    assert ok.mean()>.88
    return np.interp(tt,tt[ok],val[ok]),tt
def rms(y):return np.mean(y*y)**.5
for c,gs,gb in [(163,210,180),(376,190,110)]:
    for k,j,us,vs,ub,vb in [(27,32,540.5,55,542,58),(28,33,537.5,54,537,53)]:
        s,t=wave(d,k,us,vs,c)
        b,_=wave(d,j,ub,vb,c)
        windows=[(5,12),(13,17),(17,19.7)] if k==27 else [(.25,4),(4,10),(10,19)]
        for lo,hi in windows:
            for g in [0,5,10]:
                sub=lambda x:x-gaussian_filter1d(x,g) if g else x
                z=[]
                for shift in [-.1,0,.1]:
                    m=(t>=lo+shift)&(t<hi+shift)
                    y=sub(s)[m];x=sub(b)[m]
                    z.append(gs*rms(y-y.mean())/(gb*rms(x-x.mean())))
                print('LIQ ratio',c,k,lo,g,np.round(z,3).tolist())
