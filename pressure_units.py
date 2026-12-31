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
from scipy.ndimage import gaussian_filter1d
def wave(d,k,u,v,c):
    a=bitmap(d,k)<130
    assert abs(a.shape[0]-4310)<2
    center=round(c*4310/640)
    val=[];tt=np.arange(.2,19.8,.01)
    for j in np.rint(4310/640*(u+(v-u)*tt/20)).astype(int):
        x=np.where(a[j,center-220:center+220])[0]
        val.append(np.median(x)-220 if len(x) else np.nan)
    val=np.array(val)
    ok=np.isfinite(val)
    print('LIQ axis',k,c,round(float(ok.mean()),4),np.round(np.nanpercentile(val,[0,50,100]),1).tolist())
    assert ok.mean()>.88
    return np.interp(tt,tt[ok],val[ok]),tt
def rms(y):return np.mean(y*y)**.5

from scipy.signal import butter,sosfiltfilt
d=get(0)
assert len(d)==115

A={}
for lab,t,p,sl,w,axis in extract(d):
    if lab not in ('P2','P3'):continue
    X=[]
    for a in [p,w]:
        for slope in [sl,0]:
            for smooth in (5,21):
                for lo,hi in [(2,8),(10,12)]:
                    q=median_filter(-a+slope*t,smooth)
                    q-=np.median(q[(t>=lo)&(t<=hi)])
                    X.append(q)
    A[lab]=np.array(X)
from scipy.ndimage import maximum_filter1d as mx,minimum_filter1d as mn
for ratio in [.9,1,1.1]:
    for a,b in [('P2','P3'),('P3','P2')]:
        bounds={i:A[i]*(ratio if i=='P2' else 1.) for i in A}
        g=mn(mn(bounds[a].min(0),7)-mx(bounds[b].max(0),7),11)
        i=np.argmax(np.where((t>13)&(t<60),g,-1e6))
        print('LIQ raw axis',ratio,a,b,round(float(g[i]),3),round(float(t[i]),1))
for mode,idx,ax,windows in [
    ('weak',(23,25),(537,53,533,49),[(2,6),(6,10),(10,14),(14,19)]),
    ('strong',(27,32),(540.5,55,542,58),[(5,11),(13,16),(16.5,18.5),(17,18.5)]),
    ('late',(28,33),(537.5,54,537,53),[(.3,4),(4,10),(10,19)])]:
    if mode!='strong':continue
    for c,cb,gs,gb in ([(156,161,140,82),(370,374,130,76)] if mode=='weak' else [(163,161,210,180),(376,374,190,110)]):
        s,t=wave(d,idx[0],*ax[:2],c)
        b,_=wave(d,idx[1],*ax[2:],cb)
        for loHz,hiHz in [(2,6),(2,5),(3,6)]:
            sos=butter(3,[loHz,hiHz],btype='bandpass',fs=100,output='sos')
            x,y=sosfiltfilt(sos,s),sosfiltfilt(sos,b)
            ratios=[]
            for lo,hi in windows:
                z=[]
                for shift in (-.2,0,.2):
                    m=(t>lo+shift)&(t<hi+shift)
                    z.append(gs*rms(x[m])/(gb*rms(y[m])))
                ratios.append(np.round([min(z),max(z)],2).tolist())
            print('LIQ band',mode,c,loHz,ratios)
