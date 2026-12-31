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
        x=np.where(a[j,center-263:center+263])[0]
        val.append(np.median(x)-263 if len(x) else np.nan)
    val=np.array(val)
    ok=np.isfinite(val)
    print('LIQ axis',k,c,round(float(ok.mean()),4),np.round(np.nanpercentile(val,[0,50,100]),1).tolist())
    assert ok.mean()>.88
    return np.interp(tt,tt[ok],val[ok]),tt
def rms(y):return np.mean(y*y)**.5

from scipy.signal import butter,sosfiltfilt
d=get(0)
assert len(d)==115
R={}
for lab,t,p,sl,w,axis in extract(d):
    if lab=='P6':continue
    seq=[]
    for a in [p,w]:
        for slope in [sl,0]:
            for smooth in (5,21):
                for B in [(2,8),(10,12)]:
                    for E in [(70,80),(85,95)]:
                        q=median_filter(-a+slope*t,smooth)
                        avg=lambda lo,hi:np.median(q[(t>=lo)&(t<=hi)])
                        q-=avg(*B)
                        q/=avg(*E)
                        seq.append(q)
    R[lab]=np.array(seq)
    print('LIQ increments',lab,[(lo,hi,np.round(np.percentile([np.median(q[abs(t-hi)<1])-np.median(q[abs(t-lo)<1]) for q in seq],[0,50,100]),3).tolist()) for lo,hi in [(15,20),(20,35),(25,55),(35,75)]])
assert len(R)==4
# If two normalized signals maintain a fixed order, a simultaneous uniform
# error per channel of at least half the smaller opposite robust gap is needed.
import itertools
for jitter in (0,.3,1.0):
    from scipy.ndimage import minimum_filter1d, maximum_filter1d
    k=2*round(jitter*10)+1
    upper={key:maximum_filter1d(M.max(0),size=k) for key,M in R.items()}
    lower={key:minimum_filter1d(M.min(0),size=k) for key,M in R.items()}
    mask=(t>13)&(t<60)
    for a,b in itertools.combinations(sorted(R),2):
        def bound(a,b):
            g=minimum_filter1d(lower[a]-upper[b],size=11)
            i=np.argmax(np.where(mask,g,-999))
            return np.round([g[i],t[i]],4).tolist()
        m,n=bound(a,b),bound(b,a)
        print("LIQ gap",jitter,a,b,m,n,max(0,min(m[0],n[0]))/2)
