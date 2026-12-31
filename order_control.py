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
for f in [.15,.3,.5,.7,.85]:
    A={}
    for key,seq in R.items():
        times=[next((t[i] for i in np.where(q>=f)[0] if i<len(q)-10 and min(q[i:i+10])>=f),99) for q in seq]
        A[key]=np.round([min(times),max(times)],2).tolist()
    print('LIQ support',f,A)
for mode,idx,ax,windows in [
    ('weak',(23,25),(537,53,533,49),[(2,6),(6,10),(10,14),(14,19)]),
    ('strong',(27,32),(540.5,55,542,58),[(5,12),(13,17),(17,19.7)]),
    ('late',(28,33),(537.5,54,537,53),[(.3,4),(4,10),(10,19)])]:
    for c,cb,gs,gb in ([(156,161,140,82),(370,374,130,76)] if mode=='weak' else [(163,161,210,180),(376,374,190,110)]):
        s,t=wave(d,idx[0],*ax[:2],c)
        b,_=wave(d,idx[1],*ax[2:],cb)
        for loHz,hiHz in [(1,4),(2,6),(.3,1)]:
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
