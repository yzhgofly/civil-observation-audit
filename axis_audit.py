from wave_chart import get,fitz,np
def bitmap(d,k):
    p=d[k];pix=p.get_pixmap(matrix=fitz.Matrix(4310/p.rect.height,4310/p.rect.height),colorspace=fitz.csGRAY)
    print("LIQ size",k,pix.width,pix.height)
    return np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width)
from scipy.ndimage import median_filter
from scipy.ndimage import gaussian_filter1d
def wave(d,k,u,v,c):
    a=bitmap(d,k)<130
    assert abs(a.shape[0]-4310)<2
    center=round(c*4310/640)
    val=[];tt=np.arange(.2,19.8,.01)
    for j in np.rint(4310/640*(u+(v-u)*tt/20)).astype(int):
        x=np.where(a[j,center-W:center+W])[0]
        val.append(np.median(x)-W if len(x) else np.nan)
    val=np.array(val)
    ok=np.isfinite(val)
    assert ok.mean()>.88
    return np.interp(tt,tt[ok],val[ok]),tt
def rms(y):return np.mean(y*y)**.5

from scipy.signal import butter,sosfiltfilt
d=get(0)
assert len(d)==115
for W in (210,220,228):
 for mode,idx,ax,windows in [
    ('weak',(23,25),(537,53,533,49),[(2,6),(6,10),(10,14),(14,19)]),
    ('strong',(27,32),(540.5,55,542,58),[(5,12),(13,17),(17,19.7)]),
    ('late',(28,33),(537.5,54,537,53),[(.3,4),(4,10),(10,19)])]:
    if mode=='late':continue
    for c,cb,gs,gb in ([(156,161,140,82),(370,374,130,76)] if mode=='weak' else [(163,161,210,180),(376,374,190,110)]):
        s,t=wave(d,idx[0],*ax[:2],c)
        b,_=wave(d,idx[1],*ax[2:],cb)
        for loHz,hiHz in [(1,4),(2,6),(.5,1.5)]:
            sos=butter(3,[loHz,hiHz],btype='bandpass',fs=100,output='sos')
            x,y=sosfiltfilt(sos,s),sosfiltfilt(sos,b)
            ratios=[]
            for lo,hi in windows:
                z=[]
                for shift in (-.2,0,.2):
                    m=(t>lo+shift)&(t<hi+shift)
                    z.append(gs*rms(x[m])/(gb*rms(y[m])))
                ratios.append(np.round([min(z),max(z)],2).tolist())
            print('LIQ band',W,mode,c,loHz,ratios)
