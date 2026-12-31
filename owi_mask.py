from external_head import get
import fitz
import numpy as np
def data():
    d=get(5);p=d[141]
    pix=p.get_pixmap(matrix=fitz.Matrix(3120/p.rect.height,3120/p.rect.height),colorspace=fitz.csGRAY)
    a=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width)
    assert abs(pix.width/3-801)<3
    t=np.arange(.5,39.51,.05)
    for z,base,maxhead in [(6,566,90),(14,803,142)]:
        curves=[]
        for lim in [100,160]:
            for shift in [-.1,0,.1]:
                for w in [1,3,5]:
                    v=[]
                    for x in np.rint(3*(181+11.625*(t+shift))).astype(int):
                        y=np.flatnonzero(np.any(a[(base-int(1.2*maxhead))*3:(base+15)*3,x-w:x+w+1]<lim,axis=1))
                        h=(int(1.2*maxhead)-y/3)/1.2
                        s=t[len(v)]
                        if s>4.8:
                            top=(59 if s<7.4 else 39) if z==6 else (123 if s<7.4 else 99)
                            h=h[(h>(4 if z==6 else 38))&(h<top)]
                        elif s<3.8:h=h[h<30]
                        v.append(np.median(h) if len(h) else np.nan)
                    v=np.array(v); ok=np.isfinite(v)
                    assert ok.mean()>.94 and ok[(t>1.9)&(t<3.1)|(t>5.4)&(t<6.6)].all()
                    v=np.interp(t,t[ok],v[ok])
                    curves.append(v-np.median(v[t<3]))
        yield z,t,np.array(curves)
if __name__=='__main__':
    for z,t,X in data():
        print("LIQ peaks",z,np.percentile(X[:,(t>=4)&(t<6.5)].max(1),[0,50,100]).round(2).tolist())
        for lo,hi in [(2,3),(5.5,6.5),(10,12),(20,22),(30,32),(36,38)]:
            a=np.median(X[:,(t>=lo)&(t<=hi)],axis=1)
            print('LIQ interval',z,lo,hi,np.percentile(a,[0,50,100]).round(2).tolist())
        for lo,hi in [(2.5,6),(2.5,11),(6,21),(11,31),(21,37)]:
            yy=lambda k:np.median(X[:,abs(t-k)<=.5],axis=1)
            delta=(yy(hi)-yy(lo))/100
            print('LIQ head',z,lo,hi,np.percentile(delta,[0,50,100]).round(4).tolist(),'slope',round(float(delta.min()/(hi-lo)),4))

        # Illustration only: common missing reservoir head cap and extra endpoint error.
        for err in [0,.05,.1]:
            start=np.max(X[:,abs(t-2.5)<=.5])/100+err
            end=np.min(X[:,abs(t-6)<=.5])/100-err
            m=np.min(np.median(X[:,abs(t-6)<=.5],axis=1))/100-err
            print('LIQ site limit',z,err,round(start,4),round(end,4),round(m,4),[round(float(max(0,np.log((H-start)/(H-m))/4.5)),5) for H in [2,5,10]])
