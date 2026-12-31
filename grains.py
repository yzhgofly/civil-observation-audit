from andes import pdf
import numpy as np, re,pytesseract
from PIL import Image,ImageOps
from scipy.optimize import linprog
def read():
    d=pdf()
    im=Image.open(__import__('io').BytesIO(d.extract_image(d[12].get_images()[1][0])['image'])).convert('L')
    print('LIQ image',im.size,d[12].get_image_rects(d[12].get_images()[1][0]))
    rect=d[12].get_image_rects(d[12].get_images()[1][0])[0]
    def cell(i,j):
        cx=[365,462,558,645,733,843,946,1032,1117,1202,1287][j]
        cy=round(62.5+i*25.58)
        return im.crop((cx-32,cy-11,cx+32,cy+11)).resize((168,56))
    from scipy.ndimage import label,find_objects
    def glyphs(i,j):
        a=np.asarray(cell(i,j))<150
        k,n=label(a,np.ones((3,3)))
        boxes=sorted([q for q in find_objects(k) if q[0].stop-q[0].start>=24 and q[1].stop-q[1].start>=5],key=lambda q:q[1].start)
        return [np.asarray(Image.fromarray((a[q]*255).astype('uint8')).resize((18,28)))/255 for q in boxes]
    # calibration glyph locations from Salocchi et al. (2020), table 2
    refs=[(1,0,1),(1,0,0),(1,3,0),(2,0,1),(3,0,0),(8,1,0),(3,5,0),(1,1,1),(8,0,0),(6,9,1)]
    refs[-1]=(8,8,0)
    bank=np.array([glyphs(i,j)[d] for i,j,d in refs])
    V=np.zeros((23,11));errors=[]
    for i in range(23):
        for j in range(11):
            gs=glyphs(i,j)
            if len(gs) not in (2,3):errors.append((i,j,len(gs)));continue
            v=0
            for glyph in gs:
                diff=((bank-glyph)**2).mean((1,2))
                v=10*v+int(np.argmin(diff))
            V[i,j]=v/10
    print('LIQ errors',len(errors),errors[:6])
    print('LIQ checks',V.sum(0).round(2).tolist(),np.argwhere(~np.isin(np.round(V*10)%10,[0,3,7])).tolist()[:12])
    assert not errors and abs(V.sum(0)-100).max()<.5
    return V
if __name__=='__main__':read()
