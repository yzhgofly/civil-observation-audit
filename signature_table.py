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
    canvas=Image.new('L',(11*220,23*92),255)
    for i in range(23):
        for j in range(11):canvas.paste(cell(i,j),(220*j+25,92*i+12))
    V=np.full((23,11),np.nan)
    for psm in [6,11]:
        out=pytesseract.image_to_data(canvas,config='--psm '+str(psm)+' -c tessedit_char_whitelist=0123456789,.',output_type=pytesseract.Output.DICT)
        for n,t in enumerate(out['text']):
            num=re.sub('[^0-9]','',t)
            if len(num) in (2,3):
                i=out['top'][n]//92;j=out['left'][n]//220
                if np.isnan(V[i,j]):V[i,j]=int(num)/10
        print('LIQ ocr',psm,np.isnan(V).sum(),np.nansum(V,axis=0).round(1).tolist(),np.argwhere(np.isnan(V))[:12].tolist(),np.nansum(V[15]))
    print('LIQ invalid',np.argwhere(~np.isin(np.round(V*10)%10,[0,3,7])).tolist()[:20])
    print('LIQ bio',np.nanmin(V[15,:8]),np.nanmax(V[15,:8]),np.nanmin(V[15,8:]),np.nanmax(V[15,8:]))
    return V
if __name__=='__main__':read()
