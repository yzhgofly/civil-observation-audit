from wave_sources import get,urls,fitz
import numpy as np
urls.append('https://www.jstage.jst.go.jp/article/jgssp/10/16/10_v10.OS-5-09/_pdf')
def bitmap(d,k):
    import io
    from PIL import Image
    return np.array(Image.open(io.BytesIO(d.extract_image(d[k].get_images()[0][0])['image'])).convert('L'))
if __name__=='__main__':
    d=get(0)
    for k in [20,21,22]:
        v=bitmap(d,k)<130
        print("LIQ image",k,v.shape)
        for a in [0,1]:
            p=v.sum(a)
            print("LIQ strips",k,a,[(i,int(p[i])) for i in sorted(np.argsort(-p)[:15])],np.array_split(p,20)[0].shape,[int(t.mean()) for t in np.array_split(p,20)])
    try:
        j=get(5)
        for p in [j[2],j[3]]:
            print("LIQ J",p.number,[(i['width'],i['height']) for i in p.get_image_info()],len(p.get_drawings()),[(len(a['items']),a['color']) for a in p.get_drawings() if len(a['items'])>100][:12])
    except Exception as e:print("LIQ err",str(e)[:30])
