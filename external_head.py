from wave_sources import get,urls
urls.extend(['https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication776.pdf','https://www.kiso.co.jp/yoshida/yoshida/publish/P94-47.pdf','https://www.pari.go.jp/PDF/no0718.pdf','https://www.jstage.jst.go.jp/article/sandf1972/29/4/29_4_75/_pdf','https://www.jstage.jst.go.jp/article/jgssp/10/16/10_v10.OS-5-09/_pdf'])
if __name__=='__main__':
    for i,k in [(5,141),(6,25),(7,4),(8,4),(9,3)]:
        try:
            d=get(i)
            print('LIQ layout',i,len(d),[(p.number,len(p.get_drawings()),[(j[2],j[3]) for j in p.get_images()][:2]) for p in [d[z] for z in range(k-2,min(k+3,len(d)))]])
        except Exception as e:print('LIQ error',i,type(e).__name__)
