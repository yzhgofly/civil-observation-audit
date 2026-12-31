import os,requests,fitz
assert os.getenv('GITHUB_ACTIONS')=='true'
urls=['https://pubs.usgs.gov/of/1989/0087/report.pdf','https://discovery.dundee.ac.uk/ws/files/8807949/geot_2Esip_2E15_2Ep_2E002.pdf','https://wcee.nicee.org/wcee/article/0517.pdf','https://escholarship.org/content/qt4h23r8q4/qt4h23r8q4_noSplash_e10113225a39d680dd31e72cf2cf0f73.pdf','https://www.naturalhazards.govt.nz/assets/Publications-Resources/277-Correlation-of-Pore-Pressure-and-Dissipated-Energy-in-Earthquakes-Field-Verification-compressed.pdf']
def get(i):
    r=requests.get(urls[i],timeout=36)
    print('LIQ source',i,r.status_code,len(r.content))
    r.raise_for_status()
    return fitz.open(stream=r.content,filetype='pdf')
if __name__=='__main__':
    from concurrent.futures import ThreadPoolExecutor
    def inspect(i):
        try:
            d=get(i)
            print('LIQ pages',i,len(d),[(p.number,len(p.get_images()),sum(len(a['items']) for a in p.get_drawings())) for p in d if p.number<50 and (i!=0 or 18<=p.number<=23)])
        except Exception as e:print('LIQ err',i,type(e).__name__)
    list(ThreadPoolExecutor(4).map(inspect,range(len(urls))))
