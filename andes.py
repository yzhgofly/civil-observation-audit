import os,requests,fitz,shutil
assert os.getenv('GITHUB_ACTIONS')=='true'
def pdf():
    u='https://iris.unimore.it/bitstream/11380/1207910/2/Salocchi%20et%20al%202020%20pre_print%20.pdf'
    p=requests.get(u,timeout=60)
    print('LIQ source',p.status_code,p.headers.get('Content-Type'),shutil.which('tesseract'))
    p.raise_for_status()
    return fitz.open(stream=p.content,filetype='pdf')
if __name__=='__main__':
    d=pdf()
    for pg in d:
        print('LIQ schema',pg.number,len(pg.get_text()),len(pg.get_drawings()),[(t[2],t[3]) for t in pg.get_images()][:4])
