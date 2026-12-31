import os,requests,fitz,re,numpy as np
assert os.getenv('GITHUB_ACTIONS')=='true'
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching as match
def size(e):
    return int(sum(match(csr_matrix(e))>=0)) if e.size else 0
rng=np.random.default_rng(291)
for rep in range(300):
    e=rng.random((11,9))<rng.random()
    mate=match(csr_matrix(e),perm_type='column')
    left=mate<0
    while True:
        right=e[left].any(axis=0)
        new=left|right[mate]
        if np.array_equal(new,left):break
        left=new
    assert all(right[j]==(e[:,j].sum()+size(e[~e[:,j]])>size(e)) for j in range(9))
print('LIQ forced checks 300 passed')
# DOI 10.1007/s10706-021-01781-4, section 3.2 and Fig 12
for url in ['https://repository.tudelft.nl/file/File_dff35d7d-0b64-4108-a9ef-e10b4f1ee278?preview=1','https://link.springer.com/content/pdf/10.1007/s10706-021-01781-4.pdf']:
    try:
        r=requests.get(url,timeout=45)
        r.raise_for_status()
        doc=fitz.open(stream=r.content,filetype='pdf')
        t=' '.join(' '.join(p.get_text() for p in doc).split())
        pair=re.search(r'Case 2 is ([0-9.]+) kPa and Case 4 is ([0-9.]+) kPa',t)
        if not pair:print('LIQ text missing');continue
        wide,narrow=map(float,pair.groups())
        print('LIQ pressure ratio',wide/narrow,'rounding range',(wide-.05)/(narrow+.05),(wide+.05)/(narrow-.05))
        for A in [.1,1,5]:
            for z in [.1,1,5]:
                E=lambda x:-np.expm1(-x)/x
                ratio=E(A+z)/E(A+2*z)
                print('LIQ geometry',A,z,round(ratio,4),round(wide/narrow/ratio,4))
        break
    except Exception as er:print('LIQ source',type(er).__name__)
