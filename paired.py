from inputs import cox
import pyogrio as p, tempfile, pathlib,io,openpyxl as xl
def read(show=False):
    with tempfile.TemporaryDirectory() as f:
        z=cox()
        if show:
            w=xl.load_workbook(io.BytesIO(z.read(next(x for x in z.namelist() if x.endswith('Metadata.xlsx')))),data_only=True,read_only=True)
            for row in list(w.worksheets[1].values)[3:]:
                print('LIQ label',str(row[0]),str(row[1])[:180])
        for name in z.namelist():
            if '.gdb/' in name and '__MACOSX' not in name:z.extract(name,f)
        g=next(pathlib.Path(f).rglob('*.gdb'))
        frames=[]
        for k in ['0910','0211']:
            d=p.read_dataframe(g,layer='CPT_LiqAssess_'+k)
            if show:
                print('LIQ fields',k,d.shape,d.crs)
                for x in d.columns[:-1]:
                    v=d[x]
                    print('LIQ col',x,v.notna().sum(),v.nunique(),v.value_counts().head().to_dict() if v.nunique()<20 else (v.min(),v.max()) if v.dtype.kind in 'fi' else 'id')
            frames.append(d)
        return frames
if __name__=='__main__':read(True)
