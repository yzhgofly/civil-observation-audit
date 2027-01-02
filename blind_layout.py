from drain_schema import read
import requests
print('LIQ files',[e['key'] for e in requests.get('https://zenodo.org/api/records/1281598',timeout=40).json()['files']])
for name,w in read(['03','07','16','17','18','19']):
    print('LIQ workbook',name,w.sheetnames)
    for sheet in w:
        for j,row in enumerate(sheet.iter_rows(max_row=23,values_only=True)):
            if j==21 or any('ppt' in str(s).lower() for s in row):
                print('LIQ layout',name,j,[s for s in row if isinstance(s,str)][:36])
