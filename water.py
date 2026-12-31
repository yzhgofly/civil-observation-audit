import os,urllib.request as u,json
assert os.getenv("GITHUB_ACTIONS")=="true"
base='https://api.waterdata.usgs.gov/ogcapi/v0/collections/'
def get(url):
    with u.urlopen(url,timeout=45) as f:return f.read()
for k in ['field-measurements','channel-measurements','field-measurements-metadata']:
    try:
        raw=json.loads(get(base+k+'/items?f=json&monitoring_location_id=USGS-07010000&limit=5'))
        print('AUDIT source',k,raw.get('numberMatched'),list(raw['features'][0]['properties']))
    except Exception as e:print('AUDIT probe',k,type(e).__name__,str(e)[:65])
try:
    z=get('https://waterdata.usgs.gov/nwis/measurements?site_no=07010000&agency_cd=USGS&format=rdb_expanded')
    print('AUDIT legacy',len(z),next((x for x in z.splitlines() if x.startswith(b'agency_cd')),None))
except Exception as e:print('AUDIT legacy',type(e).__name__)
