"""manifest.json の写真を取得する。 python 4_crawl_images.py <保存先>"""
import json,sys,time,threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
OUT=Path(sys.argv[1]); OUT.mkdir(exist_ok=True); R=json.load(open('manifest.json'))['rows']; loc=threading.local()
def get(r):
    f=OUT/r['file']
    if f.exists(): return 1
    if not hasattr(loc,'s'): loc.s=requests.Session(); loc.s.headers['User-Agent']='Mozilla/5.0 (research; low-rate)'
    for a in range(3):
        try:
            x=loc.s.get(r['url'],timeout=30)
            if x.status_code==200 and x.content[:2]==b'\xff\xd8': f.write_bytes(x.content); return 1
            if x.status_code==404: return 0
        except requests.RequestException: pass
        time.sleep(2*(a+1))
    return 0
t=time.time()
with ThreadPoolExecutor(6) as ex: n=sum(ex.map(get,R))
print('ok',n,'of',len(R),'sec',round(time.time()-t),flush=True)
