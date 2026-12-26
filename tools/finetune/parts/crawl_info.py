import re,time,threading,random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests
OUT=Path('dl_info'); OUT.mkdir(exist_ok=True); p=re.compile(r'^https://www\.dalong\.net/reviews/([^/]+)/([^/_]+)/\2_p_j\.htm$')
K=sorted({(m[1],m[2]) for u in open('urls.txt') if (m:=p.match(u.strip())) and m[1] in {'hg','rg','seed','00','age','ib','bf','mg'}}); loc=threading.local()
def get(k):
    c,s=k; f=OUT/f'{c}__{s}.html'
    if f.exists(): return 1
    if not hasattr(loc,'s'): loc.s=requests.Session(); loc.s.headers['User-Agent']='Mozilla/5.0 (research; low-rate)'
    for a in range(3):
        try:
            r=loc.s.get(f'https://www.dalong.net/reviews/{c}/{s}/{s}_i_j.htm',timeout=30)
            if r.status_code==200: f.write_bytes(r.content); return 1
            if r.status_code==404: return 0
        except requests.RequestException: pass
        time.sleep(2*(a+1))
    return 0
with ThreadPoolExecutor(3) as ex: print(sum(ex.map(get,K)),len(K))
