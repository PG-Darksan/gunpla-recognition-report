"""公開レビューサイトのキットページを低い並列数で取得する（robots.txt の範囲内）。
  python 1_crawl_pages.py <保存先> <sitemap から抜いた URL 一覧> <件数>"""
import re, random, json, sys, time, html
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests, threading
OUT=Path(sys.argv[1]); OUT.mkdir(exist_ok=True)
urls=[u.strip() for u in open(sys.argv[2])]
cats={'hg','mg','rg','pg','seed','00','age','ib','bf'}
pat=re.compile(r'^https://www\.dalong\.net/reviews/([^/]+)/([^/_]+)/\2_p_j\.htm$')
kits=sorted({(m[1],m[2]) for u in urls if (m:=pat.match(u)) and m[1] in cats})
print('candidates',len(kits))
random.Random(20261224).shuffle(kits); kits=kits[:int(sys.argv[3])]
loc=threading.local()
def sess():
    if not hasattr(loc,'s'): loc.s=requests.Session(); loc.s.headers['User-Agent']='Mozilla/5.0 (research; low-rate)'
    return loc.s
def get(k):
    c,s=k; f=OUT/f'{c}__{s}.html'
    if f.exists(): return 1
    for a in range(3):
        try:
            r=sess().get(f'https://www.dalong.net/reviews/{c}/{s}/{s}_p_j.htm',timeout=30)
            if r.status_code==200: f.write_bytes(r.content); return 1
            if r.status_code==404: return 0
        except requests.RequestException: pass
        time.sleep(2*(a+1))
    return 0
t=time.time()
with ThreadPoolExecutor(6) as ex: n=sum(ex.map(get,kits))
print('pages',n,'sec',round(time.time()-t))
