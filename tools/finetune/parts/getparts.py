import re,html,sys,os,requests,time
from concurrent.futures import ThreadPoolExecutor
s=requests.Session(); s.headers['User-Agent']='Mozilla/5.0 (research; low-rate)'; os.makedirs('parts_raw',exist_ok=True); J=[]
for k in sys.argv[1:]:
    c,n=k.split('__'); t=open(f'dl_info/{k}.html',encoding='utf-8',errors='replace').read()
    for a,b in re.findall(r'<a href="(p/[^"]+)"[^>]*data-caption="([^"]*)"',t):
        if re.search(r'_r\d+\.jpg$|_j_\w+\.jpg$',a): J.append((f'https://www.dalong.net/reviews/{c}/{n}/{a}',f'parts_raw/{k}__{a[2:]}'))
def g(j):
    if os.path.exists(j[1]): return
    r=s.get(j[0],timeout=30); r.status_code==200 and open(j[1],'wb').write(r.content)
with ThreadPoolExecutor(3) as ex: list(ex.map(g,J))
from PIL import Image
for _,f in J: print(f,Image.open(f).size if os.path.exists(f) else None)
