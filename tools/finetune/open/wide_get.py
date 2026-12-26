"""広い参照棚の写真を集める：対象の分類の全製品から、全身写真を3枚ずつ（足りなければ、ポーズ→その他→アップの順で補う）。 wide_get.py <kits_wide.json> <保存先>"""
import json,sys,time,threading,os
from concurrent.futures import ThreadPoolExecutor
import requests
K=json.load(open(sys.argv[1])); OUT=sys.argv[2]; loc=threading.local(); rank={'view':0,'pose':1,'other':2,'close':3}; W={}
for k in K:
    im=sorted((x for x in k['imgs'] if x[1] in rank),key=lambda x:(rank[x[1]],x[3]))[:3]
    if im: W[f"{k['cat']}/{k['kit']}"]=dict(name=k['name'],code=k['code'],grade=k['grade'],imgs=[[f"https://www.dalong.net/reviews/{k['cat']}/{k['kit']}/th/s_{x[0][2:]}",f"{k['cat']}__{k['kit']}__{x[0][2:]}",x[1]] for x in im])
old={r['url']:'dl_dalong/img/'+r['file'] for m in('manifest.json','manifest_all.json') for r in json.load(open(m))['rows']}; os.makedirs(OUT,exist_ok=True)
def get(x):
    u,f,_=x; p=OUT+'/'+f
    if os.path.exists(p): return 1
    if u in old and os.path.exists(old[u]): os.link(old[u],p); return 1
    if not hasattr(loc,'s'): loc.s=requests.Session(); loc.s.headers['User-Agent']='Mozilla/5.0 (research; low-rate)'
    for a in range(3):
        try:
            r=loc.s.get(u,timeout=30)
            if r.status_code==200 and r.content[:2]==b'\xff\xd8': open(p,'wb').write(r.content); return 1
            if r.status_code==404: return 0
        except requests.RequestException: pass
        time.sleep(2*(a+1))
    return 0
J=[x for w in W.values() for x in w['imgs']]; t=time.time(); print('製品',len(W),'写真',len(J),'使い回し',sum(x[0] in old for x in J),flush=True)
with ThreadPoolExecutor(5) as ex: ok=list(ex.map(get,J))
json.dump(W,open('wide.json','w'),ensure_ascii=False); print('取得',sum(ok),'/',len(J),round(time.time()-t),'s')
