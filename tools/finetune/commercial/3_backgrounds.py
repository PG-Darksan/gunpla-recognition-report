"""部屋の背景：Poly Haven の全周写真（CC0）のうち屋内の物。同じ場所・同じ撮影日の物は1つの組だけに入れ、場所毎に学習／検証／テストへ分ける → bg/<組>/*.jpg・bg/list.json
   入手元は Google の Kubric が公開している写し（assets/HDRI_haven、1件毎に CC0 1.0 と記載）"""
import json,re,os,io,tarfile,urllib.request,collections,numpy as np,cv2
from concurrent.futures import ProcessPoolExecutor
U='https://storage.googleapis.com/kubric-public/assets/'; cv2.setNumThreads(1)
def view(h,yaw,pitch,fov,n=360):  # 全周写真から、普通のカメラで撮った様な1枚を切り出す
    H,W=h.shape[:2]; f=.5*n/np.tan(np.radians(fov)/2); u,v=np.meshgrid(np.arange(n)-n/2+.5,np.arange(n)-n/2+.5); d=np.stack([u/f,-v/f,np.ones_like(u)],-1); d/=np.linalg.norm(d,axis=-1,keepdims=True); p=np.radians(pitch); y=d[...,1]*np.cos(p)+d[...,2]*np.sin(p); z=-d[...,1]*np.sin(p)+d[...,2]*np.cos(p); lon=np.arctan2(d[...,0],z)+np.radians(yaw); lat=np.arcsin(np.clip(y,-1,1))
    return cv2.remap(h,((lon/(2*np.pi)%1)*W).astype(np.float32),((.5-lat/np.pi)*H).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
def one(a):
    n,s,seed=a; r=np.random.default_rng(seed)
    for t in range(5):
        try: b=urllib.request.urlopen(U+f'HDRI_haven/{n}.tar.gz',timeout=120).read(); break
        except Exception:
            if t==4: raise
    z=tarfile.open(fileobj=io.BytesIO(b)); m=next(x for x in z if x.isfile() and x.name.endswith('.hdr')); h=cv2.imdecode(np.frombuffer(z.extractfile(m).read(),np.uint8),cv2.IMREAD_UNCHANGED); h=cv2.resize(h,(4096,2048),interpolation=cv2.INTER_AREA)
    for k in range(16):
        v=view(h,k*22.5+r.uniform(-8,8),r.uniform(-28,2),r.uniform(48,80)); v=v/max(np.percentile(v.mean(2),r.uniform(55,75)),1e-5)*.42; v=v*(1+v/6)/(1+v); v=np.clip(v*1.35,0,1)**(1/2.2); cv2.imwrite(f'bg/{s}/{n}_{k:02d}.jpg',(v*255).astype(np.uint8),[1,92])
    return n
if __name__=='__main__':
    D=json.load(urllib.request.urlopen(U+'HDRI_haven.json'))['assets']; D={k:v for k,v in D.items() if 'indoor' in v['metadata']['categories'] and v['license']=='CC0 1.0'}; ks=sorted(D); P={k:k for k in ks}
    def f(k):
        while P[k]!=k: k=P[k]
        return k
    key={}
    for k in ks:
        m=D[k]['metadata']; day=int((m.get('date_taken') or 0)//86400)
        for q in[('n',re.sub(r'(_?\d+)+$','',k)),('d',tuple(m['authors']),day),('d',tuple(m['authors']),day+1)]: P[f(k)]=f(key.setdefault(q,k))
    G=collections.defaultdict(list); [G[f(k)].append(k) for k in ks]; g=sorted(G.values()); o=np.random.default_rng(5).permutation(len(g)); out=dict(test=[],val=[],train=[])
    for i in o: s='test' if len(out['test'])<28 and len(g[i])<9 else 'val' if len(out['val'])<22 and len(g[i])<9 else 'train'; out[s]+=g[i]
    [os.makedirs(f'bg/{s}',exist_ok=True) for s in out]; J=[(n,s,i) for i,(n,s) in enumerate((n,s) for s,v in out.items() for n in v)]; json.dump(dict(split=out,places=len(g),authors={k:D[k]['metadata']['authors'] for k in ks},license='CC0 1.0'),open('bg/list.json','w'),indent=1); print({s:len(v) for s,v in out.items()},'場所',len(g),flush=True)
    with ProcessPoolExecutor(5) as p: print('済み',len(list(p.map(one,J))))
