"""学習バッチを1回だけ作り、5モデルで使い回す。輪郭強調なし・ありは、同じ製品・同じ背景・同じ切り出しで、強調の有無だけが違う
   6_batches.py <強調の種類> → batches/plain.x.npy・batches/edge.x.npy・batches/y.npy（150歩 × 48枚 × 224px）"""
import sys,json,time,numpy as np,torch,base,aug,contour,segment
from multiprocessing import Pool
from PIL import Image
ST,P,K,N=150,16,3,288; T=json.load(open('train.json')); KITS=T['kits']; X=np.load('X.npy',mmap_mode='r'); M=np.load('M.npy',mmap_mode='r'); S=224
def photo(j):  # 合成と画質の劣化まで（強調の前）
    st,n=j; r=np.random.default_rng((101,st)); ks=r.permutation(len(KITS))[:P]; k=int(ks[n//K]); v=T['imgs'][str(KITS[k])]; i=v[int(np.random.default_rng((102,st,n//K)).permutation(len(v))[n%K])]; g=np.random.default_rng((103,st,n)); a,m=np.asarray(X[i]),np.asarray(M[i]); u=g.random()
    if u<.6: return np.asarray(aug.room(a,m,g,'train',.25,1.,rot=20 if g.random()<.5 else 0)),k,1
    c=u<.8; im=aug.composite(a,m,g,'train',.5,1.,rot=20 if g.random()<.5 else 0) if c else Image.fromarray(a); im=aug.cast(im,g,.12,.5,1.2)
    if g.random()<.3: im=aug.occlude(im,g,.03,.15)
    if g.random()<.35: im=aug.degrade(im,g,90,200,20,75)
    return np.asarray(im),k,int(c)
def crop(j):  # 製品の辺りの切り出し（使う時と同じ）か、無作為の切り出し
    n,c=j; g=np.random.default_rng((104,n)); a=A[n]
    if c and g.random()<.6:
        x0,y0,x1,y1=B[n]; w=(x1-x0)*g.uniform(.8,1.25); cx,cy=(x0+x1)/2+g.normal(0,.05)*w,(y0+y1)/2+g.normal(0,.05)*w; w=min(1,max(.15,w)); x=min(max(0,cx-w/2),1-w)*N; y=min(max(0,cy-w/2),1-w)*N; b=(x,y,x+w*N,y+w*N)
    else: ar=g.uniform(.35,1)*N*N; q=np.exp(g.uniform(-.2,.2)); w,h=min(N,(ar*q)**.5),min(N,(ar/q)**.5); x,y=g.uniform(0,N-w+1e-6),g.uniform(0,N-h+1e-6); b=(x,y,min(N,x+w),min(N,y+h))
    o=[np.asarray(Image.fromarray(a).resize((S,S),Image.BICUBIC,box=b))]
    if V: o.append(np.asarray(Image.fromarray(contour.draw(a,contour.clean(D[n]),V)).resize((S,S),Image.BICUBIC,box=b)) if c or g.random()<.5 else o[0])
    return o
if __name__=='__main__':
    V=sys.argv[1]; t=time.time(); import os; os.makedirs('batches',exist_ok=True); W=np.lib.format.open_memmap; x=[W(f'batches/{n}.x.npy','w+',np.uint8,(ST,P*K,S,S,3)) for n in('plain','edge')]; Y=np.zeros((ST,P*K),np.int64); torch.set_num_threads(4); z=segment.load()
    for s0 in range(0,ST,15):
        L=[(s,n) for s in range(s0,min(ST,s0+15)) for n in range(P*K)]
        with Pool(4) as p: R=p.map(photo,L,chunksize=16)
        A=np.stack([r[0] for r in R]); D=segment.predict(z,A).astype(np.float32); B=segment.boxes(D)
        with Pool(4) as p: O=p.map(crop,[(i,r[2]) for i,r in enumerate(R)],chunksize=16)
        for (s,n),r,o in zip(L,R,O): Y[s,n]=r[1]; x[0][s,n]=o[0]; x[1][s,n]=o[1]
        print(s0,round(time.time()-t),'s',flush=True)
    np.save('batches/y.npy',Y); json.dump(dict(variant=V),open('batches/info.json','w'))
