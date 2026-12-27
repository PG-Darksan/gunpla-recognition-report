"""取得した写真と、本番の写真（問題100枚・未知20枚・棚300枚）の近さを測る → sim.npz
   p：縮小した白黒画像の一致度（同じ写真なら 0.98 以上）、d：学習していない DINOv2 の特徴の近さ"""
import json,os,sys,numpy as np,torch,torch.nn.functional as F
sys.path[:0]=[os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import zoo; sys.argv=['x','legacy/images']; import legacy as L
from PIL import Image
torch.set_num_threads(4); X=np.load('X.npy',mmap_mode='r'); B=np.stack([L.load(f'legacy/images/{f}.webp') for f in L.files]); m,n=zoo.build('dinov2_b14'); m.eval(); me=torch.tensor(n[0]).view(1,3,1,1)*255; sd=torch.tensor(n[1]).view(1,3,1,1)*255
def emb(A):
    o=[]
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
        for s in range(0,len(A),64): a=F.interpolate(torch.from_numpy(np.asarray(A[s:s+64])).permute(0,3,1,2).float(),size=(224,224),mode='bicubic',antialias=True).clamp(0,255); o.append(F.normalize(m((a-me)/sd).float(),dim=-1))
    return torch.cat(o).numpy()
def pix(A): v=np.stack([np.asarray(Image.fromarray(a).convert('L').resize((48,48),Image.BOX)) for a in A]).reshape(len(A),-1).astype(np.float32); v-=v.mean(1,keepdims=True); return v/np.linalg.norm(v,axis=1,keepdims=True)
px,pb,dx,db=pix(X),pix(B),emb(X),emb(B); np.savez('sim.npz',px=px,pb=pb,dx=dx,db=db)
