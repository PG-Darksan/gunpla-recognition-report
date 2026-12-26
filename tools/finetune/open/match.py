"""小片同士の照合：製品を拡大した切り出しと、棚の写真3枚を、画像モデルの小片（14〜16px 角）毎に比べる。
   製品の小片毎に、棚の中で一番似た小片を探し、その似方を平均して製品の点にする。モデル毎の点は、問毎に平均0・幅1に揃えて足す
   match.py <問題の名前> 名前=モデル[:重み] …　→ match/<問題>_<名前>.npy（問 × 棚の製品）。既に有れば飛ばす。採点はしない"""
import sys,os
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import time,json,numpy as np,torch,torch.nn.functional as F
from PIL import Image
def crops(A,B): return np.stack([np.asarray(Image.fromarray(a).resize((288,288),Image.BICUBIC,box=tuple(float(v)*288 for v in b))) for a,b in zip(A,B)])
def tokens(m,norm,A,ps,size=224,bs=32):
    me=torch.tensor(norm[0]).view(1,3,1,1)*255; sd=torch.tensor(norm[1]).view(1,3,1,1)*255; o=[]; g=size//ps
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
        for s in range(0,len(A),bs): a=torch.from_numpy(A[s:s+bs]).permute(0,3,1,2).float(); a=F.interpolate(a,size=(size,size),mode='bicubic',antialias=True,align_corners=False).clamp(0,255); o.append(F.normalize(m.forward_features((a-me)/sd)[:,-g*g:].float(),dim=-1).half())
    return torch.cat(o),g
def product_q(mp,box,g):  # 位置の地図を、切り出しに合わせて小片の格子へ
    t=torch.from_numpy(mp)[:,None].float(); yy,xx=torch.meshgrid((torch.arange(g)+.5)/g,(torch.arange(g)+.5)/g,indexing='ij'); o=[]
    for i,(x0,y0,x1,y1) in enumerate(box): u=torch.stack([(x0+xx*(x1-x0))*2-1,(y0+yy*(y1-y0))*2-1],-1).float()[None]; o.append(F.grid_sample(t[i:i+1],u,align_corners=False,padding_mode='border')[0,0])
    return torch.stack(o).flatten(1)>.4
def product_c(C,g):  # 棚の写真は背景が無地なので、縁の色との差で製品の部分を決める
    o=[]
    for a in C: e=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]]); d=(np.abs(a.astype(int)-np.median(e,0)).sum(2)>40).astype(np.float32); o.append(F.interpolate(torch.from_numpy(d)[None,None],size=(g,g),mode='area')[0,0])
    return torch.stack(o).flatten(1)>.2
def run(st,spec):
    import zoo
    n,r=spec.split('='); p=r.split(':'); f=f'match/{st}_{n}.npy'; os.makedirs('match',exist_ok=True); t=time.time()
    if os.path.exists(f): return print(f,'有り')
    z=np.load(f'{st}.npz'); C,Q=z['C'],z['Q']; box=np.load(f'{st}_box.npy'); mp=np.load(f'{st}_map.npy'); nK=len(C)//3; m,norm=zoo.build(p[0]); ps=14 if '14' in p[0] else 16
    if len(p)>1 and p[1]: m.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(p[1],map_location='cpu',weights_only=True).items()})
    m.eval(); Tq,g=tokens(m,norm,crops(Q,box),ps); Tc,_=tokens(m,norm,C,ps); del m; wq=product_q(mp,box,g); wq[wq.sum(1)<5]=True; wc=product_c(C,g); wc[wc.sum(1)<5]=True
    keep=wc.flatten(); own=torch.arange(nK).repeat_interleave(3*g*g)[keep]; K=Tc.reshape(-1,Tc.shape[-1])[keep].bfloat16(); cut=[0]+torch.cumsum(torch.bincount(own,minlength=nK),0).tolist(); S=np.zeros((len(Q),nK),np.float32)
    for i in range(len(Q)):
        s=(Tq[i][wq[i]].bfloat16()@K.T).float()
        for c in range(nK): S[i,c]=s[:,cut[c]:cut[c+1]].max(1)[0].mean()
    np.save(f,S); print(st,n,round(time.time()-t),'s',flush=True)
def total(st,names): z=lambda s:(s-s.mean(1,keepdims=True))/s.std(1,keepdims=True); return sum(z(np.load(f'match/{st}_{n}.npy')) for n in names)/len(names)
if __name__=='__main__':
    torch.set_num_threads(int(os.environ.get('TH','4')))
    for spec in sys.argv[2:]: run(sys.argv[1],spec)
