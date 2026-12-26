"""棚と問題を同じ条件で比べる部品。強調の種類と、棚にも掛けるかを選べる"""
import os,json,numpy as np,torch,torch.nn.functional as F,base,zoo,contour
from multiprocessing import Pool
from PIL import Image
def _q(a): return contour.draw(a[0],contour.clean(a[1].astype(np.float32)),a[2])
def _c(a): return contour.draw(a[0],contour.studio(a[0]),a[1])
def data(st,v=None):
    """→ 棚, 問題（製品の辺りを拡大）, 問題の地図, 位置。v を付けると、強調した写真で返す（1回作ったら使い回す）"""
    f=f'cache/{st}_{v}.npz'; os.makedirs('cache',exist_ok=True); z=np.load(st+'.npz'); mp=np.load(st+'_map.npy'); box=np.load(st+'_box.npy'); C,Q=z['C'],z['Q']
    if v:
        if not os.path.exists(f):
            with Pool(4) as p: np.savez(f,Q=np.stack(p.map(_q,[(a,m,v) for a,m in zip(Q,mp)],chunksize=8)),C=np.stack(p.map(_c,[(a,v) for a in C],chunksize=8)))
        z=np.load(f); C,Q=z['C'],z['Q']
    return C,np.stack([np.asarray(Image.fromarray(a).resize((288,288),Image.BICUBIC,box=tuple(float(x)*288 for x in b))) for a,b in zip(Q,box)]),mp,box
def prep(A,norm,size=224):
    a=torch.from_numpy(np.asarray(A)).permute(0,3,1,2).float(); a=F.interpolate(a,size=(size,size),mode='bicubic',antialias=True,align_corners=False).clamp(0,255) if a.shape[-1]!=size else a; return (a-torch.tensor(norm[0]).view(1,3,1,1)*255)/(torch.tensor(norm[1]).view(1,3,1,1)*255)
def embed(m,norm,A,bs=32,tok=False):
    """→ 写真全体の特徴（tok なら、小片毎の特徴も）"""
    m.eval(); o=[]; T=[]
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16,cache_enabled=False):
        for s in range(0,len(A),bs):
            f=m.forward_features(prep(A[s:s+bs],norm)); o.append(F.normalize(m.forward_head(f).float(),dim=-1))
            if tok: n=(224//m.patch_embed.patch_size[0])**2; T.append(F.normalize(f[:,-n:].float(),dim=-1).half())
    return (torch.cat(o),torch.cat(T)) if tok else torch.cat(o)
def wq(mp,box,g):
    t=torch.from_numpy(mp.astype(np.float32))[:,None]; t=F.avg_pool2d(t,6); yy,xx=torch.meshgrid((torch.arange(g)+.5)/g,(torch.arange(g)+.5)/g,indexing='ij'); o=[]
    for i,(x0,y0,x1,y1) in enumerate(box): u=torch.stack([(x0+xx*(x1-x0))*2-1,(y0+yy*(y1-y0))*2-1],-1).float()[None]; o.append(F.grid_sample(t[i:i+1],u,align_corners=False,padding_mode='border')[0,0])
    w=torch.stack(o).flatten(1)>.4; w[w.sum(1)<5]=True; return w
def wc(C,g):
    d=torch.from_numpy((C.min(3)<250).astype(np.float32))[:,None]; w=F.interpolate(d,size=(g,g),mode='area').flatten(1)>.2; w[w.sum(1)<5]=True; return w
def match(Tq,Tc,wq,wc):
    """問題の製品の小片毎に、棚の製品の中で一番似た小片を探し、その似方の平均を点にする（以前の最終版と同じ方法）"""
    nK=len(Tc)//3; g2=Tc.shape[1]; k=wc.flatten(); own=torch.arange(nK).repeat_interleave(3*g2)[k]; K=Tc.reshape(-1,Tc.shape[-1])[k].bfloat16(); cut=[0]+torch.cumsum(torch.bincount(own,minlength=nK),0).tolist(); S=np.zeros((len(Tq),nK),np.float32)
    for i in range(len(Tq)):
        s=(Tq[i][wq[i]].bfloat16()@K.T).float()
        for c in range(nK): S[i,c]=s[:,cut[c]:cut[c+1]].max(1)[0].mean()
    return S
def loadw(m,f):
    if f: m.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(f,map_location='cpu',weights_only=True).items()})
    return m
def scores(name,weights,st,v,both=True):
    """→ {g|m}_{棚が元の写真 o｜棚も強調 e} の点の表（問 × 製品）。g＝写真全体、m＝小片の照合"""
    m,norm=zoo.build(name); loadw(m,weights); C0,Q0,mp,box=data(st); g=224//m.patch_embed.patch_size[0]; W=wq(mp,box,g); K=wc(C0,g); Q=data(st,v)[1] if v else Q0; q,tq=embed(m,norm,Q,tok=True); o={}
    for n,C in(('o',C0),)+((('e',data(st,v)[0]),) if v and both else ()):
        c,tc=embed(m,norm,C,tok=True); cc=F.normalize(c.view(len(C)//3,3,-1).mean(1),dim=1); o['g_'+n]=(q@cc.T).numpy(); o['m_'+n]=match(tq,tc,W,K)
    return o
def acc(S,st,per=False):
    J=json.load(open(st+'.json'))['Q']; q=np.array([x[1] for x in J]); T=np.array([x[2] for x in J]); k=q>=0; h=S.argmax(1)==q; t=[float(h[k&(T==x)].mean()*100) for x in('T1','T2','T3','T4')]; return (float(np.mean(t)),t) if per else float(np.mean(t))
z_=lambda s:(s-s.mean(1,keepdims=True))/s.std(1,keepdims=True)
