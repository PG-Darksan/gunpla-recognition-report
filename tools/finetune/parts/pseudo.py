"""部品の対（切り離した部品 ↔ ランナー写真の部品）を、自動で作る。 pseudo.py <キット…>  → pl/<キット>.npz
   学習していない DINOv2-B（168px）で、キットの中だけで照合し、互いに一番似た組を残す。採用の線は後で決める"""
import sys,glob,os,time,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
from PIL import Image
from concurrent.futures import ProcessPoolExecutor
from segloose import loose
from segrun import runner
from pfeat import square
from psil import lab
SZ=168; g=12
DROP=__import__('json').load(open('drop_loose.json')) if os.path.exists('drop_loose.json') else {}  # 本番の問題になった、切り離した部品の位置。学習に使わない
def parts(k):
    A=[];B=[]
    for f in sorted(glob.glob(f'parts_raw/{k}__*.jpg')):
        a=np.asarray(Image.open(f).convert('RGB')); j='_j_' in f
        for x0,y0,x1,y1,m in (loose(a) if j else runner(a)):
            if min(x1-x0,y1-y0)<12 or max(x1-x0,y1-y0)<30 or max(x1-x0,y1-y0)>.6*max(a.shape[:2]): continue
            if j and any(os.path.basename(f)==f_ and min(x1,b[2])-max(x0,b[0])>.3*min(x1-x0,b[2]-b[0]) and min(y1,b[3])-max(y0,b[1])>.3*min(y1-y0,b[3]-b[1]) for f_,b in DROP.get(k,[])): continue
            if y0<30 and x1>a.shape[1]-90 and y1<45: continue  # 写真の右上の文字
            p=6; X0,Y0,X1,Y1=max(0,x0-p),max(0,y0-p),min(a.shape[1],x1+p),min(a.shape[0],y1+p); M=np.zeros((Y1-Y0,X1-X0),bool); M[y0-Y0:y1-Y0,x0-X0:x1-X0]=m; c=a[Y0:Y1,X0:X1]; (A if j else B).append((os.path.basename(f),(X0,Y0,X1,Y1),c,M))
    return A,B
def prep(k):
    A,B=parts(k)
    if len(A)<8 or len(B)<8: return k,A,B,None,None,None,None
    V=[square(c,m,n=SZ,ang=r,flip=f) for *_,c,m in A for f in(False,True) for r in(0,90,180,270)]; W=[square(c,m,n=SZ) for *_,c,m in B]; return k,A,B,V,W,np.stack([lab(c,m) for *_,c,m in A]),np.stack([lab(c,m) for *_,c,m in B])
def big(c,m): 
    return c,m
if __name__=='__main__':
    os.makedirs('pl',exist_ok=True); torch.set_num_threads(3); import zoo; m,norm=zoo.build(os.environ.get('PM','dinov2_s14')); m.eval(); me=torch.tensor(norm[0]).view(1,3,1,1)*255; sd=torch.tensor(norm[1]).view(1,3,1,1)*255
    from timm.layers import resample_abs_pos_embed
    m.pos_embed=torch.nn.Parameter(resample_abs_pos_embed(m.pos_embed,(g,g),num_prefix_tokens=0 if m.no_embed_class else m.num_prefix_tokens),requires_grad=False); m.patch_embed.strict_img_size=False; m.patch_embed.img_size=None
    def run(V):
        W0=F.interpolate(torch.from_numpy(np.stack([v[1] for v in V]))[:,None].float(),size=(g,g),mode='area'); W1=F.max_pool2d(W0,3,1,1)[:,0].flatten(1); w_=W0[:,0].flatten(1); n=(W1>.05).sum(1); od=n.argsort(); T=torch.zeros(len(V),g*g,m.num_features); P=torch.zeros(len(V),m.num_features); pre=m.num_prefix_tokens
        with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
            for i in range(0,len(V),64):
                ix=od[i:i+64]; k=int(n[ix].max()); sel=(W1[ix]+1e-3*w_[ix]).topk(k,1).indices.sort(1).values; a=torch.from_numpy(np.stack([V[j][0] for j in ix])).permute(0,3,1,2).float(); x=m.norm_pre(m._pos_embed(m.patch_embed((a-me)/sd))); x=torch.cat([x[:,:pre],x[:,pre:].gather(1,sel[...,None].expand(-1,-1,x.shape[2]))],1)
                for b in m.blocks: x=b(x)
                x=m.norm(x).float(); P[ix]=F.normalize(m.forward_head(x).float(),dim=-1); f=F.normalize(x[:,pre:],dim=-1); t=torch.zeros(len(ix),g*g,f.shape[2]); t.scatter_(1,sel[...,None].expand(-1,-1,f.shape[2]),f); T[ix]=t
        return T,P,w_
    ks=[k for k in sys.argv[1:] if not os.path.exists(f'pl/{k}.npz')]
    with ProcessPoolExecutor(1) as ex:
        for k,A,B,V,W,la,lb in ex.map(prep,ks):
            if V is None: print(k,'部品が少ないので飛ばす',len(A),len(B),flush=True); continue
            t0=time.time(); Ta,Pa,wa=run(V); Tb,Pb,wb=run(W); na,nb=len(A),len(B); mu=Tb[wb>.3].mean(0); Ta=F.normalize(Ta-mu,dim=-1); Tb=F.normalize(Tb-mu,dim=-1); cls=(Pa@Pb.T).view(na,8,nb).amax(1); G=torch.zeros(na*8,nb); ba=wa<.3; bb=wb<.3
            Ia=torch.from_numpy(np.stack([v[1] for v in V])).float().flatten(1); Ib=torch.from_numpy(np.stack([v[1] for v in W])).float().flatten(1); I=Ia@Ib.T; iou=(I/(Ia.sum(1)[:,None]+Ib.sum(1)[None]-I)).view(na,8,nb)
            sh=torch.from_numpy(np.sqrt(((la[:,None,1:3]-lb[None,:,1:3])**2).sum(2)).clip(0,40)/14+np.abs(la[:,None,0]-lb[None,:,0]).clip(0,50)/26).float(); J=(cls*3+iou.amax(1)*1.2-sh).topk(min(60,nb),1).indices; G.fill_(-1)  # 色・形・全体の似方で60件に絞ってから、小片同士を比べる
            with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
                for a in range(na):
                    j=J[a]; K=Tb[j].flatten(0,1).T.contiguous(); bj=bb[j]; nj=(~bj).sum(1).clamp(min=1)
                    for i in range(a*8,a*8+8):
                        q=~ba[i]; q=q if q.sum()>3 else torch.ones_like(q); s=(Ta[i][q]@K).float().view(int(q.sum()),len(j),-1); s.masked_fill_(bj[None],-1); f=s.amax(2).mean(0); b=s.amax(0).masked_fill(bj,0).sum(1)/nj; G[i,j]=(f+b)/2
            sa=np.array([max(m_.shape) for *_,m_ in A]); sb=np.array([max(m_.shape) for *_,m_ in B]); o=np.empty(na,object); p=np.empty(nb,object); o[:]=[x for x in A]; p[:]=[x for x in B]
            np.savez_compressed(f'pl/{k}.npz',A=o,B=p,glob=G.view(na,8,nb).numpy(),cls=cls.numpy(),iou=iou.numpy(),la=la,lb=lb,sa=sa,sb=sb); print(k,na,nb,round(time.time()-t0),'s',flush=True)
