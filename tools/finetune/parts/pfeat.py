"""部品の照合に使う素材を作る： pfeat.py <問題> <モデル | mask> [学習済みの重み]。mask なら切り抜きだけを作り、確認用の画像を出す
   切り抜き → 正方形に拡大 → 棚の部品は 12方向 × 表裏（左右反転）で特徴を取る。照合は、小片毎の一番似た小片の平均（全体・近くだけの2通り）"""
import sys,os,time,numpy as np,torch,torch.nn.functional as F
sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
from PIL import Image
from scipy import ndimage as nd
torch.set_num_threads(int(os.environ.get('TH','4')))
def fg_flat(a):  # 地が無地に近い時：縁の色との差
    f=nd.gaussian_filter(a.astype(np.float32),(.7,.7,0)); e=np.concatenate([f[10:14,10:-10].reshape(-1,3),f[-14:-10,10:-10].reshape(-1,3),f[10:-10,10:14].reshape(-1,3),f[10:-10,-14:-10].reshape(-1,3)]); yy,xx=np.mgrid[0:a.shape[0],0:a.shape[1]]
    X=np.concatenate([np.stack([xx[r,c],yy[r,c],np.ones_like(xx[r,c])],-1).reshape(-1,3) for r,c in ((slice(10,14),slice(10,-10)),(slice(-14,-10),slice(10,-10)),(slice(10,-10),slice(10,14)),(slice(10,-10),slice(-14,-10)))]).astype(np.float32)
    co,*_=np.linalg.lstsq(X,e,rcond=None); res=np.abs(e-X@co).sum(1); bg=(np.stack([xx,yy,np.ones_like(xx)],-1).astype(np.float32)@co); d=f-bg; return np.abs(d).sum(2)+1.5*np.abs(d-d.mean(2,keepdims=True)).sum(2),float(np.percentile(res,90))
SEG=None
def u2(A):
    global SEG
    import segt
    if SEG is None: SEG=segt.load()
    x=torch.stack([torch.from_numpy(np.asarray(Image.fromarray(a[8:252,8:252]).resize((320,320),Image.BILINEAR)).copy()) for a in A]).permute(0,3,1,2).float(); x=x/x.amax((1,2,3),keepdim=True); o=[]
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
        for i in range(0,len(x),16): o.append(SEG(((x[i:i+16]-segt.mean)/segt.std))[0].float())
    y=F.interpolate(torch.cat(o),size=(244,244),mode='bilinear')[:,0].numpy(); y=(y-y.min((1,2),keepdims=True))/(np.ptp(y,(1,2),keepdims=True)+1e-6); return np.pad(y,((0,0),(8,8),(8,8)))
def keep(m,frac=.12):
    l,n=nd.label(m,np.ones((3,3)))
    if n==0: return m
    w=nd.sum(m,l,range(1,n+1)); return np.isin(l,[i+1 for i,v in enumerate(w) if v>frac*w.max()])
def qmask(Q):
    U=u2(Q); o=[]
    for a,u in zip(Q,U):
        d,res=fg_flat(a); z=np.zeros(a.shape[:2],bool); z[12:-12,12:-12]=True
        if res<14: m=(d>max(26,res*2.2))&z&(nd.gaussian_filter(u,5)>.04)
        else: m=(u>.5)&z
        m=keep(nd.binary_opening(nd.binary_closing(m,iterations=2),iterations=1)); m=m if m.sum()>150 else (u>.4)&z; m=nd.binary_fill_holes(m)&((d>12)|(res>=14))
        c=a[m].astype(int); e=np.median(a[nd.binary_dilation(m,iterations=14)&~nd.binary_dilation(m,iterations=8)&z].astype(int),0)
        if res<14 and (c.min(1)<120).mean()<.12 and np.median(c.min(1))>170 and np.ptp(np.median(c,0))<26 and e.mean()>185:  # 明るい地に白い部品：弱い差まで拾って中を塞ぐ
            w=(nd.gaussian_filter(d,1.)>max(9,res*1.6))&z; p=12; w=np.pad(w,p); w=nd.binary_fill_holes(nd.binary_closing(w,np.ones((3,3)),iterations=5))[p:-p,p:-p]; w=nd.binary_opening(w,iterations=2); l,_=nd.label(w); ids=np.unique(l[m&w]); w=keep(np.isin(l,ids[ids>0])&w,.05); m=w if w.sum()>=m.sum()*.9 and w.sum()<m.sum()*4 else nd.binary_fill_holes(m)
        o.append(m)
    return np.stack(o)
def dehalo(a,m):  # 切り抜きの縁に残った、元の写真の明るい地を落とす（部品自体が白っぽい時は触らない）
    from skimage.color import rgb2lab
    e=nd.binary_erosion(m,iterations=6); e=e if e.sum()>80 else nd.binary_erosion(m,iterations=2); e=e if e.sum()>20 else m; p=rgb2lab(a); c=p[e]; w=(c[:,0]>74)&(np.hypot(c[:,1],c[:,2])<14)
    if w.mean()>.45: return m
    h=(p[...,0]>66)&(np.hypot(p[...,1],p[...,2])<16)&m; out=nd.binary_dilation(~m,iterations=1); r=nd.binary_propagation(out&(h|~m),mask=h|~m)&m; k=m&~r; k=keep(nd.binary_opening(k,iterations=1)); return k if k.sum()>.25*m.sum() else m
def cmask(C):  # 棚の写真：枠（245,244,240）の内側の、布の地との差。細い枠（ランナー）は開き処理で落とす
    o=[]
    for a in C:
        inn=np.abs(a.astype(int)-np.array([245,244,240])).sum(2)>6; ys,xs=np.where(nd.binary_opening(inn,iterations=2)); y0,y1,x0,x1=ys.min(),ys.max()+1,xs.min(),xs.max()+1; b=a[y0:y1,x0:x1].astype(np.float32); f=nd.gaussian_filter(b,(.8,.8,0))
        q=np.concatenate([f[:5].reshape(-1,3),f[-5:].reshape(-1,3),f[:,:5].reshape(-1,3),f[:,-5:].reshape(-1,3)]); lum=q.mean(1); bg=np.median(q[lum>=np.percentile(lum,55)],0); d=f-bg; d=np.abs(d).sum(2)+1.5*np.abs(d-d.mean(2,keepdims=True)).sum(2); t=max(22,min(60,.35*np.percentile(d,90))); m=d>t; m=nd.binary_fill_holes(nd.binary_closing(m,iterations=2))&(nd.gaussian_filter(d,2)>t*.6); op=nd.binary_opening(m,iterations=5); m2=keep(nd.binary_dilation(op,iterations=7)&m) if op.sum()>.25*m.sum() else keep(m); co=b[nd.binary_erosion(m2,iterations=2)] if m2.sum()>200 else b[m2]
        if len(co) and co.mean()>165 and np.ptp(np.median(co,0))<22:  # 白い部品：弱い差まで拾い、中を塞ぐ
            m=nd.gaussian_filter(d,1.2)>max(9,t*.35); p=14; m=np.pad(m,p); m=nd.binary_fill_holes(nd.binary_closing(m,iterations=7))[p:-p,p:-p]; op=nd.binary_opening(m,iterations=6); m2=keep(nd.binary_dilation(op,iterations=6)&m) if op.sum()>.25*m.sum() else keep(m)
        M=np.zeros(a.shape[:2],bool); M[y0:y1,x0:x1]=m2; o.append(M)
    return np.stack(o)
def square(a,m,n=256,pad=.06,ang=0,flip=False,fill=128):
    """切り抜きを、中心と大きさを揃えて正方形にする。背景は中間の灰色"""
    if max(m.shape)>330:  # 大きい部品は、作業用の枠に収まる様に先に縮める
        q=330/max(m.shape); z=(max(4,round(m.shape[1]*q)),max(4,round(m.shape[0]*q))); a=np.asarray(Image.fromarray(a).resize(z,Image.LANCZOS)); m=np.asarray(Image.fromarray((m*255).astype(np.uint8)).resize(z,Image.BILINEAR))>127
    ys,xs=np.where(m); im=Image.fromarray(np.where(nd.binary_dilation(m,iterations=1)[...,None],a,fill).astype(np.uint8)); al=Image.fromarray((m*255).astype(np.uint8)); c=((xs.min()+xs.max())/2,(ys.min()+ys.max())/2)
    if flip: im=im.transpose(Image.FLIP_LEFT_RIGHT); al=al.transpose(Image.FLIP_LEFT_RIGHT); c=(a.shape[1]-1-c[0],c[1])
    N=520; W=Image.new('RGB',(N,N),(fill,)*3); A=Image.new('L',(N,N)); o=(round(N/2-c[0]),round(N/2-c[1])); W.paste(im,o); A.paste(al,o)
    if ang: W=W.rotate(ang,Image.BICUBIC,fillcolor=(fill,)*3); A=A.rotate(ang,Image.BILINEAR)
    b=np.asarray(A)>127; ys,xs=np.where(b); s=max(np.ptp(xs),np.ptp(ys))+1; s*=1+2*pad; cx,cy=(xs.min()+xs.max()+1)/2,(ys.min()+ys.max()+1)/2; bx=(cx-s/2,cy-s/2,cx+s/2,cy+s/2); return np.asarray(W.resize((n,n),Image.BICUBIC,box=bx)),np.asarray(A.resize((n,n),Image.BILINEAR,box=bx))>127
ANG=[i*30 for i in range(12)]
def views(C,cm): return [square(a,m,ang=g,flip=f) for a,m in zip(C,cm) for f in(False,True) for g in ANG]
if __name__=='__main__':
    st,arch=sys.argv[1:3]; w=sys.argv[3] if len(sys.argv)>3 else ''; tag=os.path.basename(w)[:-3] if w else arch; z=np.load(st+'.npz'); C,Q=z['C'],z['Q']; t0=time.time()
    if not os.path.exists(st+'_mask.npz'): np.savez_compressed(st+'_mask.npz',q=np.stack([dehalo(a,b) for a,b in zip(Q,qmask(Q))]),c=cmask(C)); print('切り抜き',round(time.time()-t0),'s',flush=True)
    M=np.load(st+'_mask.npz'); qm,cm=M['q'],M['c']
    if arch=='mask':
        n=0; S=[]
        for a,m in list(zip(Q,qm))[::1]: S.append(np.concatenate([a,np.where(m[...,None],a,(255,0,255)).astype(np.uint8)],1))
        W=np.concatenate([np.concatenate((S[i:i+10]+[np.zeros_like(S[0])]*10)[:10],1) for i in range(0,len(S),10)]); Image.fromarray(W).resize((W.shape[1]//2,W.shape[0]//2)).save(st+'_qm.png'); S=[np.concatenate([a,np.where(m[...,None],a,(255,0,255)).astype(np.uint8)],1) for a,m in zip(C,cm)]; W=np.concatenate([np.concatenate((S[i:i+10]+[np.zeros_like(S[0])]*10)[:10],1) for i in range(0,len(S),10)]); Image.fromarray(W).resize((W.shape[1]//2,W.shape[0]//2)).save(st+'_cm.png'); sys.exit()
    os.makedirs('pm',exist_ok=True); os.makedirs('tok',exist_ok=True); import zoo; m,norm=zoo.build(arch)
    if w: m.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(w,map_location='cpu',weights_only=True).items()})
    m.eval(); ps=14 if '14' in arch else 16; sz=224; g=sz//ps; me=torch.tensor(norm[0]).view(1,3,1,1)*255; sd=torch.tensor(norm[1]).view(1,3,1,1)*255
    def run(V):
        """背景の小片を捨ててから計算する（速さ 約2倍）。前景の広さが近い物どうしで束ねる"""
        W0=F.interpolate(torch.from_numpy(np.stack([v[1] for v in V]))[:,None].float(),size=(g,g),mode='area'); W1=F.max_pool2d(W0,3,1,1)[:,0].flatten(1); w_=W0[:,0].flatten(1); n=(W1>.05).sum(1); od=n.argsort(); T=torch.zeros(len(V),g*g,m.num_features,dtype=torch.float16); P=torch.zeros(len(V),m.num_features); pre=m.num_prefix_tokens; hook={}
        with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
            for i in range(0,len(V),48):
                ix=od[i:i+48]; k=int(n[ix].max()); sel=(W1[ix]+1e-3*w_[ix]).topk(k,1).indices.sort(1).values
                a=torch.from_numpy(np.stack([V[j][0] for j in ix])).permute(0,3,1,2).float(); a=F.interpolate(a,size=(sz,sz),mode='bicubic',antialias=True,align_corners=False).clamp(0,255); x=m._pos_embed(m.patch_embed((a-me)/sd)); x=m.norm_pre(x)
                x=torch.cat([x[:,:pre],x[:,pre:].gather(1,sel[...,None].expand(-1,-1,x.shape[2]))],1)
                for bl in m.blocks: x=bl(x)
                x=m.norm(x); P[ix]=F.normalize(m.forward_head(x).float(),dim=-1); f=F.normalize(x[:,pre:].float(),dim=-1).half(); tmp=torch.zeros(len(ix),g*g,f.shape[2],dtype=torch.float16); tmp.scatter_(1,sel[...,None].expand(-1,-1,f.shape[2]),f); T[ix]=tmp
        return T,P,w_
    Vq=[square(a,b) for a,b in zip(Q,qm)]; Tq,Pq,wq=run(Vq); Tc,Pc,wc=run(views(C,cm)); print('特徴',round(time.time()-t0),'s',flush=True)
    mu=Tc.float()[::7].flatten(0,1).mean(0); X=(Tc[::7].flatten(0,1)[(wc[::7].flatten()>.3)].float()-mu); _,V=torch.linalg.eigh(X.T@X); V=V[:,-256:]  # 256次元に縮めて速くする
    pj=lambda T:torch.cat([F.normalize((T[i:i+256].float()-mu)@V,dim=-1).bfloat16() for i in range(0,len(T),256)]); Tq,Tc=pj(Tq),pj(Tc)
    np.savez(f'tok/{st}_{tag}.npz',tq=Tq.float().half().numpy(),tc=Tc.float().half().numpy(),wq=wq.half().numpy(),wc=wc.half().numpy(),pq=Pq.numpy(),pc=Pc.numpy())
    nC=len(C); nV=len(Tc)//nC; yy,xx=torch.meshgrid(torch.arange(g),torch.arange(g),indexing='ij'); yy,xx=yy.flatten(),xx.flatten(); near=((yy[:,None]-yy[None]).abs()<=2)&((xx[:,None]-xx[None]).abs()<=2)
    glob=(Pq@Pc.T).view(len(Q),nC,nV).numpy(); G=np.zeros((len(Q),nC,nV),np.float32); L=np.zeros_like(G); bad=(wc<.3); K=Tc.flatten(0,1).T.contiguous(); area=(~bad).sum(1).clamp(min=1)
    with torch.inference_mode():
        for i in range(len(Q)):
            a=wq[i]>.3; a=a if a.sum()>4 else torch.ones_like(a); s=(Tq[i][a]@K).float().view(int(a.sum()),len(Tc),-1); s.masked_fill_(bad[None],-1); G[i]=s.amax(2).mean(0).view(nC,nV); s.masked_fill_(~near[a][:,None],0); f=s.amax(2).clamp(min=0).mean(0); b=s.amax(0).clamp(min=0).sum(1)/area; L[i]=((f+b)/2).view(nC,nV)
    np.savez(f'pm/{st}_{tag}.npz',cls=glob,glob=G,near=L); print(st,tag,'済み',round(time.time()-t0),'s',flush=True)
