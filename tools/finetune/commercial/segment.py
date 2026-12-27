"""写真の中の製品の形を求める小さな部品。DINOv2 B/14（固定）の特徴と写真そのものを使い、学習用の製品と学習用の背景の合成写真だけで学習する
   segment.py train → seg.pt　／　segment.py apply <名前.npz>… → <名前>_map.npy（288px の地図）・<名前>_box.npy"""
import sys,json,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,base,aug,zoo
from multiprocessing import Pool
SZ=336; G=24
class Net(nn.Module):
    def __init__(s):
        super().__init__(); c=lambda i,o,st=1:nn.Sequential(nn.Conv2d(i,o,3,st,1),nn.GroupNorm(4,o),nn.GELU())
        s.n=nn.LayerNorm(768); s.p=nn.Conv2d(768,96,1); s.e1=c(3,16,2); s.e2=c(16,32,2); s.e3=c(32,64,2); s.d3=c(160,64); s.d2=c(96,32); s.d1=c(48,16); s.o=nn.Conv2d(16,1,1)
    def forward(s,x,t):
        u=lambda a,b:F.interpolate(a,size=b.shape[-2:],mode='bilinear',align_corners=False); a=s.e1(x); b=s.e2(a); c=s.e3(b); t=s.p(s.n(t.float()).transpose(1,2).reshape(len(t),768,G,G)); y=s.d3(torch.cat([u(t,c),c],1)); y=s.d2(torch.cat([u(y,b),b],1)); return s.o(s.d1(torch.cat([u(y,a),a],1)))[:,0]
def tokens(m,norm,A,bs=32):
    me=torch.tensor(norm[0]).view(1,3,1,1)*255; sd=torch.tensor(norm[1]).view(1,3,1,1)*255; o=[]
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
        for s in range(0,len(A),bs): a=torch.from_numpy(np.asarray(A[s:s+bs])).permute(0,3,1,2).float(); a=F.interpolate(a,size=(SZ,SZ),mode='bicubic',antialias=True,align_corners=False).clamp(0,255); o.append(m.forward_features((a-me)/sd)[:,1:].float().half())
    return torch.cat(o)
def boxes(p,pad=.08):
    from scipy import ndimage as nd; g=np.asarray(F.avg_pool2d(torch.from_numpy(p.astype(np.float32))[:,None],12)[:,0]); B=[]; n=g.shape[1]
    for a in g:
        t=max(.3,min(.5,a.max()*.6)); l,c=nd.label(a>t,structure=np.ones((3,3)))
        if c==0: B.append((0,0,1,1)); continue
        w=nd.sum(a,l,range(1,c+1)); ys,xs=np.where(np.isin(l,[i+1 for i,v in enumerate(w) if v>.25*w.max()])); x0,x1,y0,y1=xs.min()/n,(xs.max()+1)/n,ys.min()/n,(ys.max()+1)/n; s=min(1,max(.15,max(x1-x0,y1-y0)*(1+2*pad))); x=min(max(0,(x0+x1)/2-s/2),1-s); y=min(max(0,(y0+y1)/2-s/2),1-s); B.append((x,y,x+s,y+s))
    return np.array(B)
def load(): m,n=zoo.build('dinov2_b14',img_size=SZ); m.eval(); h=Net(); h.load_state_dict(torch.load('seg.pt',weights_only=True)); h.eval(); return m,n,h
def predict(z,A,bs=32):
    m,n,h=z; o=[]
    with torch.inference_mode():
        for s in range(0,len(A),bs): a=np.asarray(A[s:s+bs]); t=tokens(m,n,a); x=torch.from_numpy(a).permute(0,3,1,2).float()/127.5-1; o.append(F.interpolate(h(x,t)[:,None],size=(288,288),mode='bilinear',align_corners=False)[:,0].sigmoid().half().numpy())
    return np.concatenate(o)
def mk(j):
    D=T['kits']; r=np.random.default_rng((31,j)); i=T['imgs'][str(D[r.integers(len(D))])]; i=i[r.integers(len(i))]; a,m=np.asarray(X[i]),np.asarray(M[i]); u=r.random()
    if u<.08: return a,m
    if u<.8: return base.with_mask(lambda a,m,g:aug.room(a,m,g,'train',.25,.9,20,(.35,1.15),(.5,1.),.3),a,m,r)
    return base.with_mask(lambda a,m,g:aug.composite(a,m,g,'train',.4,1.,rot=20),a,m,r)
if __name__=='__main__':
    torch.set_num_threads(4)
    if sys.argv[1]=='apply':
        z=load()
        for f in sys.argv[2:]: p=predict(z,np.load(f)['Q']); np.save(f[:-4]+'_map.npy',p); np.save(f[:-4]+'_box.npy',boxes(p)); print(f,p.shape,flush=True)
        sys.exit()
    T=json.load(open('train.json')); X=np.load('X.npy',mmap_mode='r'); M=np.load('M.npy',mmap_mode='r'); t0=time.time(); N=2600; nv=200
    with Pool(4) as p: r=p.map(mk,range(N),chunksize=32)
    A=np.stack([a for a,_ in r]); Y=torch.from_numpy(np.stack([y for _,y in r])); m,norm=zoo.build('dinov2_b14',img_size=SZ); m.eval(); Z=tokens(m,norm,A); print('準備',round(time.time()-t0),'s',flush=True)
    torch.manual_seed(0); h=Net(); o=torch.optim.AdamW(h.parameters(),2e-3,weight_decay=.02); nt=N-nv; E=7; S=E*(nt//16); k=0; x=lambda b:torch.from_numpy(A[b.numpy()]).permute(0,3,1,2).float()/127.5-1; y=lambda b:F.avg_pool2d(Y[b][:,None].float()/255,2)[:,0]
    for e in range(E):
        for b in torch.randperm(nt)[:nt//16*16].view(-1,16):
            for g in o.param_groups: g['lr']=2e-3*min(1,(k+1)/50)*(1-k/S)
            with torch.autocast('cpu',torch.bfloat16): l=h(x(b),Z[b])
            l=l.float(); q=y(b); p=l.sigmoid(); loss=F.binary_cross_entropy_with_logits(l,q)+1-(2*(p*q).sum((1,2))+1).div(p.sum((1,2))+q.sum((1,2))+1).mean(); loss.backward(); o.step(); o.zero_grad(); k+=1
        print(e,round(float(loss.detach()),3),round(time.time()-t0),'s',flush=True)
    h.eval(); b=torch.arange(nt,N)
    with torch.inference_mode(): p=h(x(b),Z[b])>0; q=y(b)>.5; print('学習に使わなかった合成写真での重なり(IoU)',round(float(((p&q).sum((1,2))+1).div((p|q).sum((1,2))+1).mean()),3))
    torch.save(h.state_dict(),'seg.pt')
