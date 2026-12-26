"""製品の位置を見付ける小さな頭（DINOv2 B/14 は固定）。合成写真では切り抜きの形が正解になる。学習は100問と練習問題に出ない112製品だけ"""
import sys,os
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import sys,json,os,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
import zoo,aug
from multiprocessing import Pool
torch.set_num_threads(int(os.environ.get('TH','4'))); SZ=336; G=SZ//14
D=json.load(open('sets.json')); R=json.load(open('rows.json')); X=np.load('X.npy',mmap_mode='r'); M=np.load('M.npy',mmap_mode='r'); ex=set(json.load(open('legacy_ex2.json'))); TR=[i for i in D['train'] if R[i]['kit'] not in ex and R[i]['role']!='close']; NEG=[i for i in D['train'] if R[i]['kit'] not in ex and R[i]['role']=='close']
def mk(j):
    r=np.random.default_rng(90000+j); i=TR[r.integers(len(TR))]; a,m=np.asarray(X[i]),np.asarray(M[i])
    if r.random()<.15: return a,(m>127).astype(np.uint8)
    # room() と同じ合成を、切り抜きの形も一緒に作る：製品だけ白、背景は黒の写真で同じ乱数を使う
    st=r.bit_generator.state; im=aug.room(a,m,r,'train',.22,.95,20,(.35,1.15),(.5,1.),.3); r.bit_generator.state=st; keep=(aug.room_bg,aug.cast,aug.occlude); w=np.full_like(a,255); 
    aug.room_bg=lambda g,s,n:(keep[0](g,s,n),aug.Image.new('RGB',(n,n)))[1]; aug.cast=lambda g,rn,s,*d:(keep[1](g,rn,s,*d),g)[1]; aug.occlude=lambda g,rn,lo,hi:(keep[2](g,rn,lo,hi),g)[1]
    try: k=aug.room(w,m,r,'train',.22,.95,20,(.35,1.15),(.5,1.),.3)
    finally: aug.room_bg,aug.cast,aug.occlude=keep
    return np.asarray(im),(np.asarray(k).mean(2)>90).astype(np.uint8)
def tokens(m,A,bs=32):
    me=torch.tensor(norm[0]).view(1,3,1,1)*255; sd=torch.tensor(norm[1]).view(1,3,1,1)*255; o=[]
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
        for s in range(0,len(A),bs): a=torch.from_numpy(np.asarray(A[s:s+bs])).permute(0,3,1,2).float(); a=F.interpolate(a,size=(SZ,SZ),mode='bicubic',antialias=True,align_corners=False).clamp(0,255); o.append(m.forward_features((a-me)/sd)[:,1:].float().half())
    return torch.cat(o)
class Head(nn.Module):
    def __init__(s,d=768): super().__init__(); s.n=nn.LayerNorm(d); s.a=nn.Conv2d(d,128,1); s.b=nn.Conv2d(128,128,3,padding=1); s.c=nn.Conv2d(128,1,1)
    def forward(s,t): x=s.n(t.float()).transpose(1,2).reshape(len(t),-1,G,G); x=F.gelu(s.a(x)); x=x+F.gelu(s.b(x)); return s.c(x)[:,0]
def boxes(p,pad=.12):  # p：0〜1の地図。一番大きな塊を、少し余白を付けた正方形で囲む
    from scipy import ndimage as nd; B=[]
    for a in p:
        t=max(.35,min(.5,a.max()*.6)); l,n=nd.label(a>t,structure=np.ones((3,3)))
        if n==0: B.append((0,0,1,1)); continue
        w=nd.sum(a,l,range(1,n+1)); big=w.max(); ys,xs=np.where(np.isin(l,[i+1 for i,v in enumerate(w) if v>.25*big])); x0,x1,y0,y1=xs.min()/G,(xs.max()+1)/G,ys.min()/G,(ys.max()+1)/G; c=((x0+x1)/2,(y0+y1)/2); s=min(1,max(x1-x0,y1-y0)*(1+2*pad)); s=max(s,.2); x=min(max(0,c[0]-s/2),1-s); y=min(max(0,c[1]-s/2),1-s); B.append((x,y,x+s,y+s))
    return np.array(B)
def load(): m,n=zoo.build('dinov2_b14',img_size=SZ); m.eval(); return m,n
def apply(s,m,h): q=np.load(f'{s}.npz')['Q']; p=torch.cat([h(tokens(m,q[i:i+64])).sigmoid() for i in range(0,len(q),64)]).detach().numpy(); np.save(f'{s}_map.npy',p); np.save(f'{s}_box.npy',boxes(p)); print(s,'済み',p.shape)
if __name__=='__main__':
    if len(sys.argv)>1:  # locate.py <問題の名前>…　学習済みの頭で、位置を求める
        m,norm=load(); h=Head(); h.load_state_dict(torch.load('det_head.pt',weights_only=True)); [apply(s,m,h) for s in sys.argv[1:]]; sys.exit()
    n=int(os.environ.get('N','2400')); t=time.time()
    with Pool(4) as p: r=p.map(mk,range(n),chunksize=32)
    A=np.stack([a for a,_ in r]); Y=torch.from_numpy(np.stack([y for _,y in r])).float()[:,None]; Y=F.interpolate(Y,size=(G,G),mode='area')[:,0]; print('合成',round(time.time()-t),'s',float(Y.mean()),flush=True)
    m,norm=load(); Z=tokens(m,A); print('特徴',round(time.time()-t),'s',flush=True)
    torch.manual_seed(0); h=Head(); o=torch.optim.AdamW(h.parameters(),1e-3,weight_decay=.05); nt=n-200; E=12; S=E*(nt//48); k=0
    for e in range(E):
        for b in torch.randperm(nt)[:nt//48*48].view(-1,48):
            for g in o.param_groups: g['lr']=1e-3*(1-k/S)
            l=h(Z[b]); y=Y[b]; pr=l.sigmoid(); loss=F.binary_cross_entropy_with_logits(l,y)+1-(2*(pr*y).sum((1,2))+1).div(pr.sum((1,2))+y.sum((1,2))+1).mean(); loss.backward(); o.step(); o.zero_grad(); k+=1
    with torch.inference_mode(): p=h(Z[nt:]).sigmoid(); a=(p>.5); b=(Y[nt:]>.5); print('重なり(IoU)',float(((a&b).sum((1,2))+1).div((a|b).sum((1,2))+1).mean()),round(time.time()-t),'s')
    torch.save(h.state_dict(),'det_head.pt')
    apply('prox',m,h)
