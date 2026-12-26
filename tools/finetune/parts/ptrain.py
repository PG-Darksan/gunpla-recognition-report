"""部品の照合を学ぶ。 ptrain.py '{"name":"p1",...}'。対は pseudo.py が自動で作った物（練習問題・本番に関わるキットは入れない）"""
import sys,json,os,time,glob,numpy as np,torch,torch.nn.functional as F
from PIL import Image,ImageFilter
from scipy import ndimage as nd
from pfeat import square
from plcheck import pick
C=dict(name='p1',arch='dinov2_b14',size=168,steps=300,B=36,kits=3,k=90,freeze=4,lr=2e-5,thr=3.9,mg=.15,seed=0,ev=100,th=4,neg=12,selfp=.2,cw=.5,init='',pl=1,thr2=3.5,mg2=.5); C.update(json.loads(sys.argv[1])); DEV={'hg__h232','ib__ibh19','bf__bf34','age__agh08'}
def load():
    D={}
    for f in sorted(glob.glob('pl/*.npz')):
        k=os.path.basename(f)[:-4]
        if k in DEV: continue
        if C['pl']==2:  # 学習済みのモデルで付け直した対
            if not os.path.exists(f'pl2/{k}.npz'): continue
            from plcheck2 import pick2
            z,P=pick2(k); P=[(z['A'][i],z['B'][j],s_) for i,j,s_,m,r in P if s_>=C['thr2'] and m>=C['mg2'] and abs(r)<.35]
            if len(P)>=5: D[k]=P
            continue
        z=np.load(f,allow_pickle=True)
        if min(z['glob'].shape[0],z['glob'].shape[2])<8: continue
        P,_=pick(z); P=[(z['A'][i],z['B'][j],s) for i,j,s,m,r in P if s>=C['thr'] and m>=C['mg'] and abs(r)<.35]
        if len(P)>=5: D[k]=P
    return D
def shift(c,r):  # 色だけ違う偽物（同じ型の色違いキット）
    h=np.asarray(Image.fromarray(c).convert('HSV')).astype(int); s=np.median(h[...,1]); v=np.median(h[...,2])
    if s>70: h[...,0]=(h[...,0]+r.integers(35,220))%256; h[...,1]=np.clip(h[...,1]*r.uniform(.5,1.2),0,255); return np.asarray(Image.fromarray(h.astype(np.uint8),'HSV').convert('RGB'))
    col=np.array(Image.new('HSV',(1,1),(int(r.integers(256)),int(r.integers(120,230)),255)).convert('RGB').getpixel((0,0)))/255 if r.random()<.6 else np.ones(3); g=r.uniform(.3,.5) if v>150 else 1.; o=c.astype(float); o=o*g if v>150 else 255-(255-o)*r.uniform(.35,.6); o=o*col; return o.clip(0,255).astype(np.uint8)
def view(x,r,role,fake=False):
    _,_,c,m=x; c=shift(c,r) if fake else c
    if role=='q' and r.random()<.4: m=nd.binary_dilation(np.pad(m,4),iterations=int(r.integers(1,4))); c=np.pad(c,((4,4),(4,4),(0,0)),mode='edge')
    if role=='c' and r.random()<.3: m=nd.binary_dilation(m,iterations=int(r.integers(1,4)))
    a,b=square(c,m,n=C['size'],pad=r.uniform(.02,.14),ang=r.uniform(0,360) if r.random()<.75 else 90*int(r.integers(4)),flip=r.random()<.5); im=Image.fromarray(a)
    if r.random()<.5: n=int(r.integers(56,C['size'])); im=im.resize((n,n),Image.BILINEAR).resize((C['size'],)*2,Image.BICUBIC)
    a=np.asarray(im).astype(np.float32); g=r.uniform(.8,1.15)+r.uniform(-.05,.05,3); a=np.where(b[...,None],((a-128)*r.uniform(.8,1.2)+128)*g,128); return a.clip(0,255).astype(np.uint8),b
class DS(torch.utils.data.Dataset):
    def __init__(s,D): s.D=D; s.k=list(D); s.w=np.array([min(len(D[k]),40) for k in s.k],float); s.w/=s.w.sum()
    def __len__(s): return C['steps']
    def __getitem__(s,i):
        r=np.random.default_rng((C['seed'],i)); ks=r.choice(len(s.k),C['kits'],replace=False,p=s.w); P=[(k,j) for k in ks for j in r.permutation(len(s.D[s.k[k]]))[:C['B']//C['kits']]]; Q=[];K=[]
        for k,j in P:
            a,b,_=s.D[s.k[k]][j]; u=r.random()
            if u<C['selfp']/2: a=b
            elif u<C['selfp']: b=a
            Q.append(view(a,r,'q')); K.append(view(b,r,'c'))
        N=r.permutation(len(P))[:C['neg']]
        for n in N: k,j=P[n]; K.append(view(s.D[s.k[k]][j][1],r,'c',True))
        T=np.zeros((len(P),len(K)),bool)  # 左右の双子（形も色も同じ）は、違うとも同じとも教えない
        for x,(k,j) in enumerate(P):
            for y,(k2,j2) in enumerate(P):
                if x!=y and k==k2: T[x,y]=twin(s.D[s.k[k]],s.k[k],j,j2)
        return tuple(torch.from_numpy(np.stack(v)) for v in([q[0] for q in Q],[q[1] for q in Q],[q[0] for q in K],[q[1] for q in K]))+(torch.from_numpy(T),)
TW={}
def small(m):
    s=square(np.zeros(m.shape+(3,),np.uint8),m,n=32)[1]; return s
def twin(P,k,i,j):
    if (k,i,j) in TW: return TW[k,i,j]
    m,n=(small(P[x][1][3]) for x in(i,j)); o=max((m&v).sum()/max(1,(m|v).sum()) for f in(n,n[:,::-1]) for v in(np.rot90(f,q) for q in range(4))); a,b=(np.median(P[x][1][2][P[x][1][3]],0) for x in(i,j)); TW[k,i,j]=TW[k,j,i]=bool(o>.84 and np.abs(a-b).sum()<45); return TW[k,i,j]
def evalp(net,st='pdev',rot=12):
    from pfeat import ANG
    from peval import show
    d=np.load(st+'.npz'); M=np.load(st+'_mask.npz'); net.eval(); V=lambda A,Ms,an:[square(a,m,n=C['size'],ang=g) for a,m in zip(A,Ms) for g in an]
    def enc(v):
        o=[]
        with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
            for i in range(0,len(v),64): c,t,k=net.encode(torch.from_numpy(np.stack([a[0] for a in v[i:i+64]])).permute(0,3,1,2).float(),torch.from_numpy(np.stack([a[1] for a in v[i:i+64]]))); n=net.g**2-t.shape[1]; o.append((c,F.pad(t,(0,0,0,n)),F.pad(k,(0,n))))
        return tuple(torch.cat(x) for x in zip(*o))
    an=[i*360//rot for i in range(rot)]; q=enc(V(d['Q'],M['q'],[0])); c=enc(V(d['C'],M['c'],an)); S=[]
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
        for i in range(0,len(q[0]),8): a,b=net.parts(tuple(x[i:i+8] for x in q),c); S.append(torch.stack([a,b],-1).float())
    S=torch.cat(S).view(len(q[0]),len(d['C']),rot,2).numpy(); net.train(); return S,d
if __name__=='__main__':
    torch.set_num_threads(C['th']); torch.manual_seed(C['seed']); from pnet import Net; from peval import show; D=load(); print(C['name'],'キット',len(D),'対',sum(map(len,D.values())),flush=True); net=Net(C['arch'],C['size']); C['init'] and net.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(f"pr/{C['init']}.pt",map_location='cpu',weights_only=True).items()}); net.train()
    H=[p for n,p in net.named_parameters() if not n.startswith('m.')]; B=[p for n,p in net.named_parameters() if n.startswith('m.') and not any(n.startswith(f'm.blocks.{i}.') for i in range(C['freeze'])) and not n.startswith(('m.patch_embed','m.pos_embed','m.cls'))]
    for n,p in net.named_parameters(): p.requires_grad_(any(p is q for q in H+B))
    o=torch.optim.AdamW([dict(params=B,lr=C['lr'],weight_decay=.05),dict(params=H,lr=1e-3,weight_decay=0)]); L0=[g['lr'] for g in o.param_groups]; t0=time.time(); sp=[]; os.makedirs('pr',exist_ok=True); logf=open(f"pr/{C['name']}.log",'w')
    def ev(st):
        S,d=evalp(net,rot=4); a=net.a.detach().numpy(); s=(S*a).sum(-1).max(2); ok=show(f"{C['name']} {st}歩",s,d['y'],d['t']); torch.save({k:v.half() if v.is_floating_point() else v for k,v in net.state_dict().items()},f"pr/{C['name']}.pt")
    for st,(qa,qm,ka,km,T) in enumerate(torch.utils.data.DataLoader(DS(D),batch_size=None,num_workers=1,prefetch_factor=4)):
        f=min(1,(st+1)/25)*(.5*(1+np.cos(np.pi*st/C['steps']))*.95+.05)
        for g,l in zip(o.param_groups,L0): g['lr']=l*f
        with torch.autocast('cpu',torch.bfloat16): q=net.encode(qa.permute(0,3,1,2).float(),qm,C['k'],C['freeze']); c=net.encode(ka.permute(0,3,1,2).float(),km,C['k'],C['freeze']); s=net.sim(q,c)
        s=s.float()*net.t.exp(); n=len(q[0]); y=torch.arange(n); x=s.masked_fill(T,-1e4); l1=(F.cross_entropy(x,y)+F.cross_entropy(x[:,:n].T,y))/2; lab=torch.zeros_like(s); lab[y,y]=1; w=(~T).float(); bce=F.binary_cross_entropy_with_logits(s+net.b,lab,reduction='none')*w; l2=(bce*lab).sum()/n+(bce*(1-lab)).sum()/n
        (l1+C['cw']*l2).backward(); torch.nn.utils.clip_grad_norm_(H+B,1.); o.step(); o.zero_grad(set_to_none=True); sp.append((l1.item(),l2.item(),(x.argmax(1)==y).float().mean().item()))
        if st%20==0 or st==5: m=np.mean(sp[-20:],0); print(C['name'],st,'損失 %.3f %.3f 当たり %.2f'%tuple(m),round(time.time()-t0),'s',flush=True)
        if (st+1)%C['ev']==0: ev(st+1)
