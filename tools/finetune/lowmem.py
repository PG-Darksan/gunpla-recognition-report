"""10億個級のモデルを 16GB の計算機（GPU 無し）で全層学習する為の部品。train.py の lowmem=true から使う。

学習の手順は通常版と同じで、置き場所だけを変える。
  - 途中の値を持たず、ブロック毎に計算し直す（timm の grad checkpointing）
  - 勾配と Adam の状態を 16ビット（bfloat16）で持つ。2次の状態は1歩の変化が丸めで消えるので、確率的に丸める
  - 学習前後の重みはディスクに置き、必要な所だけ読む
  - 学習バッチは先に全部作っておく（中身は通常版と同じ）
  - 途中の状態を約15分毎に保存し、計算機が止まっても続きから再開する
"""
import ctypes,hashlib,json,os,time,numpy as np,torch
libc=ctypes.CDLL('libc.so.6'); libc.mallopt(-3,1<<20); libc.mallopt(-1,1<<20)  # 1MB 以上の領域は、使い終わったらすぐ OS に返す（断片化で数GB 溜まるのを防ぐ）
B=torch.bfloat16
_ds=None
def _one(i): return _ds[i]
def prebuild(ds,C):
    """全歩数分の学習バッチを作り、ディスクに置く。同じ条件なら使い回す"""
    global _ds; from multiprocessing import get_context
    key={k:C[k] for k in('samples','P','K','size','aug','kits','imgs','seed','exclude','extra')}; os.makedirs('batches',exist_ok=True); f='batches/'+hashlib.md5(json.dumps(key,sort_keys=True).encode()).hexdigest()[:10]
    if not os.path.exists(f+'.y.npy'):
        _ds=ds; t=time.time(); O=np.lib.format.open_memmap(f+'.x.npy','w+',np.uint8,(len(ds),C['P']*C['K'],C['size'],C['size'],3)); Y=[]
        with get_context('fork').Pool(4) as p:
            for i,(a,y) in enumerate(p.imap(_one,range(len(ds)))): O[i]=a; Y.append(y)
        O.flush(); np.save(f+'.y.npy',np.stack(Y)); _ds=None; print('batches',len(ds),round(time.time()-t),'s',flush=True)
    X=np.load(f+'.x.npy',mmap_mode='r'); Y=np.load(f+'.y.npy'); return [(X[i],Y[i]) for i in range(len(X))]
def spill(model,tag,C):
    os.makedirs('spill',exist_ok=True); f=f"spill/{C['name']}.{tag}.pt"; torch.save(model.state_dict(),f); return torch.load(f,mmap=True,weights_only=True)
def trim(): import gc; gc.collect(); libc.malloc_trim(0)
def mem(): return ' '.join(f'{k}={int(l.split()[1])/1e6:.1f}GB' for l in open('/proc/self/status') for k in('RssAnon','VmHWM') if l.startswith(k))
def ckpt(C,st,model,W,opt,hist,sec,es=None):
    """st 歩目迄の状態を保存する。書き終わってから入れ替えるので、途中で落ちても前の分が残る"""
    f=f"spill/{C['name']}.ckpt.pt"; ps=[p for g in opt.param_groups for p in g['params']]
    torch.save(dict(cfg={k:v for k,v in C.items() if k!='threads'},st=st,model=model.state_dict(),W=W.data,opt=[opt.st[p] for p in ps],t=opt.t,hist=hist,sec=sec,rng=torch.get_rng_state(),es=dict(log=es.log,best=es.best,step=es.step,bad=es.bad,sec=es.sec) if es else None),f+'.tmp')
    fd=os.open(f+'.tmp',os.O_RDONLY); os.fsync(fd); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd); os.replace(f+'.tmp',f)
def resume(C,model,W,opt,hist,es=None):
    """保存した状態が有れば読み込み、(済んだ歩数, 掛かった秒数) を返す"""
    f=f"spill/{C['name']}.ckpt.pt"
    if not os.path.exists(f): return 0,0
    d=torch.load(f,mmap=True,weights_only=True); assert all(C[k]==v for k,v in {'early':False,**d['cfg']}.items()),'保存した時と条件が違う'  # 早期停止を足す前の保存も読める
    with torch.no_grad():
        for k,v in model.state_dict().items(): v.copy_(d['model'][k])
        W.copy_(d['W'])
        for p,(m,v) in zip([p for g in opt.param_groups for p in g['params']],d['opt']): opt.st[p][0].copy_(m); opt.st[p][1].copy_(v)
    if es and d.get('es'): es.__dict__.update(d['es'])
    opt.t=d['t']; hist.extend(d['hist']); torch.set_rng_state(d['rng'].clone()); print(C['name'],'再開',d['st'],'歩目から',flush=True); return d['st'],d['sec']
def clean(C):  # 採点迄終わったら、置いていた重みを消す
    for f in[f"spill/{C['name']}.{t}.pt" for t in('base','ft','ckpt')]+[f"runs/{C['name']}.best.pt"]: os.path.exists(f) and os.remove(f)
def mix_(model,base,ft,al):
    """model ← base + al × (ft − base)。1個ずつ書き込む"""
    with torch.no_grad():
        for k,v in model.state_dict().items(): v.copy_(torch.lerp(base[k],ft[k],float(al)) if v.is_floating_point() else ft[k])
def sround(x):
    """正の値を、期待値がずれない様に bfloat16 へ丸める（下位16ビットに乱数を足して切り捨て）"""
    i=x.view(torch.int32); i.add_(torch.randint(0,65536,i.shape,dtype=torch.int32)).bitwise_and_(-65536); return x.to(B)
class AdamW:
    """torch.optim.AdamW と同じ式。全体の勾配の大きさでの制限（既定 1.0）もここで行う"""
    def __init__(s,pg,betas=(.9,.999),eps=1e-8,clip=1.,small=100_000):
        s.param_groups=[dict(g) for g in pg]; s.b=betas; s.eps=eps; s.clip=clip; s.t=0; s.g={}; s.st={}; s.h=[]
        for g in s.param_groups:
            for p in g['params']:
                ty=B if p.numel()>small else torch.float32; s.st[p]=(torch.zeros_like(p,dtype=ty),torch.zeros_like(p,dtype=ty)); s.h.append(p.register_post_accumulate_grad_hook(s._take))
    def _take(s,p):  # 勾配が出来た瞬間に 16ビットへ移し、32ビットの物は捨てる
        s.g[p]=p.grad.to(s.st[p][0].dtype) if p not in s.g else (s.g[p].float()+p.grad).to(s.st[p][0].dtype); p.grad=None
    @torch.no_grad()
    def step(s):
        s.t+=1; b1,b2=s.b; n=sum(float(g.float().square().sum(dtype=torch.float64)) for g in s.g.values())**.5; c=min(1.,s.clip/(n+1e-6)); s.norm=n
        for G in s.param_groups:
            for p in G['params']:
                g=s.g.pop(p,None)
                if g is None: continue
                g=g.float().mul_(c); m,v=s.st[p]; m1=m.float().mul_(b1).add_(g,alpha=1-b1); v1=v.float().mul_(b2).addcmul_(g,g,value=1-b2); p.mul_(1-G['lr']*G['weight_decay'])
                p.addcdiv_(m1,(v1/(1-b2**s.t)).sqrt_().add_(s.eps),value=-G['lr']/(1-b1**s.t)); m.copy_(m1); v.copy_(sround(v1) if v.dtype==B else v1)
    def zero_grad(s,set_to_none=True): s.g.clear()
    def free(s): [h.remove() for h in s.h]; s.st.clear(); s.g.clear(); s.param_groups=[]; s.h=[]
