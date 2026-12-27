"""1条件の微調整と評価。 python train.py '{"name":"..","model":"siglip2_b16",...}'"""
import json,sys,time,os,copy,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
import zoo,aug
from collections import defaultdict
C=dict(name='x',model='vit_s16',mode='full',loss='arc',aug='strong',lr=None,samples=6000,P=16,K=3,ld=1.0,pdrop=0.5,size=224,kits=0,imgs=0,seed=0,margin=.3,scale=30.,alphas=[.25,.5,.75,1.],seen=True,threads=4,save=True,exclude='',extra='',lowmem=False)  # exclude：学習から外すキットの一覧（JSON の配列）のファイル名。extra：学習に足す写真（棚のカタログ写真等）の .npz。x＝写真、m＝切り抜き、k＝製品名。lowmem：10億個級のモデルを 16GB の計算機で全層学習する為の省メモリ版（lowmem.py）
BF16='amx_bf16' in open('/proc/cpuinfo').read()  # 対応していない CPU では低精度が逆に遅いので使わない
C.update(early=True,eval_every=25,patience=3,min_delta=0.)  # 早期停止：eval_every 歩毎に検証用キットで採点し、最高点を min_delta 点より多く上回らない事が patience 回続いたら打ち切る。samples は学習の長さの上限になる
C.update(curve='')  # 学習曲線用の問題（same100/6_curve.py の出力）。検証の度に、学習側と検証側の損失を、学習と同じ式で測って記録する。学習の結果は変わらない
C.update(json.loads(sys.argv[1])); torch.set_num_threads(C['threads']); torch.manual_seed(C['seed']); os.makedirs('runs',exist_ok=True)
D=json.load(open('sets.json')); R=json.load(open('rows.json')); X=np.load('X.npy',mmap_mode='r'); M=np.load('M.npy',mmap_mode='r'); E=np.load('E.npy',mmap_mode='r')
G=len(D['gal']); Q=D['Q']; qk=np.array([q[1] for q in Q]); qg=np.array([q[2] for q in Q]); qt=np.array([q[3] for q in Q]); ks=np.array(D['ksplit'])
rng=np.random.default_rng(C['seed']); by=defaultdict(list)
for i in D['train']: by[R[i]['kit']].append(i)
if C['exclude']: ex=set(json.load(open(C['exclude']))); by={k:v for k,v in by.items() if k not in ex}
PX=lambda i:(np.asarray(X[i]),np.asarray(M[i]))
if C['extra']:
    XE=np.load(C['extra']); f_=C['extra'][:-4]  # 写真は .npy に書き出してディスクから読む（全てメモリに載せると、大型のモデルで足りなくなる）
    for z in 'xm': os.path.exists(f'{f_}_{z}.npy') and os.path.getmtime(f'{f_}_{z}.npy')>=os.path.getmtime(C['extra']) or np.save(f'{f_}_{z}.npy',XE[z])
    xe,me_=(np.load(f'{f_}_{z}.npy',mmap_mode='r') for z in 'xm'); n0=len(X); PX=lambda i:(np.asarray(X[i]),np.asarray(M[i])) if i<n0 else (xe[i-n0],me_[i-n0])
    for j,k in enumerate(XE['k']): by.setdefault('+'+str(k),[]).append(n0+j)
tk=sorted(by)
if C['kits']: tk=sorted(rng.permutation(tk)[:C['kits']])
if C['imgs']: by={k:[v[j] for j in np.sort(rng.permutation(len(v))[:C['imgs']])] for k,v in by.items()}
lab={k:i for i,k in enumerate(tk)}
class DS(torch.utils.data.Dataset):
    def __init__(s,n): s.n=n
    def __len__(s): return s.n
    def __getitem__(s,b):
        r=np.random.default_rng((C['seed'],b)); ks_=r.permutation(len(tk))[:C['P']]; A=[];Y=[]
        for k in ks_:
            v=by[tk[k]]; js=r.permutation(len(v))[:C['K']] if len(v)>=C['K'] else r.integers(len(v),size=C['K'])
            for j in js: A.append(np.asarray(aug.train_aug(*PX(v[j]),r,C['size'],C['aug']))); Y.append(k)
        return np.stack(A),np.array(Y)
if C['lowmem'] and C['mode']!='frozen': import lowmem; BATCH=lowmem.prebuild(DS(C['samples']//(C['P']*C['K'])),C)  # モデルを読む前に作る（後から子プロセスを作ると記憶量が倍になる）
VIT=C['model'].startswith(('vit','siglip','dinov','clip')); CNN=C['model'] in('resnet50','mobilenetv3_l','effnetv2_s','convnext_t','convnext_t22k')
kw={}
if VIT and C['mode']!='frozen' and C['pdrop']: kw['patch_drop_rate']=C['pdrop']
model,norm=zoo.build(C['model'],img_size=C['size'] if C['size']!=224 else None,**kw)
if CNN: model=model.to(memory_format=torch.channels_last)
mean=torch.tensor(norm[0]).view(1,3,1,1)*255; std=torch.tensor(norm[1]).view(1,3,1,1)*255
def prep(a):
    x=(torch.from_numpy(a).permute(0,3,1,2).float()-mean)/std; return x.contiguous(memory_format=torch.channels_last) if CNN else x
def embed(m,idx,bs=64,E=E):
    m.eval(); o=[]
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16,enabled=BF16,cache_enabled=not C['lowmem']):
        for s in range(0,len(idx),bs):
            a=torch.from_numpy(np.stack([E[i] for i in idx[s:s+bs]])).permute(0,3,1,2).float()
            a=F.interpolate(a,size=(C['size'],)*2,mode='bicubic',antialias=True,align_corners=False).clamp(0,255); a=(a-mean)/std
            if CNN: a=a.contiguous(memory_format=torch.channels_last)
            o.append(F.normalize(m(a).float(),dim=-1))
    return torch.cat(o).numpy()
def metrics(ge,qe,sel,gallery=None):
    g=np.arange(G) if gallery is None else gallery; s=qe[sel]@ge[g].T; t=np.searchsorted(g,qk[sel]); own=s[np.arange(len(t)),t]; rk=(s>own[:,None]).sum(1)
    imp=s.copy(); imp[np.arange(len(t)),t]=-9; neg=imp.max(1); pos=s.max(1)
    from scipy.stats import rankdata
    r=rankdata(np.concatenate([pos,neg])); auc=(r[:len(pos)].sum()-len(pos)*(len(pos)+1)/2)/(len(pos)*len(neg))
    o=dict(n=int(len(t)),top1=float((rk==0).mean()*100),top5=float((rk<5).mean()*100),top8=float((rk<8).mean()*100),mrr=float((1/(rk+1)).mean()),auc=float(auc)); return o,rk
vi=np.where(qg=='val')[0]; ti=np.where(qg!='val')[0] if C['seen'] else np.where(qg=='test')[0]; vg=np.sort(np.concatenate([np.where(ks=='val')[0],np.where(ks=='train')[0][::2][:200]])); og=np.setdiff1d(np.arange(G),vg)
def val_score(m):
    """検証用キットだけで採点する（棚は検証用と学習用の一部。テスト用キットは使わない）"""
    gv=embed(m,vg); g=np.zeros((G,gv.shape[1]),np.float32); g[vg]=gv; q=np.zeros((len(Q),g.shape[1]),np.float32); q[vi]=embed(m,[G+i for i in vi]); s=report(g,q,'val',vg)['macro_top1']; return (s,q[vi]) if C['curve'] else s
def arc_loss(z,y):
    """学習と同じ式の損失（加工と写真の間引きは無し）。4種類の問題の平均"""
    with torch.no_grad(): c=torch.from_numpy(z)@F.normalize(W,dim=1).T; h=F.one_hot(y,len(tk)).bool(); return F.cross_entropy(torch.where(h,(c.clamp(-.9999,.9999).acos()+C['margin']).clamp(max=3.14).cos(),c)*C['scale'],y,reduction='none').numpy()
def curve_loss(m,qv):
    d=np.load(C['curve'],allow_pickle=False); o=[]
    for z,k,t in((embed(m,list(range(len(d['x']))),E=d['x']),d['k'],d['t']),(qv,qk[vi],qt[vi])): l=arc_loss(z,torch.tensor([lab[D['kits'][int(i)]] for i in k])); o.append(round(float(np.mean([l[t==T].mean() for T in('T1','T2','T3','T4')])),4))
    return o
class EarlyStop:
    """検証の点が一番高かった時の重みをディスクに置き、伸びなくなったら知らせる"""
    def __init__(s,m): s.m=m; s.f=f"runs/{C['name']}.best.pt"; s.log=[]; s.best=None; s.step=0; s.bad=0; s.sec=0
    def check(s,step):
        t=time.time(); ck=C['lowmem'] and hasattr(s.m,'set_grad_checkpointing'); ck and s.m.set_grad_checkpointing(False); v=val_score(s.m); v,L=(v[0],curve_loss(s.m,v[1])) if C['curve'] else (v,[]); ck and s.m.set_grad_checkpointing(True); s.log.append([step,round(v,2),*L])
        if step==0: s.sec+=time.time()-t; print(C['name'],'学習前',s.log[-1],flush=True); return False  # 学習曲線の始点。重みは選ばない
        if s.best is None or v>s.best+C['min_delta']: s.best=v; s.step=step; s.bad=0; torch.save(s.m.state_dict(),s.f)
        else: s.bad+=1
        s.sec+=time.time()-t; print(C['name'],'検証',step,round(v,2),*(['損失（学習側・検証側）',*L] if L else []),'最高',round(s.best,2),f'({s.step}歩目)',flush=True); return s.bad>=C['patience']
    def restore(s):  # 最高点の時の重みに戻す
        if s.step!=s.log[-1][0]: s.m.load_state_dict(torch.load(s.f,mmap=True,weights_only=True))
        C['lowmem'] or os.remove(s.f)  # 省メモリ版は、採点中に止まっても再開出来る様に、最後に消す
def report(ge,qe,grp,gallery=None):
    o={}
    for T in('T1','T2','T3','T4'): o[T]=metrics(ge,qe,np.where((qg==grp)&(qt==T))[0],gallery)[0]
    o['all']=metrics(ge,qe,np.where(qg==grp)[0],gallery)[0]; o['macro_top1']=float(np.mean([o[T]['top1'] for T in('T1','T2','T3','T4')])); o['macro_top5']=float(np.mean([o[T]['top5'] for T in('T1','T2','T3','T4')])); return o
class Lora(nn.Module):
    def __init__(s,l,r=16): super().__init__(); s.l=l; s.a=nn.Parameter(torch.randn(l.in_features,r)*.01); s.b=nn.Parameter(torch.zeros(r,l.out_features))
    def forward(s,x): return s.l(x)+(x@s.a@s.b)
t0=time.time(); base=(lowmem.spill(model,'base',C) if C['lowmem'] else {k:v.clone() for k,v in model.state_dict().items()}) if C['mode']!='frozen' else None; hist=[]; ntrain=0
lrd={'resnet50':2e-4,'mobilenetv3_l':3e-4,'effnetv2_s':2e-4,'convnext_t':5e-5,'convnext_t22k':5e-5}; lr=C['lr'] or lrd.get(C['model'],3e-5)
if C['mode'] not in('frozen',):
    nb=len(model.blocks) if VIT else 0; mode=C['mode']
    if mode=='head':
        for p in model.parameters(): p.requires_grad_(False)
    elif mode.startswith('last'):
        k=int(mode[4:])
        for n,p in model.named_parameters(): p.requires_grad_(any(n.startswith(f'blocks.{b}.') for b in range(nb-k,nb)) or n.startswith(('norm','attn_pool','fc_norm')))
    elif mode=='lora':
        for p in model.parameters(): p.requires_grad_(False)
        for b in model.blocks: b.attn.qkv=Lora(b.attn.qkv); b.mlp.fc1=Lora(b.mlp.fc1)
    dim=getattr(model,'head_hidden_size',None) or model.num_features; proj=nn.Linear(dim,dim,bias=False)
    with torch.no_grad(): proj.weight.copy_(torch.eye(dim))
    use_proj=mode=='head'; W=nn.Parameter(F.normalize(torch.randn(len(tk),dim),dim=1)); logs=nn.Parameter(torch.tensor(np.log(1/.07),dtype=torch.float32))
    class PW(nn.Module):
        def __init__(s,m,p): super().__init__(); s.m=m; s.p=p
        def forward(s,x): return s.p(s.m(x))
    final=PW(model,proj) if use_proj else model; es=EarlyStop(final) if C['early'] else None
    def group(n):
        if C['ld']==1 or not VIT: return 1.
        d=int(n.split('.')[1])+1 if n.startswith('blocks.') else 0 if n.startswith(('patch_embed','pos_embed','cls_token')) else nb+1
        return C['ld']**(nb+1-d)
    pg=[dict(params=[p],lr=lr*group(n),base=lr*group(n),weight_decay=.05 if p.ndim>1 else 0) for n,p in model.named_parameters() if p.requires_grad]
    if use_proj: pg.append(dict(params=[proj.weight],lr=1e-3,base=1e-3,weight_decay=0))
    if C['loss'] in('ce','arc'): pg.append(dict(params=[W],lr=1e-2,base=1e-2,weight_decay=0))
    if C['loss']=='supcon': pg.append(dict(params=[logs],lr=1e-3,base=1e-3,weight_decay=0))
    opt=None if C['lowmem'] else torch.optim.AdamW(pg); bs=C['P']*C['K']; steps=C['samples']//bs; dl=BATCH if C['lowmem'] else torch.utils.data.DataLoader(DS(steps),batch_size=None,shuffle=False,num_workers=1,prefetch_factor=4)
    if C['lowmem']: model.set_grad_checkpointing(True)
    model.train(); [m.eval() for m in model.modules() if isinstance(m,nn.BatchNorm2d)]
    with torch.no_grad():  # 分類重みを学習前の特徴の平均で初期化（少ない歩数でも安定させる）
        if C['loss'] in('ce','arc'):
            model.eval(); L=[]
            for s in range(0,len(tk),64):
                a=np.stack([np.asarray(aug.Image.fromarray(PX(by[k][0])[0]).resize((C['size'],)*2)) for k in tk[s:s+64]])
                with torch.autocast('cpu',torch.bfloat16,enabled=BF16,cache_enabled=not C['lowmem']): L.append(F.normalize(model(prep(a)).float(),dim=1))
            W.copy_(torch.cat(L)-torch.cat(L).mean(0)*.0); model.train(); [m.eval() for m in model.modules() if isinstance(m,nn.BatchNorm2d)]
    if C['lowmem']: lowmem.trim(); opt=lowmem.AdamW(pg); done,sec=lowmem.resume(C,model,W,opt,hist,es); ntrain=done*bs; t0=time.time()-sec if done else t0; saved=time.time()
    if es and C['curve'] and not hist: es.check(0); model.train(); [m.eval() for m in model.modules() if isinstance(m,nn.BatchNorm2d)]
    for st,(a,y) in enumerate(dl):
        if C['lowmem'] and st<done: continue
        a=torch.as_tensor(a).numpy(); y=torch.as_tensor(y); f=min(1,(st+1)/max(1,steps*.1))*(.5*(1+np.cos(np.pi*st/steps))*.98+.02)
        for g in opt.param_groups: g['lr']=g['base']*f
        with torch.autocast('cpu',torch.bfloat16,enabled=BF16,cache_enabled=not C['lowmem']): z=model(prep(a))
        z=z.float(); z=F.normalize(proj(z) if use_proj else z,dim=1); n=len(y)
        if C['loss'] in('ce','arc'):
            c=z@F.normalize(W,dim=1).T
            if C['loss']=='arc': th=c.clamp(-.9999,.9999).acos(); c=torch.where(F.one_hot(y,len(tk)).bool(),(th+C['margin']).clamp(max=3.14).cos(),c)
            loss=F.cross_entropy(c*C['scale'],y,label_smoothing=.1 if C['loss']=='ce' else 0)
        elif C['loss']=='supcon':
            s=z@z.T*logs.exp().clamp(max=100); s=s.masked_fill(torch.eye(n).bool(),-1e9); lp=s.log_softmax(1); pos=(y[:,None]==y[None]).float().fill_diagonal_(0); loss=-(lp*pos).sum(1).div(pos.sum(1)).mean()
        elif C['loss']=='triplet':
            d=1-z@z.T; same=y[:,None]==y[None]; hp=(d*same).max(1)[0]; hn=(d+same*9).min(1)[0]; loss=F.softplus((hp-hn)*10).mean()
        loss.backward(); C['lowmem'] or torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g['params']],1.); opt.step(); opt.zero_grad(set_to_none=True); hist.append(round(float(loss.detach()),4)); ntrain+=n
        if st%20==0 or (C['lowmem'] and st<3): print(C['name'],st,steps,hist[-1],round(time.time()-t0),'s',*([lowmem.mem()] if C['lowmem'] else []),flush=True)
        if es and ((st+1)%C['eval_every']==0 or st+1==steps):
            if es.check(st+1): break
            model.train(); [m.eval() for m in model.modules() if isinstance(m,nn.BatchNorm2d)]
        if C['lowmem'] and (st+1==steps or time.time()-saved>float(os.environ.get('CKPT_SEC',900))): lowmem.ckpt(C,st+1,model,W,opt,hist,time.time()-t0,es); saved=time.time()
    if es: es.restore()
    if mode=='lora':
        for b in model.blocks:
            for o,nme in((b.attn,'qkv'),(b.mlp,'fc1')):
                l=getattr(o,nme); 
                with torch.no_grad(): l.l.weight+=(l.a@l.b).T
                setattr(o,nme,l.l)
ttrain=time.time()-t0; res=dict(cfg=C,lr=lr,train_kits=len(tk),train_images=sum(len(by[k]) for k in tk),samples=ntrain,train_sec=round(ttrain),loss=[float(np.mean(hist[i:i+10])) for i in range(0,len(hist),10)])
if C['mode']!='frozen': res['early']=dict(max_steps=steps,steps=len(hist),best_step=es.step,val=es.log,val_sec=round(es.sec)) if es else None  # None は、早期停止なしで最後まで学習した結果
def full_eval(m):
    e=embed(m,list(range(G))+[G+i for i in range(len(Q))]); return e[:G],e[G:]
if C['mode']=='frozen':
    old=f"runs_t4hard/{C['name']}.npz"; res['alpha']=0
    if os.path.exists(old):  # T4を作り直した時の再利用（T1〜T3と棚の画像は同一）
        z=np.load(old); ge,qe=z['g'].astype(np.float32),z['q'].astype(np.float32); t4=np.where(qt=='T4')[0]; qe[t4]=embed(model,[G+i for i in t4])
    else: ge,qe=full_eval(model)
elif C['mode']=='head': ge,qe=full_eval(final); res['alpha']=1
else:
    if C['lowmem']: opt.free(); model.set_grad_checkpointing(False)
    ft=lowmem.spill(model,'ft',C) if C['lowmem'] else {k:v.clone() for k,v in model.state_dict().items()}; best=None;
    def mix(al):
        if C['lowmem']: lowmem.mix_(model,base,ft,al)
        else: model.load_state_dict({k:(base[k]+al*(ft[k]-base[k]) if ft[k].is_floating_point() else ft[k]) for k in ft})
    res['val_alpha']={}
    for al in C['alphas']:  # 学習前後の重みを混ぜる割合は、検証用50キットだけで選ぶ
        mix(al); gv=embed(model,vg); g=np.zeros((G,gv.shape[1]),np.float32); g[vg]=gv; q=np.zeros((len(Q),g.shape[1]),np.float32); q[vi]=embed(model,[G+i for i in vi]); s=report(g,q,'val',vg)['macro_top1']; res['val_alpha'][al]=s
        if best is None or s>best[0]: best=(s,al,g,q)
    al=best[1]; res['alpha']=al; mix(al); sd=model.state_dict(); ge,qe=best[2],best[3]; 
    if len(og): ge[og]=embed(model,og)  # 全製品が検証用の時は、残りの棚が無い（same100/）
    qe[ti]=embed(model,[G+i for i in ti])
    if C['save']: torch.save({k:v.half() if v.is_floating_point() else v for k,v in sd.items()},f"runs/{C['name']}.pt")
tg=np.where(ks=='test')[0] if (ks=='test').any() else np.arange(G)
for g in(('val','test','seen') if C['seen'] else ('val','test')): res[g]=report(ge,qe,g)
res['val_250']=report(ge,qe,'val',vg)
res['test_150']=report(ge,qe,'test',tg)
np.savez(f"runs/{C['name']}.npz",g=ge.astype(np.float32),q=qe.astype(np.float32)); json.dump(res,open(f"runs/{C['name']}.json",'w'),ensure_ascii=False); f=lambda d:' '.join(f"{d[T]['top1']:.1f}" for T in('T1','T2','T3','T4'))
print('DONE',C['name'],'train',round(ttrain),'s total',round(time.time()-t0),'s alpha',res['alpha'],res.get('val_alpha'),'| val',round(res['val']['macro_top1'],1),'| test',round(res['test']['macro_top1'],1),'[',f(res['test']),'] auc',round(res['test']['all']['auc'],3),*(('| seen',round(res['seen']['macro_top1'],1),'[',f(res['seen']),']') if C['seen'] else ()),flush=True)
if C['lowmem'] and C['mode']!='frozen': lowmem.clean(C)
