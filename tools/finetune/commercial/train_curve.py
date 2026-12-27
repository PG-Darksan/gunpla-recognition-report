"""1モデルの全層学習。学習損失・検証損失を記録し、検証損失で早期停止する
   train_curve.py '{"model":"vit_b16","arm":"plain"}'   arm：plain＝輪郭強調なし、edge＝あり（6_batches.py と curve_*.npz の強調を使う）
   上限（steps）を 150 より長くすると、同じ学習用の写真を繰り返し使う。早期停止が掛かるかを確かめる時に使う
   損失は ArcFace（margin 0.3、scale 30）。検証損失は、学習に出ない系列の60製品・240問・別の場所の背景で、棚の写真3枚の平均を製品の代表とし、学習と同じ式で計算する
   学習側も、学習に使う60製品・240問を全く同じ測り方で測る（バッチの損失は、製品の数も加工も違うので、検証損失と高さを直接は比べられない）
   検証損失が patience 回続けて最小を更新出来なければ止め、最小の時の重みに戻す。テストの製品は、ここでは一切使わない"""
import sys,os,json,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F,base,zoo,feats,lowmem
C=dict(model='vit_b16',arm='plain',lr=3e-5,steps=150,eval_every=15,patience=3,margin=.3,scale=30.,pdrop=.5,seed=0,shelf='o'); C.update(json.loads(sys.argv[1])); C['name']=f"{C['model']}_{C['arm']}"+(f"_{C['steps']}" if C['steps']!=150 else ''); torch.set_num_threads(4); torch.manual_seed(C['seed']); os.makedirs('runs',exist_ok=True); os.makedirs('spill',exist_ok=True)
BIG=C['model']=='siglip2_g16'; V=json.load(open('batches/info.json'))['variant'] if C['arm']=='edge' else None; T=json.load(open('train.json'))
model,norm=zoo.build(C['model'],patch_drop_rate=C['pdrop']); BX=np.load(f"batches/{C['arm']}.x.npy",mmap_mode='r'); BY=np.load('batches/y.npy')
def arc(c,y): th=c.clamp(-.9999,.9999).acos(); return F.cross_entropy(torch.where(F.one_hot(y,c.shape[1]).bool(),(th+C['margin']).clamp(max=3.14).cos(),c)*C['scale'],y)
def ruler(st,n=60):
    J=json.load(open(st+'.json'))['Q']; k=[i for i,x in enumerate(J) if 0<=x[1]<n]; Co,Q,_,_=feats.data(st,V); Co=np.load(st+'.npz')['C'] if C['shelf']=='o' else Co; return Co[:n*3],Q[k],torch.tensor([J[i][1] for i in k]),[J[i][2] for i in k]
RU={s:ruler(s) for s in('curve_tr','val')}
def measure():
    BIG and model.set_grad_checkpointing(False); o={}
    for s,(c,q,y,t) in RU.items():
        e=feats.embed(model,norm,c); e=F.normalize(e.view(len(c)//3,3,-1).mean(1),dim=1); f=feats.embed(model,norm,q); d=f@e.T; h=(d.argmax(1)==y).numpy(); o[s]=[round(float(arc(d,y)),4),round(float(np.mean([h[[x==k for x in t]].mean() for k in('T1','T2','T3','T4')])*100),2)]
    BIG and model.set_grad_checkpointing(True); model.train(); return o
class Stop: pass
es=Stop(); es.log=[]; es.best=None; es.step=0; es.bad=0; es.sec=0; BEST=f"runs/{C['name']}.pt"
def check(st):
    t=time.time(); o=measure(); v=o['val'][0]; es.log.append([st,*o['curve_tr'],*o['val']])
    if es.best is None or v<es.best: es.best=v; es.step=st; es.bad=0; torch.save({k:x.half() if x.is_floating_point() else x for k,x in model.state_dict().items()},BEST+'.tmp'); os.replace(BEST+'.tmp',BEST)
    else: es.bad+=1
    es.sec+=time.time()-t; print(C['name'],'検証',st,'学習側',o['curve_tr'],'検証側',o['val'],'最小',es.best,f'({es.step}歩目)',round(time.time()-t),'s',flush=True); return es.bad>=C['patience']
dim=model.num_features; W=nn.Parameter(F.normalize(torch.randn(T['n'],dim),dim=1)); cfg=dict(params=[W],lr=1e-2,base=1e-2,weight_decay=0)
pg=[dict(params=[p],lr=C['lr'],base=C['lr'],weight_decay=.05 if p.ndim>1 else 0) for p in model.parameters() if p.requires_grad]+[cfg]; hist=[]; t0=time.time(); CK=f"spill/{C['name']}.ckpt.pt"
if not os.path.exists(CK):
    X=np.load('X.npy',mmap_mode='r'); e=feats.embed(model,norm,np.stack([X[T['imgs'][str(k)][0]] for k in T['kits']]))
    with torch.no_grad(): W.copy_(e)
    print('分類の重みの初期値',round(time.time()-t0),'s',flush=True); check(0)
lowmem.trim(); opt=lowmem.AdamW(pg,small=100_000 if BIG else 10**12); done,sec=lowmem.resume(dict(C,early=False),model,W,opt,hist,es); t0=time.time()-sec if done else t0; BIG and model.set_grad_checkpointing(True); model.train(); saved=time.time(); S=C['steps']; stop=False
for st in range(done,S):
    f=min(1,(st+1)/(S*.1))*(.5*(1+np.cos(np.pi*st/S))*.98+.02)
    for g in opt.param_groups: g['lr']=g['base']*f
    y=torch.from_numpy(BY[st%len(BY)])
    with torch.autocast('cpu',torch.bfloat16,cache_enabled=not BIG): z=model(feats.prep(BX[st%len(BY)],norm))
    loss=arc(F.normalize(z.float(),dim=1)@F.normalize(W,dim=1).T,y); loss.backward(); opt.step(); hist.append(round(float(loss.detach()),4)); del z,loss
    if st%5==0: print(C['name'],st,hist[-1],round(time.time()-t0),'s',lowmem.mem(),flush=True)
    if (st+1)%C['eval_every']==0: stop=check(st+1)
    if stop: break
    if (BIG or S>150) and time.time()-saved>(1200 if BIG else 300): lowmem.ckpt(C,st+1,model,W,opt,hist,time.time()-t0,es); saved=time.time()
json.dump(dict(cfg=C,variant=V,train_products=T['n'],loss=hist,check=[dict(zip(('step','train_loss','train_top1','val_loss','val_top1'),l)) for l in es.log],best_step=es.step,stopped_at=len(hist),early=stop,sec=round(time.time()-t0),check_sec=round(es.sec)),open(f"runs/{C['name']}.json",'w'),indent=1)
os.path.exists(CK) and os.remove(CK); print('済み',C['name'],'止めた所',len(hist),'使う重み',es.step,round(time.time()-t0),'s',flush=True)
