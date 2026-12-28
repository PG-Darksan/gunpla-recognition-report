"""公開されている学習済みの CNN を再学習し、写真を100製品のどれかに直接分類する（画像検索ではなく、最後の層が100製品の点を出す）
   python cnn.py '{"name":"c_convnext_b","model":"convnext_b"}'　… 3_sets.py（カタログだけなら 5_catalog_only.py）を実行した作業場所で動かす
   学習写真、加工（room）、48枚×500回、検証用の問題は、画像検索のモデル（queue.json）と同じ。損失は普通の交差エントロピー
   "ckpt":true：途中の値を計算し直して記憶量を減らす（ConvNeXt-L を 16GB で学習する時に使う。学習の式は変わらない）
   出力：runs/<名前>.pt（検証の点が一番高い時の重み）と runs/<名前>.json"""
import json,os,sys,time,numpy as np,torch,torch.nn as nn,torch.nn.functional as F
sys.path[:0]=[os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import aug,zoo
from collections import defaultdict
TI=('T1','T2','T3','T4')
def network(name,drop=0.):
    m,norm=zoo.build(name,drop_path_rate=drop); m.reset_classifier(100); return m.to(memory_format=torch.channels_last),norm
class Batches(torch.utils.data.Dataset):
    """train.py と同じ選び方：1回に16製品、1製品3枚"""
    def __init__(s,C):
        D=json.load(open('sets.json')); R=json.load(open('rows.json')); s.X,s.M=(np.load(f,mmap_mode='r') for f in('X.npy','M.npy')); s.C=C; s.K=D['kits']; s.by=defaultdict(list)
        for i in D['train']: s.by[R[i]['kit']].append(i)
        assert set(s.by)==set(s.K)
    def __len__(s): return s.C['steps']
    def __getitem__(s,b):
        r=np.random.default_rng((s.C['seed'],b)); A=[]; Y=[]
        for k in r.permutation(100)[:16]:
            v=s.by[s.K[k]]; js=r.permutation(len(v))[:3] if len(v)>=3 else r.integers(len(v),size=3)
            for j in js: A.append(np.asarray(aug.train_aug(np.asarray(s.X[v[j]]),np.asarray(s.M[v[j]]),r,224,s.C['aug']))); Y.append(k)
        return np.stack(A),np.array(Y)
def prep(a,norm):
    a=torch.as_tensor(np.asarray(a)).permute(0,3,1,2).float()
    if a.shape[-1]!=224: a=F.interpolate(a,size=(224,224),mode='bicubic',antialias=True,align_corners=False).clamp(0,255)
    return ((a-torch.tensor(norm[0]).view(1,3,1,1)*255)/(torch.tensor(norm[1]).view(1,3,1,1)*255)).contiguous(memory_format=torch.channels_last)
def predict(m,norm,A,bs=32):
    """分類の点（100製品）と、最後の層の手前の特徴を返す"""
    m.eval(); S=[]; Z=[]
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16):
        for s in range(0,len(A),bs): z=m.forward_head(m.forward_features(prep(A[s:s+bs],norm)),pre_logits=True); S.append(m.get_classifier()(z).float()); Z.append(F.normalize(z.float(),dim=1))
    return torch.cat(S).numpy(),torch.cat(Z).numpy()
def tiers(s,q,T): ok=s.argmax(1)==q; return [float(ok[T==t].mean()*100) for t in TI]
def main(C):
    torch.set_num_threads(4); torch.manual_seed(C['seed']); os.makedirs('runs',exist_ok=True); D=json.load(open('sets.json')); vi=[i for i,q in enumerate(D['Q']) if q[2]=='val']; vq=np.array([D['Q'][i][1] for i in vi]); vT=np.array([D['Q'][i][3] for i in vi]); V=np.load('E.npy',mmap_mode='r')[[100+i for i in vi]]
    ds=Batches(C); m,norm=network(C['model'],C['drop_path']); C['ckpt'] and m.set_grad_checkpointing(True); head={id(p) for p in m.get_classifier().parameters()}
    pg=[dict(params=[p],base=C['head_lr'] if id(p) in head else C['lr'],weight_decay=.05 if p.ndim>1 else 0) for p in m.parameters()]; opt=torch.optim.AdamW(pg); log=[]; hist=[]; best=(-1,0); bad=0; t0=time.time()
    for st,(a,y) in enumerate(torch.utils.data.DataLoader(ds,batch_size=None,num_workers=1,prefetch_factor=4)):
        if st==0 or st%C['eval_every']==0: m.train(); [x.eval() for x in m.modules() if isinstance(x,nn.BatchNorm2d)]  # 枚数が少ないので、BN の統計は公開モデルの物を使う
        f=min(1,(st+1)/(C['steps']*.1))*(.5*(1+np.cos(np.pi*st/C['steps']))*.98+.02)
        for g in opt.param_groups: g['lr']=g['base']*f
        with torch.autocast('cpu',torch.bfloat16): z=m(prep(a,norm))
        loss=F.cross_entropy(z.float(),torch.as_tensor(y),label_smoothing=.1); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),1.); opt.step(); opt.zero_grad(set_to_none=True); hist.append(float(loss.detach()))
        if st%10==0: print(C['name'],st,round(hist[-1],3),round(time.time()-t0),'s',flush=True)
        if (st+1)%C['eval_every']==0 or st+1==C['steps']:
            v=float(np.mean(tiers(predict(m,norm,V)[0],vq,vT))); log.append([st+1,round(v,2)])
            if v>best[0]: best=(v,st+1); bad=0; torch.save({k:x.half() if x.is_floating_point() else x for k,x in m.state_dict().items()},f"runs/{C['name']}.pt")
            else: bad+=1
            print(C['name'],'検証',*log[-1],'最高',round(best[0],2),f'({best[1]}回目)',flush=True)
            if bad>=C['patience']: break
    json.dump(dict(cfg=C,train_images=sum(map(len,ds.by.values())),params=sum(p.numel() for p in m.parameters()),steps=len(hist),best_step=best[1],best_val=best[0],val=log,loss=[float(np.mean(hist[i:i+10])) for i in range(0,len(hist),10)],train_sec=round(time.time()-t0)),open(f"runs/{C['name']}.json",'w')); print('DONE',C['name'],best,round(time.time()-t0),'s')
if __name__=='__main__': main({**dict(name='x',model='convnext_b',lr=1e-4,head_lr=1e-3,steps=500,eval_every=50,patience=3,aug='room',drop_path=.1,seed=0,ckpt=False),**json.loads(sys.argv[1])})
