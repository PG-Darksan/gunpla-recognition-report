"""追加の比較: (1) 切り抜き前処理だけで足りるか (2) モデルの組み合わせ (3) カタログ枚数"""
import json,sys,os,numpy as np,torch,torch.nn.functional as F,zoo
from PIL import Image
BF16='amx_bf16' in open('/proc/cpuinfo').read()  # 対応していない CPU では低精度が逆に遅いので使わない
torch.set_num_threads(int(os.environ.get('TH','4'))); D=json.load(open('sets.json')); Q=D['Q']; G=len(D['gal']); E=np.load('E.npy',mmap_mode='r'); R=json.load(open('rows.json'))
qk=np.array([q[1] for q in Q]); qg=np.array([q[2] for q in Q]); qt=np.array([q[3] for q in Q]); use=np.where(qg!='seen')[0]
def model(tag):  # 'frozen:vit_b16' か 'runs/x.pt:vit_b16'
    f,n=tag.rsplit(':',1); m,norm=zoo.build(n)
    if f!='frozen': m.load_state_dict({k:v.float() if v.is_floating_point() else v for k,v in torch.load(f,weights_only=True).items()})
    return m.eval(),norm
def embed(m,norm,A,bs=64):
    me=torch.tensor(norm[0]).view(1,3,1,1)*255; sd=torch.tensor(norm[1]).view(1,3,1,1)*255; o=[]
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16,enabled=BF16):
        for s in range(0,len(A),bs):
            a=torch.from_numpy(np.stack([np.asarray(x) for x in A[s:s+bs]])).permute(0,3,1,2).float(); a=F.interpolate(a,size=(224,224),mode='bicubic',antialias=True,align_corners=False).clamp(0,255); o.append(F.normalize(m((a-me)/sd).float(),dim=-1))
    return torch.cat(o).numpy()
if sys.argv[1]=='seg':  # 検証・テストの問題画像を切り抜き、カタログと同じ灰色の背景に置く
    import segt; m=segt.load(); O=np.lib.format.open_memmap('ES.npy','w+',np.uint8,(len(use),288,288,3))
    for s in range(0,len(use),16):
        A=np.stack([E[G+i] for i in use[s:s+16]]); x=F.interpolate(torch.from_numpy(A).permute(0,3,1,2).float(),size=(320,320),mode='bilinear',antialias=True,align_corners=False); x=x/x.amax((1,2,3),keepdim=True)
        with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16,enabled=BF16): y=m(((x-segt.mean)/segt.std).contiguous(memory_format=torch.channels_last))[0].float()
        y=F.interpolate(y,size=(288,288),mode='bilinear',align_corners=False)[:,0].numpy()
        for j,(a,p) in enumerate(zip(A,y)):
            p=(p-p.min())/(np.ptp(p)+1e-6); ys,xs=np.where(p>.5); out=np.empty_like(a); out[:]=(205,205,203)
            if len(ys)<400: O[s+j]=a; continue
            c=(a*p[...,None]+out*(1-p[...,None])).astype(np.uint8); b=(xs.min(),ys.min(),xs.max()+1,ys.max()+1); im=Image.fromarray(c).crop(b); k=270/max(im.size); im=im.resize((max(1,int(im.size[0]*k)),max(1,int(im.size[1]*k))),Image.BICUBIC); W=Image.fromarray(out); W.paste(im,((288-im.size[0])//2,(288-im.size[1])//2)); O[s+j]=np.asarray(W)
    O.flush(); print('seg done',len(use))
elif sys.argv[1]=='embseg':
    O=np.load('ES.npy',mmap_mode='r'); m,n=model(sys.argv[2]); np.save(f'extra_seg_{sys.argv[3]}.npy',embed(m,n,O)); print('ok',sys.argv[3])
elif sys.argv[1]=='mv':  # 問題に使っていない写真を棚に足す（全キットに最大3枚）
    X=np.load('X.npy',mmap_mode='r'); qi={q[0] for q in Q}; kid={k:i for i,k in enumerate(D['kits'])}; add=[]
    from collections import defaultdict
    c=defaultdict(list)
    for i,r in enumerate(R):
        if r['role']=='view' and r['j']>0 and i not in qi and r['kit'] in kid: c[kid[r['kit']]].append(i)
    add=[(k,i) for k,v in c.items() for i in v[:3]]; m,n=model(sys.argv[2]); np.savez(f'extra_mv_{sys.argv[3]}.npz',k=np.array([a for a,_ in add]),e=embed(m,n,[X[i] for _,i in add])); print('ok mv',len(add))
