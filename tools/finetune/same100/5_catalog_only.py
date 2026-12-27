"""カタログの300枚（100製品×3枚）だけで学習する時の、作業場所を作る。変えるのは学習に使う写真だけで、検証・練習問題・本番は 3_sets.py と同じ物を使う
   python 5_catalog_only.py <3_sets.py を実行した作業場所>　… 今居る空の作業場所に X.npy・M.npy・rows.json・sets.json を作り、他は元の場所へのリンクにする
   その後は同じ手順（open/locate.py → run_queue.py same100/queue.json → open/match.py → 4_pick.py final）。FT_WORK は元の作業場所のままにする
   切り抜きの形は 5_prepare.py と同じ部品で求める。製品の位置を探す部品（open/locate.py）も、この300枚だけで学習される"""
import json,os,sys,numpy as np,torch
sys.path[:0]=[os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
src=os.path.abspath(sys.argv[1]); assert os.path.abspath('.')!=src and not os.path.exists('sets.json'),'空の作業場所で実行する'
import segt; sys.argv=['x',src+'/legacy/images']; import legacy as L
from PIL import Image
for f in('E.npy','prox.npz','prox.json','legacy','legacy_ex2.json','legacy100.npz','legacy100.json'): os.path.exists(f'{src}/{f}') and os.symlink(f'{src}/{f}',f)
F=[(k,v) for k in L.K for v in(1,2,3)]; N=L.N; X=np.stack([L.load(f'{src}/legacy/images/catalog_v{v}/{k}.webp') for k,v in F]); M=np.zeros((len(F),N,N),np.uint8); m=segt.load(); torch.set_num_threads(4)
for i,(k,v) in enumerate(F):  # 余白を除いた写真を 320px にして切り抜く（5_prepare.py と同じ）
    im=Image.open(f'{src}/legacy/images/catalog_v{v}/{k}.webp').convert('RGB'); s=N/max(im.size); im=im.resize((max(1,round(im.size[0]*s)),max(1,round(im.size[1]*s))),Image.BICUBIC); w,h=im.size
    x=torch.from_numpy(np.asarray(im.resize((320,320),Image.BILINEAR)).copy())[None].permute(0,3,1,2).float(); x=((x/x.amax()-segt.mean)/segt.std).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16): p=m(x)[0].float()[0,0].numpy()
    p=(p-p.min())/(np.ptp(p)+1e-6); y0,x0=(N-h)//2,(N-w)//2; M[i,y0:y0+h,x0:x0+w]=np.asarray(Image.fromarray((p*255).astype(np.uint8)).resize((w,h),Image.BILINEAR))
D=json.load(open(src+'/sets.json')); assert D['kits']==L.K; D['train']=list(range(len(F)))
np.save('X.npy',X); np.save('M.npy',M); json.dump([dict(kit=k,split='train',role='view',j=v-1,file=f'catalog_v{v}/{k}') for k,v in F],open('rows.json','w')); json.dump(D,open('sets.json','w'))
print('学習',len(F),'枚',len(L.K),'製品／切り抜きの面積 中央',round(float(np.median((M>127).mean((1,2)))),3),'小さ過ぎる物',[F[i] for i in np.where((M>100).sum((1,2))<200)[0]])
