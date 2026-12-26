"""学習に足す製品を選ぶ。本番の120製品とも、練習・検証の製品とも、名前と型式の系列が重ならない物だけを使う
   more_kits.py list <作業場所>  → <作業場所>/manifest.json（この後、その場所で 4_crawl_images.py と 5_prepare.py を実行する）
   more_kits.py pack <作業場所>  → extra.npz（train.py の "extra" に渡す）"""
import json,os,random,sys,numpy as np
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
act,O=sys.argv[1:3]
if act=='list':
    from wide_judge import toks,fam
    m=json.load(open('legacy/meta.json')); ex=set(json.load(open('legacy_ex2.json'))); S=json.load(open('sets.json')); old=set(S['kits']); hv={k for k,s in zip(S['kits'],S['ksplit']) if s!='train'}|set(json.load(open('prox.json'))['kits']); idx={f"{k['cat']}/{k['kit']}":k for k in json.load(open('kits_wide.json'))}
    av=[toks(k['name']) for k in m['kits']+m['unknowns']]+[toks(idx[k]['name'],idx[k]['code']) for k in hv if k in idx]; rng=random.Random(7); rows=[]; kits={}
    for i,k in idx.items():
        t=toks(k['name'],k['code'])
        if i in old or i in ex or any(fam(t,x) for x in av): continue
        s=lambda r:[x for x in k['imgs'] if x[1]==r]; v,c,p=s('view')[:6],s('close')[:3],s('pose'); p=[p[j] for j in sorted(rng.sample(range(len(p)),min(5,len(p))))]
        if len(v)+len(c)+len(p)<4: continue
        kits[i]=dict(name=k['name'],code=k['code'],grade=k['grade'],split='train')
        for r,L in(('view',v),('close',c),('pose',p)): rows+=[dict(kit=i,split='train',role=r,j=j,url=f"https://www.dalong.net/reviews/{i}/th/s_{x[0][2:]}",file=f"{i.replace('/','__')}__{r}{j}.jpg") for j,x in enumerate(L)]
    os.makedirs(O,exist_ok=True); json.dump(dict(rows=rows,kits=kits),open(O+'/manifest.json','w'),ensure_ascii=False); print('製品',len(kits),'写真',len(rows))
else:
    R=json.load(open(O+'/rows.json')); X=np.load(O+'/X.npy',mmap_mode='r'); M=np.load(O+'/M.npy',mmap_mode='r'); a=(np.asarray(M)>127).mean((1,2)); ok=np.where((a>.01)&(a<.9))[0]; np.savez('extra.npz',x=np.asarray(X)[ok],m=np.asarray(M)[ok],k=np.array([R[i]['kit'] for i in ok])); print('学習に足す写真',len(ok),'製品',len({R[i]['kit'] for i in ok}))
