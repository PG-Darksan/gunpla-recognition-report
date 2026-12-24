"""機体コードと名前で系列をまとめ、同じ系列が学習とテストに跨らない様に分ける"""
import json,re,random
from collections import Counter,defaultdict
K=json.load(open('kits.json')); sel=lambda o,r:[x for x in o['imgs'] if x[1]==r]
K=[o for o in K if len(sel(o,'view'))>=3 and len(sel(o,'close'))+len(sel(o,'pose'))>=2]
STOP={'ガンダム','クリア','クリアカラー','バージョン','カラー','セット','モード','フル','アーマー','タイプ','専用','チタニウムフィニッシュ','メタリック','コーティング','パーツ','リアル','グレード','ガンプラ','スペシャル','エディション','ウェポン','カスタム','ユニット','パック','シャア','モビルスーツ','ナラティブ','アニメ','イメージ','ソード','シールド','ライフル','ブースター','コンプリート','リミテッド','ブラック','ホワイト','レッド','ブルー','グリーン','ゴールド','シルバー','クリスタル','キャンペーン','ベース','スケール','バンダイ','プラモデル','ノーマル','プラス','マーク','マスター','オリジン','ジ','ザ','オブ','アンド','フォーム','システム','ハイ','スーパー','ニュー','ネオ'}
par={}
def find(a):
    par.setdefault(a,a)
    while par[a]!=a: par[a]=par[par[a]]; a=par[a]
    return a
for i,o in enumerate(K):
    codes=re.findall(r'[A-Z]{2,5}-?[0-9]{2,3}',(o['code']+' '+o['name']).upper()); codes=[re.sub('-','',c) for c in codes if not c.startswith(('HG','MG','RG','PG','VER'))]
    toks=[t for t in re.findall(r'[ァ-ヴー・]{2,}',o['name']) for t in t.split('・') if len(t)>=2 and t not in STOP]
    toks=[re.sub(r'^ガンダム|ガンダム$','',t) or t for t in toks]
    o['toks']=codes+[t for t in toks if t not in STOP and len(t)>=2]
    for t in o['toks']+[f'kit{i}']: par[find(t)]=find(f'kit{i}')
G=defaultdict(list)
for i,o in enumerate(K): G[find(f'kit{i}')].append(i)
sz=sorted(map(len,G.values()),reverse=True); print('kits',len(K),'groups',len(G),'largest',sz[:10])
rng=random.Random(7); gs=sorted(G.values(),key=lambda g:(len(g),g)); big=[g for g in gs if len(g)>12]; small=[g for g in gs if len(g)<=12]; rng.shuffle(small)
sp={}; n={'test':0,'val':0}
for g in small:
    k='test' if n['test']<150 else 'val' if n['val']<50 else 'train'
    if k!='train': n[k]+=len(g)
    for i in g: sp[i]=k
for g in big:
    for i in g: sp[i]='train'
print(Counter(sp.values()))
rows=[]
for i,o in enumerate(K):
    v=sel(o,'view')[:6]; c=sel(o,'close')[:3]; p=sel(o,'pose'); p=[p[j] for j in sorted(rng.sample(range(len(p)),min(5,len(p))))]
    for r,L in (('view',v),('close',c),('pose',p)):
        for j,x in enumerate(L): rows.append(dict(kit=f"{o['cat']}/{o['kit']}",split=sp[i],role=r,j=j,url=f"https://www.dalong.net/reviews/{o['cat']}/{o['kit']}/th/s_{x[0][2:]}",file=f"{o['cat']}__{o['kit']}__{r}{j}.jpg"))
json.dump(dict(rows=rows,kits={f"{o['cat']}/{o['kit']}":dict(name=o['name'],code=o['code'],grade=o['grade'],split=sp[i]) for i,o in enumerate(K)}),open('manifest.json','w'),ensure_ascii=False)
print('images',len(rows),Counter((r['split'],r['role']) for r in rows))
print('test ex',[K[i]['name'] for i in list(sp) if sp[i]=='test'][:15])
