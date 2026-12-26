"""ABO（Amazon Berkeley Objects、CC BY 4.0）の椅子・ソファから、学習／検証／テスト／未知の製品を選び、写真の一覧を作る
   作業フォルダの中で実行する。abo/listings/metadata/*.gz と abo/spins.csv.gz を先に置く → pick.json
   同じ系列（Andover、Aiden 等の商品名、同じ型番）は、必ず1つの組だけに入れる"""
import json,gzip,glob,csv,re,collections,numpy as np
T=('CHAIR','SOFA','STOOL_SEATING','OTTOMAN','BENCH'); S=collections.defaultdict(dict)
for r in csv.DictReader(gzip.open('abo/spins.csv.gz','rt')): S[r['spin_id']][int(r['azimuth'])]=r['path']
def en(d,k): v=d.get(k) or []; e=[x['value'] for x in v if x.get('language_tag','en').startswith('en')]; return (e or [x['value'] for x in v] or [''])[0]
L={}
for f in sorted(glob.glob('abo/listings/metadata/*.gz')):
    for l in gzip.open(f,'rt'):
        d=json.loads(l); s=d.get('spin_id')
        if s in S and len(S[s])==72 and d['product_type'][0]['value'] in T: L.setdefault(s,dict(id=d['item_id'],spin=s,type=d['product_type'][0]['value'],name=en(d,'item_name'),brand=en(d,'brand'),color=en(d,'color'),model=(d.get('model_number') or [{'value':''}])[0]['value']))
L=sorted(L.values(),key=lambda d:d['spin'])
BR=re.compile(r'^(amazon[\s-]*brand|marca amazon|marque amazon|amazon[\s-]*marke|marchio amazon|movian amazon-marke|ravenna home|stone\s*&\s*beam|stone and beam|rivet|movian|alkove|infinite home|amazon ?basics|amazoncommercial|the fair trade|solimo)[\s\-–—,:]*',re.I)
# 系列名ではない、一般の単語。これだけの名前の製品は、型番と見た目で系列を決める
GEN=set('modern classic mid century contemporary traditional tufted high low back st set of an a the and with casual cottage rustic industrial vintage upholstered leather faux velvet wood wooden metal dining chair chairs sofa couch loveseat sectional ottoman stool bar counter bench accent office desk swivel recliner storage round square button nailhead arm armchair living room kitchen adjustable height folding padded solid design home furniture small large black white grey gray blue brown beige green red'.split())
def words(n):
    while True:
        m=BR.sub('',n.strip())
        if m==n.strip(): break
        n=m
    return re.findall(r"[^\W\d_]{2,}",n.lower())
P=list(range(len(L)))
def find(i):
    while P[i]!=i: P[i]=P[P[i]]; i=P[i]
    return i
key={}
for i,d in enumerate(L):
    w=[x for x in words(d['name'])[:6] if x not in GEN]; ks=[('n',w[0])] if w else [('g',d['name'][:40].lower())]
    m=re.sub(r'[^A-Z0-9]','',d['model'].upper())
    if len(m)>=5: ks.append(('m',m[:6]))
    d['series']=ks[0][1]
    for k in ks: P[find(i)]=find(key.setdefault(k,i))
F=collections.defaultdict(list)
for i,d in enumerate(L): F[find(i)].append(i)
rng=np.random.default_rng(2026); fam=sorted(F.values(),key=lambda v:v[0]); order=rng.permutation(len(fam)); out={k:[] for k in('test','val','unknown','train')}; want=dict(test=130,val=130,unknown=60)  # 見分けの付かない重複を後で外すので、多めに取る
for s,n in want.items():
    for o in order:
        v=fam[o]
        if v is None or not 2<=len(v)<=20 or len(out[s])>=n: continue  # 色違い・仕様違いの有る系列だけを使う（1つだけの製品は簡単過ぎる）
        out[s]+=[(i,int(o)) for i in rng.permutation(v)[:6]]; fam[o]=None
out['train']=[(i,int(o)) for o in order if fam[o] is not None for i in rng.permutation(fam[o])[:12]]
R=[dict(L[i],split=s,fam=o) for s,v in out.items() for i,o in v]
nv=dict(train=10,val=14,test=14,unknown=14)
for d in R:
    a0=int(rng.integers(72)); cat=[(a0+x)%72 for x in(0,24,48)]; rest=[a for a in range(72) if min(min((a-c)%72,(c-a)%72) for c in cat)>=3]  # 棚の写真は120度ずつ3方向。問題は、棚のどの写真からも15度以上離れた向き
    d['views']=[(a,'cat' if a in cat else 'q',S[d['spin']][a]) for a in cat+[int(x) for x in rng.permutation(rest)[:nv[d['split']]-3]]]
json.dump(R,open('pick.json','w'),ensure_ascii=False); print(len(L),'製品',len(F),'系列',{s:(len(v),len({o for _,o in v})) for s,v in out.items()},'写真',sum(len(d['views']) for d in R))
