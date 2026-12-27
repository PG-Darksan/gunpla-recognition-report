"""本番の100製品の頁から、学習と練習問題に使う写真の候補を選ぶ（本番の写真の元は `src` の印を付けて取得だけする）
   python 1_list.py  … kits100.json（2_parse_pages.py の出力）と legacy/meta.json から manifest.json を作る"""
import json,re
m=json.load(open('legacy/meta.json')); P={f"{k['cat']}/{k['kit']}":k for k in json.load(open('kits100.json'))}
OTHERS=re.compile(r'比較|並べ|並ん|一緒|集合|集結|記念写真|セット。|点セット|兄弟|加わ|通常版|旧キット|旧版|タバコ|煙草|たばこ|フィギュア|チーム')  # 他の製品が一緒に写る写真
WHOLE=re.compile(r'可動|素組|スタンド|ポーズ|背面|頭部|上半身|関節|変形|発光|LED|飛行|収納|装備|装着|合体|ハッチ'); BAD=re.compile(r'フレーム|ランナー|余剰|説明書|パッケージ|箱|デカール|シール|コアファイター|コア・ファイター|分解|外装|内部|底面|台座|塗装')
CAP=48; rows=[]; info={}; lack=[]
for k in m['kits']:
    g=re.search(r'reviews/([^/]+)/([^/]+)/',k['page_url']); key=f'{g[1]}/{g[2]}'; p=P[key]; ims=p['imgs']; cap=k['eval_caption'].strip()
    raw=[x for x in ims if x[2]==cap[:60]]
    L={r:[x for x in ims if x[1]==r and not OTHERS.search(x[2])] for r in('view','close','pose','other')}; L['exc']=[x for x in ims if x[1]=='exc' and WHOLE.search(x[2]) and not OTHERS.search(x[2]) and not BAD.search(x[2])]
    use=[]
    for r in('view','pose','close','other','exc'): use+=[(r,x) for x in L[r]][:max(0,CAP-len(use))]
    src={x[0] for x in raw}; n={}
    for r,x in use+[('src',x) for x in raw if x[0] not in {y[0] for _,y in use}]:
        n[r]=n.get(r,-1)+1; rows.append(dict(kit=k['id'],split='train',role=r,j=n[r],src=x[0] in src,cap=x[2],pos=x[3],url=f'https://www.dalong.net/reviews/{key}/th/s_{x[0][2:]}',file=f'{k["id"]}__{x[0][2:]}'))
    info[k['id']]=dict(name=k['name'],code=p['code'],grade=k['grade'],split='train',page=key)
    if len(raw)!=1: lack.append((k['id'],cap,[x[0] for x in raw]))
json.dump(dict(rows=rows,kits=info),open('manifest.json','w'),ensure_ascii=False)
from collections import Counter; c=Counter(r['kit'] for r in rows); print('写真',len(rows),'製品',len(info),'少ない順',c.most_common()[-14:],'元が1枚に決まらない物',lack)
