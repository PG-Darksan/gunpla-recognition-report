"""ページから写真を取り出し、説明文で「全身・アップ・ポーズ・除外」に分ける。
  python 2_parse_pages.py <ページの場所> kits.json"""
import re, json, sys, html
from pathlib import Path
from collections import Counter
P=Path(sys.argv[1]); out=[]
EXC=re.compile(r'並べ|並ん|比較|タバコ|煙草|余剰|余り|デカール|シール|フィギュア|台座|スタンド|ランナー|フレーム|内部|外装|分解|コアファイター|コックピット|コクピット|底面|説明書|パッケージ|箱|塗装|ハンド|手首|関節|可動|パーツ|変形|戦闘機|モビルアーマー|MA形態|飛行形態|収納|合体|一緒|左が|右が|両者|通常版|旧|他の|写真提供|発光|LED|ユニット|組み立')
POSE=re.compile(r'ポーズ|アクション|射撃|構え|出撃|斬|攻撃|発射|持たせ|装備状態|飛行|キック|立ち')
CLOSE=re.compile(r'上半身|各部アップ|胸|顔|頭部|アップショット|ボディ|背面|脚部|バストアップ')
for f in sorted(P.glob('*.html')):
    s=f.read_text(encoding='utf-8',errors='replace'); c,k=f.stem.split('__')
    t=re.search(r'<h1 class="kit-name">(.*?)</h1>',s,re.S); code=re.search(r'kit-code">(.*?)<',s); g=re.search(r'kit-grade">(.*?)<',s)
    if not t: continue
    name=html.unescape(t.group(1)).strip()
    items=[(m[1],html.unescape(m[2]).strip()) for m in re.finditer(r'<a href="(p/[^"]+\.jpg)"[^>]*data-caption="([^"]*)"',s)]
    imgs=[]; seen=set(); phase='pre'; 
    for i,(u,cap) in enumerate(items):
        if u in seen: continue
        seen.add(u); base=re.sub(r'\s*[（(]\d+/\d+[)）]','',cap)
        if '様々な角度' in base or (base=='' and i<=8): r='view'
        elif base=='' : r='other'
        elif EXC.search(base): r='exc'
        elif POSE.search(base): r='pose'
        elif CLOSE.search(base): r='close'
        else: r='other'
        imgs.append((u,r,cap[:60],i))
    out.append(dict(cat=c,kit=k,name=name,code=(code.group(1).strip() if code else ''),grade=(g.group(1) if g else ''),imgs=imgs))
json.dump(out,open(sys.argv[2],'w'),ensure_ascii=False)
print(len(out)); 
for r in ('view','close','pose','other','exc'): 
    n=[sum(x[1]==r for x in o['imgs']) for o in out]; print(r,sum(n),'kits>=2:',sum(v>=2 for v in n),'>=4:',sum(v>=4 for v in n))
ok=[o for o in out if sum(x[1]=='view' for x in o['imgs'])>=3 and sum(x[1] in('close','pose') for x in o['imgs'])>=2]
print('usable',len(ok),'nocode',sum(not o['code'] for o in ok))
for o in ok[:6]: print(o['cat'],o['kit'],o['name'],o['code'],[(x[1],x[2][:18]) for x in o['imgs'][:14]])
