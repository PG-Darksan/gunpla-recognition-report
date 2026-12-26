"""部品照合の学習に使うキットを選ぶ。本番の部品キットと未知の部品の元の系列、型番の本番 100+20 種の系列、練習問題の4種は除く"""
import re,glob,json,os,random,html
ex=set(x.replace('/','__') for x in json.load(open('legacy_ex2.json'))); dev={'hg__h232','ib__ibh19','bf__bf34','age__agh08'}; ng=re.compile(json.load(open('parts_exclude.json')),re.I)  # 本番の部品キットと未知の部品の元の系列を表す正規表現。公開しない為、作業フォルダに置く
c=[]
for f in sorted(glob.glob('dl_info/*.html')):
    k=os.path.basename(f)[:-5]; h=open(f,encoding='utf-8',errors='replace').read(); t=re.search(r'<title>(.*?)</title>',h,re.S); t=html.unescape(t.group(1)).strip() if t else ''
    P=re.findall(r'<a href="(p/[^"]+)"',h); r=[a for a in P if re.search(r'_r\d+\.jpg$',a)]; j=[a for a in P if re.search(r'_j_\w+\.jpg$',a)]
    if not(4<=len(r)<=16 and 3<=len(j)<=9) or k in ex or k in dev or ng.search(t) or k.split('__')[0] in('mg','rg'): continue
    c.append((k,t,len(r),len(j)))
random.Random(5).shuffle(c); print(len(c)); drop=set(json.load(open('parts_drop.json'))) if os.path.exists('parts_drop.json') else set(); c=[a for a in c[:80] if a[0] not in drop]; json.dump(c,open('pkits.json','w'),ensure_ascii=False); open('pk.txt','w').write(' '.join(a[0] for a in c)); print(sum(a[2]+a[3] for a in c),'枚'); print('\n'.join(f'{a[0]} {a[1][:50]}' for a in c))
