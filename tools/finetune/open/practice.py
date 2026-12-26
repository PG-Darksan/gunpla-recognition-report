"""練習問題：100問と機体が重ならない検証・試験用142キット。棚は1キット3枚、問題は T1〜T4。部屋の写真を背景にする"""
import sys,os
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import json,sys,re,numpy as np
from collections import defaultdict
from multiprocessing import Pool
import aug
T=open(os.path.dirname(aug.__file__)+'/3_split.py').read(); STOP=eval(re.search(r'STOP=(\{.*?\})\n',T)[1])
def toks(name,code=''):
    c=[re.sub('-','',x) for x in re.findall(r'[A-Z]{2,5}-?[0-9]{2,3}',(code+' '+name).upper()) if not x.startswith(('HG','MG','RG','PG','VER'))]
    t=[x for y in re.findall(r'[ァ-ヴー・]{2,}',name) for x in y.split('・') if len(x)>=2 and x not in STOP]; t=[re.sub(r'^ガンダム|ガンダム$','',x) or x for x in t]
    return set(c)|{x for x in t if x not in STOP and len(x)>=2}
m=json.load(open('legacy/meta.json')); K=json.load(open('manifest.json'))['kits']; tk=set(); ids=set()
for k in m['kits']: g=re.search(r'reviews/([^/]+)/([^/]+)/',k['page_url']); ids.add(f'{g[1]}/{g[2]}'); tk|=toks(k['name'])
for u in m['unknowns']: tk|=toks(u['name'])
hit=lambda a:any(x==y or (min(len(x),len(y))>=3 and re.match('[ァ-ヴー]',x) and (x in y or y in x)) for x in a for y in tk)
R=json.load(open('rows.json')); D=json.load(open('sets.json')); X=np.load('X.npy',mmap_mode='r'); M=np.load('M.npy',mmap_mode='r'); by=defaultdict(list)
for i,r in enumerate(R): by[r['kit']].append(i)
kits=[k for k,s in zip(D['kits'],D['ksplit']) if s!='train' and k not in ids and not hit(toks(K[k]['name'],K[k]['code']))]; rng=np.random.default_rng(7); cat=[];Q=[]
for a,k in enumerate(kits):
    f=lambda ro:[i for i in sorted(by[k],key=lambda i:R[i]['j']) if R[i]['role']==ro]; v=f('view'); c=v[:3]; cat.append(c+[c[-1]]*(3-len(c))); rest=[i for i in v if i not in c]; P=[int(x) for x in rng.permutation(f('pose')+rest)[:3]]; C=[int(x) for x in rng.permutation(f('close'))[:2]]
    Q+=[(i,a,'T1') for i in P[:2]]+[(i,a,'T2') for i in C]+[(i,a,t) for i in P[:2] for t in('T3','T4')]
def mk(z):
    j,(i,a,t)=z; r=np.random.default_rng(5000+j); x,y=np.asarray(X[i]),np.asarray(M[i])
    if t in('T1','T2'): return x
    if t=='T3': return np.asarray(aug.room(x,y,r,'val',.4,.8,10,(.75,1.15),(.8,1.),.0))
    return np.asarray(aug.room(x,y,r,'val',.28,.6,20,(.35,.85),(.5,.9),.35))
if __name__=='__main__':
    with Pool(3) as p: E=np.stack(p.map(mk,list(enumerate(Q)),chunksize=32))
    np.savez('prox.npz',C=np.stack([X[i] for c in cat for i in c]),Q=E); json.dump(dict(kits=kits,names=[K[k]['name'] for k in kits],Q=Q,cat=cat),open('prox.json','w'),ensure_ascii=False)
    from collections import Counter; print(len(kits),len(Q),Counter(q[2] for q in Q),K[kits[0]].keys())
