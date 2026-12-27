"""本番と同じ4製品の、問題に出ない部品の対（切り離し ↔ 枠付き）→ rest.pkl。本番の部品の枠付き写真に当たった組は、誤りなので外す"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json,pickle,numpy as np
from PIL import Image,ImageDraw
from plcheck import pick
from pfeat import square
C=json.load(open('catalog.json'))['CATALOG_PARTS']; R={}
W=Image.new('RGB',(16*122,1500),'white'); d=ImageDraw.Draw(W); q=0
for k in json.load(open('same80_pairs.json'))['target']:
    z=np.load(f'pl/{k}.npz',allow_pickle=True); P,_=pick(z); o=[]
    for i,j,s,m,r in P:
        a,b=z['A'][i],z['B'][j]
        if s<3.9 or m<.15 or abs(r)>.35: continue
        f=b[0].split('__')[-1]; w,h=Image.open('ov/'+f).size; bad=False
        for c in C:
            if c[6]!=f: continue
            x=[v/100*t for v,t in zip(c[8],(w,h,w,h))]; ix=max(0,min(x[2],b[1][2])-max(x[0],b[1][0]))*max(0,min(x[3],b[1][3])-max(x[1],b[1][1])); bad|=ix>.4*min((x[2]-x[0])*(x[3]-x[1]),(b[1][2]-b[1][0])*(b[1][3]-b[1][1]))
        if bad: continue
        o.append((a,b)); x,y=(q%16)*122,(q//16)*76; W.paste(Image.fromarray(np.concatenate([square(a[2],a[3],n=58)[0],square(b[2],b[3],n=58)[0]],1)),(x,y+14)); d.text((x,y),f'{len(o)-1} {k[4:]} {s:.1f}',fill='red'); q+=1
    R[k]=o; print(k,len(o))
W.crop((0,0,W.size[0],(q//16+1)*76)).save('rest.png'); pickle.dump(R,open('rest.pkl','wb'))
