"""本番80部品の「別の写真」を集める → views.pkl  {部品: [(種類, 出所, 切り抜き, 前景)]}
   種類：shelf＝棚 / frame＝枠付きの別写真 / loose＝切り離した別写真（別製品の同じ金型・同じ色） / 色違いは末尾に :c"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json,cv2,pickle,numpy as np
from PIL import Image
from pquiz import frame
from pfeat import cmask,square
from psil import lab
C=json.load(open('catalog.json'))['CATALOG_PARTS']; G=json.load(open('G.json')); G2=json.load(open('G2.json')); A=pickle.load(open('loose.pkl','rb'))
# 目で見て付けた対応表。評価の正解に関わるので公開リポジトリには置かない
Z=json.load(open('same80_pairs.json')); VK=tuple(Z['kits']); UPSKIP=set(Z['skip']); LO={k:{int(i):n for i,n in v.items()} for k,v in Z['loose'].items()}; MAN=Z['manual']
from scipy import ndimage as nd
def CO(src,p,kind): return int(p[1:]) in Z['color'].get(src.split('_')[0],{}).get(kind,[])  # 色の違う製品か
im={}
def I(f):
    if f not in im: im[f]=np.asarray(Image.open(f).convert('RGB'))
    return im[f]
V={}; skip=[]
for c in C:
    p=c[0]; r=c[6]; a=I('ov/'+r); H,W=a.shape[:2]; b=np.array(c[8])/100*[W,H,W,H]; q=np.asarray(Image.open(f'E/pack_codex_raw_3view_images/parts_id/runner/{p}.jpg').convert('RGB')); m=cmask(q[None])[0]; base=lab(q,m); V[p]=[('shelf',r,q,m)]
    cor=np.float32([[[b[0],b[1]]],[[b[2],b[1]]],[[b[2],b[3]]],[[b[0],b[3]]]]); ctr=np.float32([[(b[0]+b[2])/2,(b[1]+b[3])/2]]); s=244/max(b[2]-b[0],b[3]-b[1]); n=(max(8,int((b[2]-b[0])*s)),max(8,int((b[3]-b[1])*s))); T=np.array([[s,0,-b[0]*s],[0,s,-b[1]*s],[0,0,1]]); t0=cv2.warpAffine(a,T[:2],n,flags=cv2.INTER_LINEAR); g0=cv2.GaussianBlur(cv2.cvtColor(t0,7),(0,0),3).astype(np.float32); cand=[]
    ch=[(t,n_,h) for t,n_,h,_ in G2[r] if n_>=60 or t.endswith('runner.jpg')]+[(t,n_,h) for t,n_,h,_ in G.get(r,[]) if n_>=60 and ('/'+c[1]+'_runner.' in t or any('/'+v+'_' in t or '__'+v+'_' in t for v in VK))]
    for t,n_,h in ch:
        g=I(t); h=np.array(h); w=cv2.warpPerspective(g,T@np.linalg.inv(h),n,flags=cv2.INTER_CUBIC,borderValue=(1,254,3))
        if (w==[1,254,3]).all(2).mean()>.02: continue
        # 位置を微調整して、棚の写真との形の一致（濃淡の向きの一致）を測る
        e0,e1=[cv2.Laplacian(cv2.GaussianBlur(cv2.cvtColor(x,7),(0,0),2.5),5).ravel() for x in(t0,w)]; z=float(np.corrcoef(np.hypot(*[cv2.Sobel(cv2.GaussianBlur(cv2.cvtColor(t0,7),(0,0),4),5,*o).ravel() for o in((1,0),(0,1))]),np.hypot(*[cv2.Sobel(cv2.GaussianBlur(cv2.cvtColor(w,7),(0,0),4),5,*o).ravel() for o in((1,0),(0,1))]))[0,1]); cand.append((z,t,w))
    best={}
    for z,t,w in cand:
        if z>best.get(t,(0,))[0]: best[t]=(z,w)
    for t,(z,w) in best.items():
        own=t.split('/')[-1].startswith(c[1]+'_'); lo=.15 if p in Z['near'] and own or any(x in t for x in Z['near_kits']) else .45
        if z<lo or any(p==x and u in t for x,u in Z['bad']): skip.append((p,t.split('/')[-1],round(z,2))); continue
        f=frame(Image.fromarray(w)); mm=cmask(f[None])[0]; l=lab(f,mm); d=np.hypot(*(l[1:3]-base[1:3])); src=t.split('/')[-1][:-4].split('__')[-1]; other=not src.startswith(c[1]+'_'); col=':c' if CO(src,p,'frame') else ''
        if src.split('_')[0] in Z['skip_kits'] and col and p in UPSKIP: continue
        V[p].append(('frame'+col,src,f,mm))
    if p in MAN: s_,b_=MAN[p]; f=frame(Image.fromarray(I(f'ov/{s_}.jpg')).crop(b_)); V[p].append(('frame',s_,f,cmask(f[None])[0]))
    for k,L in LO.items():
        i=int(p[1:])
        if i in L:
            f,(x0,y0,x1,y1),m=A[('hg__' if k[0]=='h' else 'bf__')+k,L[i]]; g=I(f); q_=4; X0,Y0,X1,Y1=max(0,x0-q_),max(0,y0-q_),min(g.shape[1],x1+q_),min(g.shape[0],y1+q_); M=np.zeros((Y1-Y0,X1-X0),bool); M[y0-Y0:y1-Y0,x0-X0:x1-X0]=m; cc=g[Y0:Y1,X0:X1]; l=lab(cc,M); d=np.hypot(*(l[1:3]-base[1:3])); nl,_=nd.label(M,np.ones((3,3))); M=nl==1+np.argmax(np.bincount(nl.ravel())[1:])
            if [k,L[i]] in Z['text']: tx=np.zeros_like(M); tx[:max(0,24-Y0),max(0,g.shape[1]-100-X0):]=1; M&=~tx.astype(bool); nl,_=nd.label(M,np.ones((3,3))); M=nl==1+np.argmax(np.bincount(nl.ravel())[1:])
            V[p].append(('loose'+(':c' if CO(k,p,'loose') else ''),f'{k}#{L[i]}',cc,M))
pickle.dump(V,open('views.pkl','wb'))
print('位置が合わず外した',skip); cnt=lambda k:[p for p in V if not any(v[0]==k for v in V[p])]
print('枠付きの別写真が無い',cnt('frame')); print('切り離した別写真（同色）が無い',len(cnt('loose')),cnt('loose')); print('枚数',{k:sum(v[0]==k for x in V.values() for v in x) for k in('shelf','frame','frame:c','loose','loose:c')})
from PIL import ImageDraw
Wd=Image.new('RGB',(20*150,40*92),'white'); d=ImageDraw.Draw(Wd)
for i,(p,L) in enumerate(V.items()):
    for j,(k,s,a,m) in enumerate(L[:10]):
        o=np.concatenate([square(a,m,n=74)[0],np.asarray(Image.fromarray(a).resize((74,74)))],1); x,y=(i//40)*1500+j*150,(i%40)*92; Wd.paste(Image.fromarray(o),(x,y+12)); d.text((x,y),f'{p if j==0 else ""} {k} {s}',fill='red' if 'loose' in k else 'black',font_size=10)
Wd.save('views.png')
