"""棚の写真（本番）と、同じ製品・同じ金型の別製品の写真を、特徴点で重ね合わせる → G.json"""
import cv2,glob,json,os,numpy as np
cv2.setNumThreads(4); C=json.load(open('catalog.json'))['CATALOG_PARTS']; S=cv2.SIFT_create(6000,contrastThreshold=.02); F={}
def feat(f):
    if f not in F:
        a=cv2.imread(f,0); s=1600/max(a.shape); a=cv2.resize(a,None,fx=s,fy=s,interpolation=cv2.INTER_CUBIC); k,d=S.detectAndCompute(cv2.createCLAHE(3,(8,8)).apply(a),None); d=np.sqrt(d/(d.sum(1,keepdims=True)+1e-6)); F[f]=(np.float32([p.pt for p in k])/s,d.astype(np.float32))
    return F[f]
R=sorted({c[6] for c in C}); src={r:'ov/'+r for r in R}
T=[f for f in sorted(glob.glob('ov/*_runner*.jpg'))]+[f for f in sorted(glob.glob('parts_raw/*__*_r*.jpg')) if not any(k in f for k in[x.split('__')[1]+'__' for x in json.load(open('same80_pairs.json'))['target']])]
bf=cv2.BFMatcher(); H={}
for r in R:
    p,d=feat(src[r])
    for t in T:
        q,e=feat(t)
        if len(q)<20: continue
        m=[a for a,b in bf.knnMatch(d,e,k=2) if a.distance<.78*b.distance]
        used=set(); 
        for rep in range(2):  # 1枚に同じ枠が2つ写る場合
            mm=[a for a in m if a.queryIdx not in used]
            if len(mm)<12: break
            h,i=cv2.findHomography(p[[a.queryIdx for a in mm]],q[[a.trainIdx for a in mm]],cv2.RANSAC,4)
            if h is None: break
            n=int(i.sum())
            if n<14: break
            ii=[a.queryIdx for a,k in zip(mm,i[:,0]) if k]; b=p[ii]; used|=set(ii)
            H.setdefault(r,[]).append((t,n,h.tolist(),[float(x) for x in (*b.min(0),*b.max(0))],b.tolist()))
    print(r,[(os.path.basename(t),n) for t,n,*_ in H.get(r,[])],flush=True)
# 形の歪みが大きい重ね合わせを外す
G={}
for r,L in H.items():
    for t,n,h,bb,b in L:
        h=np.array(h); p=np.float32([[[bb[0],bb[1]]],[[bb[2],bb[1]]],[[bb[2],bb[3]]],[[bb[0],bb[3]]]]); q=cv2.perspectiveTransform(p,h)[:,0]; A=cv2.contourArea(p[:,0]); a=cv2.contourArea(q,True); 
        s=np.linalg.svd(h[:2,:2]/h[2,2])[1]
        if n>=20 and cv2.isContourConvex(q) and .1<abs(a)/A<9 and s[0]/s[1]<2.2 and np.linalg.det(h[:2,:2])/h[2,2]**2>0: G.setdefault(r,[]).append((t,n,h.tolist(),b))
for r,L in G.items(): print(r,[(os.path.basename(t)[:-4],n) for t,n,*_ in L])
json.dump(G,open('G.json','w'))

