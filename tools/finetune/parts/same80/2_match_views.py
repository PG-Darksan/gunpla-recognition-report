"""棚の写真を、同じ製品の全体写真・斜めの写真へ重ね合わせる → G2.json"""
import cv2,glob,json,os,numpy as np
cv2.setNumThreads(4); C=json.load(open('catalog.json'))['CATALOG_PARTS']; S=cv2.SIFT_create(20000,contrastThreshold=.008,edgeThreshold=20); F={}
def feat(f,L):
    if (f,L) not in F:
        a=cv2.imread(f,0); s=L/max(a.shape); a=cv2.resize(a,None,fx=s,fy=s,interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_CUBIC); k,d=S.detectAndCompute(cv2.createCLAHE(4,(16,16)).apply(a),None); d=np.sqrt(d/(d.sum(1,keepdims=True)+1e-6)); F[f,L]=(np.float32([p.pt for p in k])/s,d.astype(np.float32),a.shape)
    return F[f,L]
def ok(h,bb):
    p=np.float32([[[bb[0],bb[1]]],[[bb[2],bb[1]]],[[bb[2],bb[3]]],[[bb[0],bb[3]]]]); q=cv2.perspectiveTransform(p,h)[:,0]; a=cv2.contourArea(q)/max(1,cv2.contourArea(p[:,0])); s=np.linalg.svd(h[:2,:2]/h[2,2])[1]; return cv2.isContourConvex(q) and .02<a<9 and s[0]/s[1]<2.5 and np.linalg.det(h[:2,:2])/h[2,2]**2>0
fl=cv2.FlannBasedMatcher(dict(algorithm=1,trees=5),dict(checks=64)); G={}
for r in sorted({c[6] for c in C}):
    k=r.split('_')[0]; o=[]
    for t in sorted(glob.glob(f'ov/{k}_runner*.jpg')):
        best=None
        for La in (1000,500):
            p,d,_=feat('ov/'+r,La); q,e,_=feat(t,2600 if 'runner.jpg' in t else 1600); m=[a for a,b in fl.knnMatch(d,e,k=2) if a.distance<.8*b.distance]
            if len(m)<10: continue
            h,i=cv2.findHomography(p[[a.queryIdx for a in m]],q[[a.trainIdx for a in m]],cv2.USAC_MAGSAC,3,maxIters=20000,confidence=.9999); 
            if h is None: continue
            b=p[[a.queryIdx for a,z in zip(m,i[:,0]) if z]]; n=len(b)
            if n>=12 and ok(h,(*b.min(0),*b.max(0))) and (best is None or n>best[1]): best=(t,n,h.tolist(),b.tolist())
        if best: o.append(best)
    G[r]=o; print(r,[(os.path.basename(t)[:-4],n) for t,n,*_ in o],flush=True)
json.dump(G,open('G2.json','w'))
