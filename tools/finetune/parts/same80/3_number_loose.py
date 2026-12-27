"""切り離した部品を並べた写真の部品に、番号を付ける → loose.pkl と、目で見る為の L_*.png"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import json,glob,numpy as np,pickle
from PIL import Image,ImageDraw
from segloose import loose
A={}
for k in json.load(open('same80_pairs.json'))['sheet']:
    n=0; ims=[]; 
    for f in sorted(glob.glob(f'parts_raw/{k}__*_j_*.jpg')):
        a=np.asarray(Image.open(f).convert('RGB')); s=1.6; im=Image.fromarray(a).resize((int(a.shape[1]*s),int(a.shape[0]*s))); d=ImageDraw.Draw(im)
        for x0,y0,x1,y1,m in loose(a): A[k,n]=(f,(x0,y0,x1,y1),m); d.rectangle([v*s for v in(x0,y0,x1,y1)],outline='red'); d.text((x0*s+2,y0*s+1),str(n),fill='magenta',font_size=22); n+=1
        ims.append(im)
    r=[ims[i:i+3] for i in range(0,len(ims),3)]; W=Image.new('RGB',(max(sum(i.size[0] for i in q) for q in r),sum(max(i.size[1] for i in q) for q in r)),'white'); y=0
    for q in r:
        x=0
        for i in q: W.paste(i,(x,y)); x+=i.size[0]
        y+=max(i.size[1] for i in q)
    W.save(f'L_{k[4:]}.png'); print(k,n,W.size)
pickle.dump(A,open('loose.pkl','wb'))
