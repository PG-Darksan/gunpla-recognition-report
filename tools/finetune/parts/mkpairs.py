import glob,numpy as np,pickle
from PIL import Image,ImageDraw
from labels import L
from segloose import loose
P=[]
for k,((dx,dy),m) in L.items():
    fs=sorted(glob.glob(f'parts_raw/{k}__*_j_*.jpg')); n=0; got={}
    for f in fs:
        a=np.asarray(Image.open(f).convert('RGB'))
        for b in loose(a):
            if n in m: got[n]=(f,b)
            n+=1
    rs=sorted(glob.glob(f'parts_raw/{k}__*_r0*.jpg'))
    for i,(x0,y0,x1,y1) in m.items():
        c=x0//dx+2*(y0//dy); ox,oy=(c%2)*dx,(c//2)*dy; r=Image.open(rs[c]).convert('RGB'); P.append(dict(kit=k,id=i,runner=np.asarray(r.crop((x0-ox,y0-oy,x1-ox,y1-oy))),src=got[i][0],box=got[i][1][:4],mask=got[i][1][4]))
pickle.dump(P,open('pairs.pkl','wb')); print(len(P))
W=Image.new('RGB',(13*200,8*122),'white'); d=ImageDraw.Draw(W); I={}
for j,p in enumerate(P):
    s=I.setdefault(p['src'],Image.open(p['src']).convert('RGB')); x0,y0,x1,y1=p['box']; q=s.crop((x0-3,y0-3,x1+3,y1+3)); r=Image.fromarray(p['runner']); q.thumbnail((96,106)); r.thumbnail((96,106)); X,Y=(j%13)*200,(j//13)*122; W.paste(q,(X,Y+13)); W.paste(r,(X+99,Y+13)); d.text((X,Y),f"{p['kit'][-4:]} {p['id']}",fill='red')
W.save('pairs.png')
