"""検索で迷った問だけ、手元で動く開放型の画像対応AIに、上位の候補から選ばせる（llama.cpp の llama-server を使う）
   vlm_pick.py <問題の名前> <候補.json> <出力.jsonl>　候補.json は score.py cand が作る。選んだ文字の確率（対数）を残し、途中から続けられる"""
import sys,json,os,io,base64,time,urllib.request,numpy as np
from PIL import Image
SET,CAND,OUT=sys.argv[1:4]; URL=os.environ.get('VLM','http://127.0.0.1:8081')
z=np.load(SET+'.npz'); C=z['C'].reshape(-1,3,288,288,3); Q=z['Q']; B=np.load(SET+'_box.npy'); cand=json.load(open(CAND)); done={json.loads(l)['q'] for l in open(OUT)} if os.path.exists(OUT) else set()
def uri(im): b=io.BytesIO(); im.save(b,'JPEG',quality=92); return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()
def trim(a):  # 棚の写真の余白を落とす
    e=np.concatenate([a[0],a[-1],a[:,0],a[:,-1]]); bg=np.median(e,0); d=np.abs(a.astype(int)-bg).sum(2)>40; ys,xs=np.where(d)
    if len(ys)<500: return Image.fromarray(a)
    return Image.fromarray(a[max(0,ys.min()-6):ys.max()+7,max(0,xs.min()-6):xs.max()+7])
def strip(v,h=300):
    I=[trim(x) for x in v]; I=[i.resize((max(1,round(i.size[0]*h/i.size[1])),h),Image.LANCZOS) for i in I]; W=Image.new('RGB',(sum(i.size[0] for i in I)+8*(len(I)-1),h),'white'); x=0
    for i in I: W.paste(i,(x,0)); x+=i.size[0]+8
    k=min(1,760/W.size[0]); return W.resize((round(W.size[0]*k),round(W.size[1]*k)),Image.LANCZOS)
def query(j):
    n=288; b=[v*n for v in B[j]]; c=((b[0]+b[2])/2,(b[1]+b[3])/2); s=min(n,(b[2]-b[0])*1.15); x=min(max(0,c[0]-s/2),n-s); y=min(max(0,c[1]-s/2),n-s); return Image.fromarray(Q[j]).resize((560,560),Image.LANCZOS,box=(x,y,x+s,y+s))
L='ABCDEFGHIJ'
def ask(j,cs):
    u=[dict(type='text',text='You are identifying a Gundam plastic model kit (gunpla). Below are candidate products. Each candidate image shows several catalog photos of ONE product.')]
    for l,c in zip(L,cs): u+=[dict(type='text',text=f'\nCandidate {l}'+':'),dict(type='image_url',image_url=dict(url=uri(strip(C[c]))))]
    u+=[dict(type='text',text='\nQuery photo (the same product as exactly one candidate; the pose, viewpoint, lighting, background and image quality may differ, and parts or weapons may be missing):'),dict(type='image_url',image_url=dict(url=uri(query(j)))),dict(type='text',text='\nCompare the head and antenna, chest, shoulders, wings or backpack, weapons, and above all the colour layout of each part. Which candidate is the same product as the query photo? Answer with one letter only.')]
    body=dict(messages=[dict(role='user',content=u),dict(role='assistant',content='The query photo shows the same product as Candidate')],max_tokens=1,temperature=0,logprobs=True,top_logprobs=20,chat_template_kwargs=dict(enable_thinking=False),cache_prompt=False)
    r=json.load(urllib.request.urlopen(urllib.request.Request(URL+'/v1/chat/completions',json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=1800)); t=r['choices'][0]['logprobs']['content'][0]['top_logprobs']; lp={}
    for x in t:
        k=x['token'].strip(' *:')
        if k in L[:len(cs)] and k: lp[k]=max(lp.get(k,-99),x['logprob'])
    return [round(lp.get(l,-20),3) for l in L[:len(cs)]],r['usage']['prompt_tokens'],r['choices'][0]['message']['content']
if __name__=='__main__':
    for j,cs in cand.items():
        if int(j) in done: continue
        t=time.time(); p,tk,txt=ask(int(j),cs); print(json.dumps(dict(q=int(j),c=cs,lp=p,tok=tk,sec=round(time.time()-t,1),txt=txt)),file=open(OUT,'a'),flush=True)
