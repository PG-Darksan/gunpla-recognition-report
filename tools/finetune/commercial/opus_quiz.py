"""生成AIに、公開モデルと同じ棚（100製品×3枚）・同じ問題（200問＋棚に無い40問）を、写真だけで解かせる
   opus_quiz.py make <出力先> <対応表.json> [強調の種類]　／　opus_quiz.py score <対応表.json> <出力先>
   渡さない物：製品名、ファイル名、元の番号、検索の点、問題の種類。棚の番号と問題の順はフォルダ毎に混ぜ直す。対応表は正解を含むので、解く側に場所を教えない
   棚は5製品ずつ1枚の表に並べる（1枚の写真は288pxのまま。縮めない）。1フォルダ20問で、フォルダ毎に新しく始めた生成AIに解かせる"""
import sys,os,json,re,numpy as np
from PIL import Image,ImageDraw,ImageFont
PER=20
ASK='''あなたは、写真を見比べて同じ製品を探す係です。写真だけを見て答えて下さい。

フォルダ {d} に、次の写真が有ります。
- catalog_01.png 〜 catalog_20.png：椅子・ソファのカタログです。1枚に5製品、全部で100製品有ります。1行が1製品で、左の数字が製品番号、右の3枚がその製品の写真です（向きが違う）。
- q_01.png 〜 q_20.png：問題の写真です。1枚が1問です。

手順
1. カタログの20枚を、Read で全部見て下さい。
2. 問題の20枚を、Read で1枚ずつ見て、その製品がカタログのどの製品かを、100製品全てと見比べて選んで下さい。形だけでなく、色や生地も同じ物が正解です。問題は向き、背景、明るさ、大きさが違う事や、製品の一部だけが写っている事が有ります。1問ずつ別々に考えて下さい。同じ製品が何度出ても、一度も出なくても構いません。必要ならカタログを見直して下さい。
3. 答えを {d}/answers.json に、Write で1回だけ書いて下さい。形は次の JSON です。
{{"q_01": {{"top3": [番号, 番号, 番号], "in_catalog": true か false, "confidence": 数値}}, … "q_20": …}}
- top3：近い順に、製品番号を3つ。1つ目が答え。カタログに無いと思う場合も、必ず一番近い物から3つ書く
- in_catalog：同じ製品（同じ形で、同じ色・生地）がカタログに有れば true、無ければ false
- confidence：答えの製品と同じ製品だと思う度合い。0.00〜1.00

決まり
- 使ってよい道具は、上の写真を見る Read と、answers.json を書く Write だけです。Bash や検索、他のフォルダやファイルの閲覧、他の生成AIへの依頼はしないで下さい。
- 終わったら「済み」とだけ返して下さい。'''
def make(out,key,v=None):
    import base,contour; z=np.load('test.npz'); J=json.load(open('test.json')); C,Q=z['C'],z['Q']; D={}; g=np.random.default_rng(424242); o=g.permutation(len(Q)); f=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',40)
    if v: import feats; feats.data('test',v); m=np.load('test_map.npy'); Q=np.stack([contour.draw(a,contour.clean(p.astype(np.float32)),v) for a,p in zip(Q,m)])
    for b in range(len(Q)//PER):
        d=f'{out}/{b+1:02d}'; os.makedirs(d,exist_ok=True); r=g.permutation(100); qs=o[b*PER:(b+1)*PER]; D[f'{b+1:02d}']=dict(order=r.tolist(),q=qs.tolist())
        for s in range(20):
            W=Image.new('RGB',(100+3*292,5*292),(120,120,120)); w=ImageDraw.Draw(W)
            for i in range(5): n=s*5+i; w.text((10,i*292+120),str(n+1),font=f,fill='white'); [W.paste(Image.fromarray(C[r[n]*3+j]),(102+j*292,i*292+2)) for j in range(3)]
            W.save(f'{d}/catalog_{s+1:02d}.png')
        for i,q in enumerate(qs): Image.fromarray(Q[q]).save(f'{d}/q_{i+1:02d}.png')
        open(f'{d}/ask.txt','w').write(ASK.format(d=os.path.abspath(d)))
    json.dump(dict(variant=v,folders=D),open(key,'w'))
def read(key,out):
    K=json.load(open(key)); J=json.load(open('test.json'))['Q']; R=[None]*len(J)
    for b,k in K['folders'].items():
        A=json.load(open(f'{out}/{b}/answers.json'))
        for i,q in enumerate(k['q']): a=A[f'q_{i+1:02d}']; assert len(set(a['top3']))==3 and all(1<=t<=100 for t in a['top3']); R[q]=dict(top3=[k['order'][t-1] for t in a['top3']],in_catalog=bool(a['in_catalog']),confidence=float(a['confidence']))
    return R
def score(key,out):
    J=json.load(open('test.json'))['Q']; R=read(key,out); T=[x[2] for x in J]; h={t:np.mean([r['top3'][0]==x[1] for r,x in zip(R,J) if x[1]>=0 and x[2]==t])*100 for t in('T1','T2','T3','T4')}; kn=[r for r,x in zip(R,J) if x[1]>=0]; un=[r for r,x in zip(R,J) if x[1]<0]
    a=np.array([r['confidence'] for r in kn])[:,None]; b=np.array([r['confidence'] for r in un]); print('1位',round(np.mean(list(h.values())),1),h,'3位以内',np.mean([x[1] in r['top3'] for r,x in zip(R,J) if x[1]>=0])*100,'断れた',sum(not r['in_catalog'] for r in un),'/',len(un),'棚に有るのに断った',sum(not r['in_catalog'] for r in kn),'AUC',round(float((a>b).mean()+.5*(a==b).mean()),3))
if __name__=='__main__': {'make':make,'score':score}[sys.argv[1]](*sys.argv[2:])
