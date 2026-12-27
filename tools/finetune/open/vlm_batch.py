"""型番100問を、10問ずつ・100製品全部から・写真だけで、画像を開ける生成AIに解かせる問題を作り、採点する（vlm_all.py の CLI が使えない時の代わり）
   FT_WORK の中で実行する（legacy/ は 7_export_eval.py の出力）
   vlm_batch.py make <問題の出力先> <対応表.json>    出力先に m01〜m10 を作る。1フォルダを、新しく始めた生成AI1つに解かせる。対応表は正解を含むので、別の場所に置く
   vlm_batch.py score <問題の出力先> <対応表.json>   採点
   カタログ300枚は288pxのまま、4製品（1段に1製品3枚）ずつ1枚に並べる。番号の並びはフォルダ毎に変える
   2026-12-27 の「max」の測定は、同じ作り方で、カタログに無い20問も混ぜた12フォルダで行った（その20問は成績に使っていない）"""
import sys,json,os,numpy as np
from PIL import Image,ImageDraw,ImageFont
K=[f'K{i:03d}' for i in range(1,101)]; F=ImageFont.load_default(30); rd=lambda p:Image.open(f'legacy/images/{p}.webp').convert('RGB')
PROMPT='''写真を見比べて、同じ製品を探して下さい。フォルダ {d} の画像だけを使います。
catalog01.png〜catalog25.png は、プラモデルのカタログです。製品は100個で、1製品につき写真が3枚、横一列に並んでいます。写真の上の No. が製品番号（1〜100）です。
q01.png〜q10.png の1枚が1問で、問題の製品が写っています。それぞれ、カタログのどの製品ですか。カタログの100製品全てと見比べて選んで下さい。
守る事：
- 使う道具は、このフォルダの画像を開く Read と、最後に answers.json を書く Write だけ。他のファイルやフォルダを見ない、検索しない、プログラムで画像を処理しない
- 画像は全て自分の目で見る。カタログの25枚を必ず全部見る。1問ずつ、他の問の答えに引きずられずに決める
答え方：全部解いたら {d}/answers.json に、次の形で10問分を書く。
{{"q01": {{"top3": [番号, 番号, 番号], "confidence": 数値}}, …}}
- top3：近い順に、製品番号を3つ。1つ目が答え
- confidence：答えの製品と同じ製品だと思う度合い。0.00〜1.00
書き終えたら「済」とだけ答えて下さい。'''
def make(out,table,g=np.random.default_rng(56)):
    M={}; qs=[K[i] for i in g.permutation(100)]
    for b in range(10):
        n=f'm{b+1:02d}'; d=os.path.abspath(f'{out}/{n}'); os.makedirs(d); o=[K[i] for i in g.permutation(100)]; M[n]=dict(order=o,qs=qs[b*10:b*10+10])
        for s in range(25):
            W=Image.new('RGB',(3*298+10,4*336+10),'white'); D=ImageDraw.Draw(W)
            for j,k in enumerate(o[s*4:s*4+4]):
                D.text((14,10+j*336),f'No. {s*4+j+1}',fill='black',font=F)
                for v in (1,2,3): W.paste(rd(f'catalog_v{v}/{k}'),(10+(v-1)*298,48+j*336))
            W.save(f'{d}/catalog{s+1:02d}.png')
        for i,q in enumerate(M[n]['qs'],1): rd('eval/'+q).save(f'{d}/q{i:02d}.png')
        open(d+'/instructions.txt','w').write(PROMPT.format(d=d))
    json.dump(M,open(table,'w'))
def score(out,table):
    T={k['id']:k['eval_tier'][:2] for k in json.load(open('legacy/meta.json'))['kits']}; A={}
    for n,m in json.load(open(table)).items():
        r=json.load(open(f'{out}/{n}/answers.json')); A.update({q:[m['order'][x-1] for x in r[f'q{i:02d}']['top3']] for i,q in enumerate(m['qs'],1)})
    print('1位',sum(A[k][0]==k for k in K),'/ 100',{t:sum(A[k][0]==k for k in K if T[k]==t) for t in ('T1','T2','T3','T4')},'3位以内',sum(k in A[k] for k in K)); print('間違い',[(k,T[k],A[k][0]) for k in K if A[k][0]!=k])
if __name__=='__main__': dict(make=make,score=score)[sys.argv[1]](*sys.argv[2:4])
