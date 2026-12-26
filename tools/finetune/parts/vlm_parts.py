"""生成AIに、公開モデルと同じ条件で部品80問＋未知20問を解かせる為の問題を作り、採点する：渡すのは写真だけ。部品名・キット名・検索の点は渡さない
   vlm_parts.py make <評価一式の ZIP を開いたフォルダ> <問題の出力先> <対応表.json> [乱数]
       出力先に five_b1〜b4・all_b1〜b4 を作る（各25問）。1フォルダを、新しく始めた生成AI1つに解かせ、その中の answers.json に答えを書かせる（指示文は PROMPT）
       five＝公開モデルの「生成AIと同じ候補5件」と同じ選択肢（正解が候補に無い問が8問有り、上限は90%）　all＝80部品全て
       対応表は正解を含むので、出力先とは別の場所に置く
   vlm_parts.py score <対応表.json> <問題の出力先> <five|all> …
   候補の番号は、five は問毎、all はフォルダ毎に混ぜる。元の記録は検索の点の順に並んでいて、そのままだと手がかりになる"""
import sys,json,os,numpy as np
from PIL import Image,ImageDraw,ImageFont
P=[f'P{i:02d}' for i in range(1,81)]; U=[f'UP{i:02d}' for i in range(1,21)]
SHOW={'five':'q01.jpg〜q25.jpg の1枚が1問です。左上の「?」が問題の部品、1〜5 が候補です。','all':'shelf1.jpg〜shelf4.jpg に、候補の部品80個が番号（1〜80）付きで載っています。q01.jpg〜q25.jpg の1枚が1問で、問題の部品が1個写っています。'}
PROMPT='''プラモデルの部品の写真を見比べて、同じ部品を探して下さい。フォルダ {d} の画像だけを使います。
{show}
候補は、枠（ランナー）に付いた状態の写真です。問題は、枠から切り離した部品1個で、回転している場合や、裏側が写っている場合が有ります。背景は無関係です。
守る事：
- 使う道具は、このフォルダの画像を開く Read と、最後に answers.json を書く Write だけ。他のファイルやフォルダを見ない、検索しない、プログラムで画像を処理しない
- 画像は全て自分の目で見る。1問ずつ、他の問の答えに引きずられずに、色、輪郭、穴、凹凸を候補全てと丁寧に見比べて決める
- 候補の中に正解が無い問も混ざっている
答え方：全部解いたら {d}/answers.json に、次の形で25問分を書く。
{{"q01": {{"top3": [番号, 番号, 番号], "in_catalog": true か false, "confidence": 数値}}, …}}
- top3：近い順に候補の番号を3つ。1つ目が答え。候補に無いと思う場合も、必ず一番近い物から3つ書く
- in_catalog：同じ部品が候補に有れば true、無ければ false
- confidence：1つ目の候補と同じ部品だと思う度合い。0.00〜1.00
書き終えたら「済」とだけ答えて下さい。'''
F=ImageFont.load_default(30)
def sheet(cells,cols,f):  # 写真は元の大きさ（260px）のまま並べる
    W=Image.new('RGB',(cols*270+10,-(-len(cells)//cols)*306+10),'white'); d=ImageDraw.Draw(W)
    for i,(t,im) in enumerate(cells): x,y=10+i%cols*270,10+i//cols*306; d.text((x+4,y),t,fill='black',font=F); W.paste(im,(x,y+36))
    W.save(f,quality=95)
def make(D,out,table,seed):
    k={v['true_id']:v for v in json.load(open(D+'/pack_codex_multimodel_sheets/secret_keys/parts_id_keys.json')).values()}; g=np.random.default_rng(seed); M={}
    rd=lambda p:Image.open(f'{D}/pack_codex_raw_3view_images/parts_id/{p}.jpg').convert('RGB'); R={p:rd('runner/'+p) for p in P}; Q={q:rd(('query/' if q[0]=='P' else 'unknown/')+q) for q in P+U}
    for mode in ('five','all'):
        qs=[(P+U)[i] for i in g.permutation(100)]
        for b in range(4):
            d=f'{out}/{mode}_b{b+1}'; os.makedirs(d); shelf=[P[i] for i in g.permutation(80)]
            if mode=='all': [sheet([(str(s*20+j+1),R[p]) for j,p in enumerate(shelf[s*20:s*20+20])],5,f'{d}/shelf{s+1}.jpg') for s in range(4)]
            for n,q in enumerate(qs[b*25:b*25+25],1):
                c=shelf if mode=='all' else [k[q]['candidates_raw'][i] for i in g.permutation(5)]
                sheet([('?',Q[q])]+([] if mode=='all' else [(str(j+1),R[p]) for j,p in enumerate(c)]),3 if mode=='five' else 1,f'{d}/q{n:02d}.jpg')
                M[f'{mode}_b{b+1}/q{n:02d}']=dict(q=q,cand=c,five=k[q]['candidates_raw'],tier=k[q]['primary_tier'],kind=k[q].get('difficulty') or '')
            print(PROMPT.format(d=os.path.abspath(d),show=SHOW[mode]),'\n----') if b==0 else None
    json.dump(M,open(table,'w'),ensure_ascii=False)
def score(table,out,modes):
    M=json.load(open(table)); auc=lambda a,b:round(float((a[:,None]>b).mean()+.5*(a[:,None]==b).mean()),3)
    for mode in modes:
        A={}
        for b in range(1,5):
            r=json.load(open(f'{out}/{mode}_b{b}/answers.json')); assert set(r)=={f'q{n:02d}' for n in range(1,26)},(mode,b,sorted(r))
            for q,v in r.items(): m=M[f'{mode}_b{b}/{q}']; t=v['top3']; assert len(set(t))==3 and all(1<=x<=len(m['cand']) for x in t) and isinstance(v['in_catalog'],bool); A[m['q']]=dict(m,top3=[m['cand'][x-1] for x in t],inc=v['in_catalog'],c=float(v['confidence']))
        hit=np.array([A[p]['top3'][0]==p for p in P]); has=np.array([p in A[p]['five'] for p in P]); T=np.array([A[p]['tier'] for p in P]); c=lambda S:np.array([A[q]['c'] for q in S]); g=np.random.default_rng(0); ci=np.percentile(hit[g.integers(0,80,(4000,80))].mean(1)*100,[2.5,97.5]); hard=[u for u in U if A[u]['kind']=='HARD_UNK']; easy=[u for u in U if u not in hard]
        print(mode,f'1位 {hit.sum()}/80 = {hit.mean()*100:.2f}%（95%区間 {ci[0]:.0f}〜{ci[1]:.0f}）',{t[-2:]:f'{hit[T==t].sum()}/{(T==t).sum()}' for t in ('P-T1','P-T2','P-T3')},f'候補5件に正解が有る問 {hit[has].sum()}/{has.sum()}','3位以内',sum(p in A[p]['top3'] for p in P),'AUC',auc(c(P),c(U)),'（近い',auc(c(P),c(hard)),'遠い',auc(c(P),c(easy)),'）断れた未知',sum(not A[u]['inc'] for u in U),'/20 既知を断った',sum(not A[p]['inc'] for p in P),'断った後の正答',sum(A[p]['inc'] and A[p]['top3'][0]==p for p in P))
        print('  間違い',[(p,A[p]['tier'][-2:],A[p]['top3'][0],A[p]['inc'],'' if h else '候補5件に無い') for p,h in zip(P,has) if A[p]['top3'][0]!=p],'\n  断れなかった未知',[u for u in U if A[u]['inc']])
if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='make': make(a[1].rstrip('/'),a[2],a[3],int(a[4]) if len(a)>4 else 1)
    else: score(a[1],a[2],a[3:])
