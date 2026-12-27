"""学習前のモデルで、強調の種類と掛け方を検証用の製品だけで比べる（以前のレポートと同じ5種類 × 問題だけ／棚にも）"""
import sys,json,numpy as np,torch,feats,contour
torch.set_num_threads(4); O=json.load(open('variant.json')) if len(sys.argv)>2 else {}
for n in sys.argv[1].split(','):
    for v in(None,)+contour.V:
        s=feats.scores(n,None,'val',v); O[f'{n}|{v}']={k:[round(x,1) for x in [feats.acc(a,'val',True)[0]]+feats.acc(a,'val',True)[1]] for k,a in s.items()}; [np.save(f'cache/froz_{n}_{v}_{k}.npy',a) for k,a in s.items()]; print(n,v,{k:x[0] for k,x in O[f'{n}|{v}'].items()},flush=True)
json.dump(O,open('variant.json','w'),indent=1)
