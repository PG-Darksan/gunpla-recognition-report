"""同じ100問＋未知20問を、練習問題と同じ形に揃える（7_export_eval.py の出力を legacy/ に置いておく）。採点はしない"""
import sys,os
sys.path[:0]=[os.path.dirname(os.path.abspath(__file__)),os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import json,numpy as np; sys.argv=['x','legacy/images']; import legacy as L
m=json.load(open('legacy/meta.json')); f=lambda p:L.load(f'legacy/images/{p}.webp'); C=np.stack([f(f'catalog_v{v}/{k}') for k in L.K for v in(1,2,3)]); Q=np.stack([f(f'eval/{k}') for k in L.K]+[f(f'unknown/{u}') for u in L.U])
kt={k['id']:k for k in m['kits']}; np.savez('legacy100.npz',C=C,Q=Q); json.dump(dict(kits=L.K,names=[kt[k]['name'] for k in L.K],Q=[(-1,i,kt[k]['eval_tier'][:2]) for i,k in enumerate(L.K)]+[(-1,-1,'U')]*20),open('legacy100.json','w'),ensure_ascii=False); print(C.shape,Q.shape)
