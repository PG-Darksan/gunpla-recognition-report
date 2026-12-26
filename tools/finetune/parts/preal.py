"""本番の部品問題（80＋未知20）を、練習問題と同じ形にまとめる。採点はしない。 preal.py <評価一式の ZIP を開いたフォルダ>"""
import json,numpy as np
from PIL import Image
import sys
D=sys.argv[1].rstrip('/'); B=D+'/pack_codex_raw_3view_images/parts_id/'; K=json.load(open(D+'/pack_codex_multimodel_sheets/secret_keys/parts_id_keys.json')); P=[f'P{i:02d}' for i in range(1,81)]; U=[f'UP{i:02d}' for i in range(1,21)]; rd=lambda f:np.asarray(Image.open(f).convert('RGB')); key={v['true_id']:v for v in K.values()}
C=np.stack([rd(B+f'runner/{p}.jpg') for p in P]); Q=np.stack([rd(B+f'query/{p}.jpg') for p in P]+[rd(B+f'unknown/{u}.jpg') for u in U]); ids=P+U
np.savez('preal.npz',C=C,Q=Q,y=np.array(list(range(80))+[-1]*20),t=np.array([key[i]['primary_tier'] for i in ids]),cand=np.array([[P.index(c) for c in key[i]['candidates_raw']] for i in ids]),ids=np.array(ids),unk=np.array([key[i].get('difficulty') or '' for i in ids]))
z=np.load('preal.npz'); print(z['C'].shape,z['Q'].shape,z['cand'].shape,'候補に正解',sum(i in z['cand'][i] for i in range(80)))
