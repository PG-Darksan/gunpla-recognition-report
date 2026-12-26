"""輪郭を強調した写真を作る。レポートの「輪郭強調＋周辺背景保持」と同じ5種類の処理を、公開モデルの組の入力（288px の正方形）に掛ける
   contour.py <問題の名前>   → ctr/<問題>/ に、問題 Q_<種類>.npy、棚 C_<種類>.npy、切り抜き *_mask.npy を作る
   処理のコードは、暗号化した配布物の中の元の物をそのまま使う（REPORT_PASSWORD が要る）。切り抜きの重みは dl_seg/ の u2netp.onnx と isnet-general-use.onnx（rembg の GitHub Releases）
   線の太さは写真の大きさに対する割合で決まるので、3倍に拡大して描いてから 288px に戻す"""
import sys,os,io,ast,zipfile,numpy as np,cv2,onnxruntime as ort
from multiprocessing import Pool
from pathlib import Path
from PIL import Image
cv2.setNumThreads(1); ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT/'tools')); ns={'np':np,'cv2':cv2,'Image':Image}
def load():  # 元のコードから、切り抜きと5種類の処理の関数だけを取り出す
    import build_site as site
    src=zipfile.ZipFile(io.BytesIO(site.unseal((ROOT/'downloads/pack_codex_report_bundle.zip.enc').read_bytes(),os.environ['REPORT_PASSWORD'].strip()))).read('scripts/run_contour_bg_benchmark.py').decode()
    exec(compile(ast.Module([n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name in('fast_studio_mask','extract_clean_mask','render_contour_variants')],[]),'contour','exec',flags=__import__('__future__').annotations.compiler_flag),ns); ns['remove']=remove
V=['contour_line','bbox_overlay','contour_dim_bg','dim_bg_noline','optical_halo']; UP=3
def sess(n): o=ort.SessionOptions(); o.intra_op_num_threads=1; return ort.InferenceSession(f'dl_seg/{n}.onnx',o)
CFG={'isnet':('isnet-general-use',1024,(.5,.5,.5),(1,1,1)),'u2':('u2netp',320,(.485,.456,.406),(.229,.224,.225))}
S={}
def remove(im,session):  # rembg と同じ前後処理（アルファだけ使う）
    n,z,me,sd=CFG[session]; S.setdefault(n,None) or S.__setitem__(n,sess(n)); a=np.asarray(im.convert('RGB').resize((z,z),Image.Resampling.LANCZOS)).astype(np.float32); a=(a/max(a.max(),1e-6)-me)/sd
    p=S[n].run(None,{S[n].get_inputs()[0].name:a.transpose(2,0,1)[None].astype(np.float32)})[0][0,0]; p=(p-p.min())/(p.max()-p.min()+1e-9); m=Image.fromarray((p*255).astype(np.uint8)).resize(im.size,Image.Resampling.LANCZOS); o=im.convert('RGBA'); o.putalpha(m); return o
def one(z):
    a,studio=z; im=Image.fromarray(a).resize((288*UP,)*2,Image.Resampling.BICUBIC); m=ns['extract_clean_mask'](im,'isnet','u2',allow_studio=studio); r=ns['render_contour_variants'](im,m,V)
    return [np.asarray(r[v].resize((288,288),Image.Resampling.LANCZOS)) for v in V]+[np.asarray(Image.fromarray(m).resize((288,288),Image.Resampling.BILINEAR))]
if __name__=='__main__':
    load(); st=sys.argv[1]; z=np.load(st+'.npz'); os.makedirs('ctr/'+st,exist_ok=True)
    for k in('Q','C'):
        with Pool(4) as p: R=p.map(one,[(a,k=='C') for a in z[k]],chunksize=4)
        for i,v in enumerate(V+['mask']): np.save(f'ctr/{st}/{k}_{v}.npy',np.stack([r[i] for r in R]))
        print(st,k,len(R),flush=True)
