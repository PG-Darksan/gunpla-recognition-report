"""U^2-Net(p) による切り抜き。AMX の有る CPU で速く動く様に PyTorch へ変換して使う"""
import os
import torch,time,json,numpy as np
from onnx2torch import convert
from PIL import Image
S=os.path.join(os.environ.get('FT_WORK','.'),'')
def load(): return convert(S+'dl_seg/u2netp.onnx').eval().to(memory_format=torch.channels_last)
mean=torch.tensor([.485,.456,.406]).view(1,3,1,1); std=torch.tensor([.229,.224,.225]).view(1,3,1,1)
if __name__=='__main__':
    import prep; torch.set_num_threads(1); R=json.load(open('manifest.json'))['rows'][:8]; m=load(); L=[]
    for r in R: L.append(np.asarray(Image.open(S+'dl_dalong/img/'+r['file']).convert('RGB').resize((320,320),Image.LANCZOS)))
    x=torch.from_numpy(np.stack(L)).permute(0,3,1,2).float(); x=x/x.amax((1,2,3),keepdim=True); x=((x-mean)/std).contiguous(memory_format=torch.channels_last)
    for bf in (True,False):
        with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16,enabled=bf):
            m(x[:1]); t=time.time(); y=[m(x[i:i+1])[0].float() for i in range(8)]; print('bf16' if bf else 'fp32',(time.time()-t)/8,'s/img'); 
        y=torch.cat(y); 
        if bf: yb=y
        else: print('mean abs diff',float((y-yb).abs().mean()),'agree',float(((y>.5)==(yb>.5)).float().mean()))
