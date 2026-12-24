"""写真を 288px の正方形に揃え、切り抜きマスクを作る"""
import json,os,sys,numpy as np,torch
from multiprocessing import get_context
from PIL import Image
S=os.path.join(os.environ.get('FT_WORK','.'),''); N=288; R=json.load(open('manifest.json'))['rows']; K=json.load(open('manifest.json'))['kits']
def work(a):
    w,n=a; import segt; torch.set_num_threads(1); m=segt.load(); X=np.load('X.npy',mmap_mode='r+'); Mk=np.load('M.npy',mmap_mode='r+'); todo=[]
    def flush():
        if not todo: return
        x=torch.from_numpy(np.stack([t[1] for t in todo])).permute(0,3,1,2).float(); x=x/x.amax((1,2,3),keepdim=True); x=((x-segt.mean)/segt.std).contiguous(memory_format=torch.channels_last)
        with torch.inference_mode(),torch.autocast('cpu',torch.bfloat16): y=m(x)[0].float()[:,0].numpy()
        for (i,_,sz),p in zip(todo,y):
            p=(p-p.min())/(np.ptp(p)+1e-6); p=np.asarray(Image.fromarray((p*255).astype(np.uint8)).resize(sz,Image.BILINEAR)); y0=(N-sz[1])//2; x0=(N-sz[0])//2; Mk[i,y0:y0+sz[1],x0:x0+sz[0]]=p
        todo.clear()
    for i in range(w,len(R),n):
        r=R[i]; im=Image.open(S+'dl_dalong/img/'+r['file']).convert('RGB'); k=N/max(im.size); im=im.resize((max(1,round(im.size[0]*k)),max(1,round(im.size[1]*k))),Image.BICUBIC); a=np.asarray(im)
        e=np.concatenate([a[:4].reshape(-1,3),a[-4:].reshape(-1,3),a[:,:4].reshape(-1,3),a[:,-4:].reshape(-1,3)]); A=np.empty((N,N,3),np.uint8); A[:]=np.median(e,0).astype(np.uint8); y0=(N-a.shape[0])//2; x0=(N-a.shape[1])//2; A[y0:y0+a.shape[0],x0:x0+a.shape[1]]=a; X[i]=A
        if r['split']=='train' or (r['role']!='close' and not(r['role']=='view' and r['j']==0)): todo.append((i,np.asarray(im.resize((320,320),Image.BILINEAR)),im.size))
        if len(todo)==4: flush()
        if i%400==w: print(i,flush=True)
    flush()
if __name__=='__main__':
    for f,sh in (('X.npy',(len(R),N,N,3)),('M.npy',(len(R),N,N))): np.lib.format.open_memmap(f,'w+',np.uint8,sh).flush()
    ps=[get_context('spawn').Process(target=work,args=((w,4),)) for w in range(4)]; [p.start() for p in ps]; [p.join() for p in ps]; assert all(p.exitcode==0 for p in ps); json.dump(R,open('rows.json','w'),ensure_ascii=False); print('ALL',len(R))
