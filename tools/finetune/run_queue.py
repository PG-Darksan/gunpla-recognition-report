"""queue.json の条件を順に実行する。同時に複数起動しても重複しない"""
import json,subprocess,sys,os,time
Q=json.load(open(sys.argv[1])); th=int(sys.argv[2]); pick=sys.argv[3:] 
for c in Q:
    if pick and not any(c['name'].startswith(p) for p in pick): continue
    lock=f"runs/{c['name']}.lock"; os.makedirs('runs',exist_ok=True)
    if os.path.exists(f"runs/{c['name']}.json"): continue
    try: os.close(os.open(lock,os.O_CREAT|os.O_EXCL))
    except FileExistsError: continue
    c['threads']=th; r=subprocess.run([sys.executable,os.path.join(os.path.dirname(os.path.abspath(__file__)),'train.py'),json.dumps(c)],env=dict(os.environ,OMP_NUM_THREADS=str(th)),stdout=open(f"runs/{c['name']}.log",'w'),stderr=subprocess.STDOUT)
    if r.returncode: print('FAILED',c['name'],flush=True)
    else: print(open(f"runs/{c['name']}.log").read().strip().splitlines()[-1],flush=True)
