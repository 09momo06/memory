"""Read public HF weights, validate against repository metadata, keep resumable parts."""
import hashlib, os, requests, time
from concurrent.futures import ThreadPoolExecutor
from common import CACHE, write

hosts=[os.environ['HF_ENDPOINT'],'https://huggingface.co']
def download(job):
    repo,sha,f=job
    name=f['rfilename']
    dest=CACHE/repo/name
    dest.parent.mkdir(exist_ok=True,parents=True)
    tmp=dest.with_suffix(dest.suffix+'.part')
    size=f['size']
    def verify(p):
        if p.stat().st_size!=size:
            return False
        h=hashlib.sha256() if 'lfs' in f else hashlib.sha1(f'blob {size}\0'.encode())
        with p.open('rb') as stream:
            for buff in iter(lambda:stream.read(2**20),b''):
                h.update(buff)
        return h.hexdigest()==(f['lfs']['sha256'] if 'lfs' in f else f['blobId'])
    if dest.exists() and verify(dest):
        return
    for attempt in range(8):
        start=tmp.stat().st_size if tmp.exists() else 0
        url=hosts[attempt%2]+'/'+repo+'/resolve/'+(sha if attempt%4<2 else 'main')+'/'+name
        try:
            with requests.get(url,stream=True,timeout=(20,90),headers={'Range':f'bytes={start}-'} if start else {}) as r:
                if not r.ok:
                    print(name,r.status_code,flush=True)
                    continue
                if r.status_code==206:
                    assert r.headers['Content-Range'].startswith(f'bytes {start}-')
                with tmp.open('ab' if r.status_code==206 else 'wb') as fp:
                    for chunk in r.iter_content(1024**2):
                        fp.write(chunk)
            if verify(tmp):
                tmp.replace(dest)
                print(repo,name,size,flush=True)
                return
            print('incomplete',name,tmp.stat().st_size,flush=True)
            if tmp.stat().st_size>=size:
                tmp.unlink()
        except requests.RequestException as exc:
            print(name,type(exc).__name__,flush=True)
            time.sleep(2)
    raise RuntimeError(name)

jobs=[]
for repo in ['cointegrated/SONAR_200_text_encoder','raxtemur/SONAR_200_text_decoder']:
    r=requests.get(hosts[0]+'/api/models/'+repo+'?blobs=true',timeout=30)
    r.raise_for_status()
    meta=r.json()
    write(repo.split('/')[1]+'.json',dict(id=repo,sha=meta['sha'],files=meta['siblings']))
    for f in meta['siblings']:
        if f['rfilename'].endswith(('.json','.safetensors','.model','.md')):
            jobs.append((repo,meta['sha'],f))
with ThreadPoolExecutor(4) as pool:
    list(pool.map(download,sorted(jobs,key=lambda job:-job[2]['size'])))
