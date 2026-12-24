"""Parallel bounded range requests for large objects; final LFS check is mandatory."""
from common import CACHE, read
from concurrent.futures import ThreadPoolExecutor,as_completed
import requests,hashlib,os,time

def piece(job):
    url,part,offset,end,size=job
    for i in range(12):
        try:
            host=os.environ['HF_ENDPOINT'] if i%2==0 else 'https://huggingface.co'
            r=requests.get(host+url,headers={'Range':f'bytes={offset}-{end}'},timeout=(15,60),stream=True)
            with r:
                if r.status_code==206 and r.headers.get('Content-Range')==f'bytes {offset}-{end}/{size}':
                    content=r.content
                    if len(content)==end+1-offset:
                        with part.open('r+b') as f:
                            f.seek(offset)
                            f.write(content)
                        with part.with_suffix('.done').open('a') as f:
                            f.write(f'{offset}\n')
                        return
        except requests.RequestException:
            pass
        time.sleep(1+i)
    raise IOError((part,offset))


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):
            h.update(b)
    return h.hexdigest()


if __name__=='__main__':
    jobs=[]
    moves=[]
    step=16*2**20
    for role in ['encoder','decoder']:
        info=read('SONAR_200_text_'+role+'.json')
        for item in info['files']:
            name=item['rfilename']
            if not name.endswith('.safetensors'):
                continue
            path=CACHE/info['id']/name
            size=item['size']
            if path.exists():
                assert digest(path)==item['lfs']['sha256']
                continue
            part=path.with_suffix('.safetensors.part')
            part.touch(exist_ok=True)
            log=part.with_suffix('.done')
            if not log.exists():
                log.write_text(str(part.stat().st_size)+'\n')
            start,*completed=map(int,log.read_text().split())
            for offset in range(start,size,step):
                if offset not in completed:
                    jobs.append(('/'+info['id']+'/resolve/main/'+name,part,offset,min(offset+step,size)-1,size))
            moves.append((part,path,item))
    with ThreadPoolExecutor(12) as pool:
        for i,job in enumerate(as_completed([pool.submit(piece,j) for j in jobs]),1):
            job.result()
            if i%10==0: print(time.ctime(),i,len(jobs),flush=True)
    for p,d,item in moves:
        assert digest(p)==item['lfs']['sha256'],p
        p.replace(d)
        print('verified',d,flush=True)
