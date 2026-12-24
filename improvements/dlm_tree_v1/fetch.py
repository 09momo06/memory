"""Register the read-only public snapshots. Never download or duplicate weights."""
from pathlib import Path
import sys
from .config import MODEL_PATHS, read, save, sha


def fetch(run):
    paths = {}
    for key,path in MODEL_PATHS.items():
        if not (path/'model.safetensors.index.json').is_file():
            raise FileNotFoundError(path)
        paths[key] = str(path)
    save(run/'models.json',paths)


def verify_snapshots(run):
    from safetensors import safe_open
    verified = {}
    paths = read(run/'models.json')
    if paths != {k:str(v) for k,v in MODEL_PATHS.items()}:
        raise RuntimeError('Unexpected public model path')
    for name, path in MODEL_PATHS.items():
        index = read(path/'model.safetensors.index.json')['weight_map']
        parts = set(index.values())
        if len(parts)!={'base':6, 'reader':4}[name]:
            raise RuntimeError('Unexpected shard count')
        source = run/f'source_{name}.json'
        official = read(source) if source.is_file() else {}
        manifest = {}
        for part in sorted(parts):
            if Path(part).name!=part:
                raise RuntimeError('Invalid shard name')
            expected = {k for k,v in index.items() if v==part}
            with safe_open(path/part,framework='pt',device='cpu') as f:
                if set(f.keys())!=expected:
                    raise RuntimeError('Index mismatch: '+part)
        files = parts | {'tokenizer.json','tokenizer_config.json','config.json',
                         'generation_config.json','model.safetensors.index.json'}
        files.update(['configuration_llada.py','modeling_llada.py','special_tokens_map.json']
                     if name=='base' else ['vocab.json','merges.txt'])
        for filename in sorted(files):
            file = path/filename
            digest = sha(file)
            if official:
                expected = official[filename]
                if digest!=expected['sha256'] or file.stat().st_size!=expected['size']:
                    raise RuntimeError('ModelScope hash or size mismatch: '+filename)
            manifest[filename] = digest
        verified[name] = manifest
        save(run/'model_hashes.json',verified)


if __name__ == '__main__':
    fetch(Path(sys.argv[1]))
