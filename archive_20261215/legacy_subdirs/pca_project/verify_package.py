"""核验打包文件完整性；不启动 GPU，不依赖第三方包。"""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
checks = json.loads((root / 'FILES_SHA256.json').read_text())
for rel, expected in checks.items():
    h = hashlib.sha256()
    with (root / rel).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    if h.hexdigest() != expected:
        raise SystemExit('文件校验失败: ' + rel)
print(f'文件校验通过：{len(checks)} 个文件')
