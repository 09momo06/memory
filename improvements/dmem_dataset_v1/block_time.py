"""导出每个块所属的 session 时间戳，供阶段 2 处理时间题。

只读 data/raw/locomo10.json 与 data/test_sents.json，写一个新文件：
  data/locomo_block_time.json

用法：
  .conda/envs/dmem/bin/python improvements/dmem_dataset_v1/block_time.py
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prep_data import split_turn

L = 16


def conversation(sample):
    """返回 (句子列表, 每句所属 session 号)，与 prep_data 的切分顺序一致。"""
    conv = sample["conversation"]
    sents, sess, n = [], [], 1
    while f"session_{n}" in conv:
        for t in conv[f"session_{n}"]:
            for p in split_turn(t.get("text", "")):
                sents.append(f"{t['speaker']}: {p}")
                sess.append(n)
        n += 1
    kept = (len(sents) // L) * L
    return sents[:kept], sess[:kept]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    raw = json.loads(Path("data/raw/locomo10.json").read_text(encoding="utf-8"))
    reference = json.loads(Path("data/test_sents.json").read_text(encoding="utf-8"))

    rebuilt, blocks = [], []
    for ci, sample in enumerate(raw):
        sents, sess = conversation(sample)
        rebuilt.extend(sents)
        times = {n: sample["conversation"].get(f"session_{n}_date_time") for n in set(sess)}
        for start in range(0, len(sents), L):
            idx = sess[start:start + L]
            blocks.append(dict(
                block=len(blocks),
                conv=ci,
                sentence_sessions=idx,
                sessions={str(n): times.get(n) for n in sorted(set(idx))},
                primary_session=idx[0],
                primary_time=times.get(idx[0]),
            ))

    if rebuilt != reference:
        sys.exit("句子序列与 data/test_sents.json 不一致，停止")

    crossing = sum(1 for b in blocks if len(b["sessions"]) > 1)
    missing = sum(1 for b in blocks if not b["primary_time"])
    out = Path("data/locomo_block_time.json")
    out.write_text(json.dumps(dict(
        block_count=len(blocks),
        crossing_blocks=crossing,
        blocks_without_time=missing,
        source="data/raw/locomo10.json session_*_date_time",
        blocks=blocks,
    ), ensure_ascii=False, indent=1), encoding="utf-8")

    manifest = dict(
        output=str(out), output_sha256=sha256_file(out),
        block_count=len(blocks), crossing_blocks=crossing, blocks_without_time=missing,
        source_sha256=sha256_file("data/raw/locomo10.json"),
    )
    out.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"块 {len(blocks)} 个；跨 session 的 {crossing} 个；没有时间戳的 {missing} 个")
    print(f"写出 {out}（{out.stat().st_size} B）")
    print("每个块的 session 数分布：", dict(Counter(len(b["sessions"]) for b in blocks)))


if __name__ == "__main__":
    main()
