"""排查指定 qa_id 的证据映射。只读 data/ 下的文件。

用法：
  .conda/envs/dmem/bin/python -m improvements.dmem_dataset_v1.inspect_qa c03_q012 c04_q164

注意：locomo_qa_blocks.jsonl 里的 blocks / sent_ids 是全局编号；
本脚本先换算成本段对话内的局部编号再打印。
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prep_data import split_turn

L = 16


def build(raw):
    convs = []
    for sample in raw:
        c = sample["conversation"]
        out, n = [], 1
        while f"session_{n}" in c:
            for t in c[f"session_{n}"]:
                for p in split_turn(t.get("text", "")):
                    out.append(dict(sent=f"{t['speaker']}: {p}", dia=t.get("dia_id"), session=n))
            n += 1
        kept = (len(out) // L) * L
        convs.append(out[:kept])
    return convs


def main(ids):
    raw = json.loads(Path("data/raw/locomo10.json").read_text(encoding="utf-8"))
    convs = build(raw)
    off_s, o = [], 0
    for c in convs:
        off_s.append(o)
        o += len(c)
    off_b = [x // L for x in off_s]

    qas = {}
    for line in Path("data/locomo_qa_blocks.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        qas[r["qa_id"]] = r

    for qid in ids:
        q = qas.get(qid)
        if not q:
            print(f"{qid}: 不存在")
            continue
        ci = q["conv"]
        local = [b - off_b[ci] for b in q["blocks"]]
        print("=" * 78)
        print(f"{qid}  conv={ci}  cat={q['category']}  (本段全局块起点 {off_b[ci]}, 句起点 {off_s[ci]})")
        print(f"Q: {q['question']}")
        print(f"A: {q['answer']}")
        print(f"evidence: {q['evidence']}  全局块 {q['blocks']} → 局部块 {local}")
        for b in local:
            print(f"-- 局部块 {b}（全局 {b + off_b[ci]}）--")
            for i, s in enumerate(convs[ci][b * L:(b + 1) * L]):
                print(f"  [{b * L + i:4d}] {s['sent']}")

        a = str(q["answer"]).strip()
        pat = re.compile(r"(?<![0-9A-Za-z])" + re.escape(a) + r"(?![0-9A-Za-z])", re.I)
        hits = [i for i, s in enumerate(convs[ci]) if pat.search(s["sent"])]
        if hits:
            print(f"答案（整词匹配）出现在局部句 {hits[:12]} → 局部块 {sorted({i // L for i in hits})[:12]}"
                  f" → 全局块 {sorted({i // L + off_b[ci] for i in hits})[:12]}")
        else:
            print("答案在整段对话里没有原样整词出现（推断 / 改写 / 来自 session 时间戳）")


if __name__ == "__main__":
    main(sys.argv[1:])
