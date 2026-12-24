"""全量统计：答案是否落在映射的块里。只读。

用法：
  .conda/envs/dmem/bin/python -m improvements.dmem_dataset_v1.survey
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prep_data import split_turn
from improvements.dmem_dataset_v1.inspect_qa import build

L = 16
NUM = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
       "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
       "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15"}


def variants(answer):
    a = str(answer).strip().lower()
    out = {a}
    out.add(re.sub(r"\s+", " ", a.replace(",", "")))
    if a in NUM:
        out.add(NUM[a])
    if a.isdigit() and a in NUM.values():
        for k, v in NUM.items():
            if v == a:
                out.add(k)
    return [x for x in out if x]


def matches(text, answer):
    low = text.lower()
    for v in variants(answer):
        pat = r"(?<![0-9a-z])" + re.escape(v) + r"(?![0-9a-z])"
        if re.search(pat, low):
            return True
    return False


def main():
    raw = json.loads(Path("data/raw/locomo10.json").read_text(encoding="utf-8"))
    convs = build(raw)
    rows = [json.loads(l) for l in Path("data/locomo_qa_blocks.jsonl").open(encoding="utf-8")]

    off_b, o = [], 0
    for c in convs:
        off_b.append(o // 16)
        o += len(c)

    by_cat = defaultdict(Counter)
    multihop = Counter()
    for r in rows:
        cat = r["category"]
        by_cat[cat]["total"] += 1
        if not r["blocks"]:
            by_cat[cat]["no_blocks"] += 1
            continue
        ci = r["conv"]
        sents = convs[ci]
        local_blocks = [b - off_b[ci] for b in r["blocks"]]
        mapped = set()
        for b in local_blocks:
            mapped.update(range(b * 16, min(b * 16 + 16, len(sents))))
        hit_in = any(matches(sents[i]["sent"], r["answer"]) for i in mapped)
        hit_out = any(matches(sent["sent"], r["answer"]) for i, sent in enumerate(sents) if i not in mapped)
        if hit_in:
            by_cat[cat]["in_mapped"] += 1
        elif hit_out:
            by_cat[cat]["elsewhere"] += 1
        else:
            by_cat[cat]["nowhere"] += 1
        if cat == 1:
            total_b = len(local_blocks)
            hit_b = sum(1 for b in local_blocks
                        if any(matches(sents[i]["sent"], r["answer"])
                               for i in range(b * 16, min(b * 16 + 16, len(sents)))))
            multihop[f"{hit_b}/{total_b}"] += 1

    print(f"{'cat':>4} {'total':>6} {'no_blk':>7} {'in_mapped':>10} {'elsewhere':>10} {'nowhere':>8}")
    for cat in sorted(by_cat):
        c = by_cat[cat]
        print(f"{cat:>4} {c['total']:>6} {c['no_blocks']:>7} {c['in_mapped']:>10} "
              f"{c['elsewhere']:>10} {c['nowhere']:>8}")
    tot = Counter()
    for c in by_cat.values():
        tot.update(c)
    print(f"{'ALL':>4} {tot['total']:>6} {tot['no_blocks']:>7} {tot['in_mapped']:>10} "
          f"{tot['elsewhere']:>10} {tot['nowhere']:>8}")
    print("\n多跳题：列出块中命中答案的块数/列出块数")
    for k, v in sorted(multihop.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
