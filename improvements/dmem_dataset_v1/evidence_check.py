"""把"答案不在句子文本里"拆成两类原因：改写 / 图片描述。

只读 data/ 下的文件。用法：
  .conda/envs/dmem/bin/python improvements/dmem_dataset_v1/evidence_check.py
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NUM = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
       "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
       "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15"}


def variants(answer):
    a = str(answer).strip().lower()
    out = {a, re.sub(r"\s+", " ", a.replace(",", ""))}
    if a in NUM:
        out.add(NUM[a])
    if a.isdigit():
        for k, v in NUM.items():
            if v == a:
                out.add(k)
    return [x for x in out if x]


def match(text, answer):
    low = (text or "").lower()
    for v in variants(answer):
        if re.search(r"(?<![0-9a-z])" + re.escape(v) + r"(?![0-9a-z])", low):
            return True
    return False


def main():
    raw = json.loads(Path("data/raw/locomo10.json").read_text(encoding="utf-8"))

    turns_by_conv, cap_total, turn_total = [], 0, 0
    for sample in raw:
        c = sample["conversation"]
        out, n = [], 1
        while f"session_{n}" in c:
            for t in c[f"session_{n}"]:
                out.append(t)
            n += 1
        for t in out:
            turn_total += 1
            if t.get("blip_caption"):
                cap_total += 1
        turns_by_conv.append(out)

    rows = [json.loads(l) for l in Path("data/locomo_qa_blocks.jsonl").open(encoding="utf-8")]
    stats = defaultdict(Counter)
    for r in rows:
        cat, ci, ans = r["category"], r["conv"], r["answer"]
        stats[cat]["n"] += 1
        ev = set(r["evidence"])
        if not ev:
            stats[cat]["no_evidence"] += 1
            continue
        turns = [t for t in turns_by_conv[ci] if t.get("dia_id") in ev]
        if not turns:
            stats[cat]["evidence_not_found"] += 1
            continue
        in_text = any(match(t.get("text", ""), ans) for t in turns)
        caps = [t.get("blip_caption", "") for t in turns if t.get("blip_caption")]
        in_cap = any(match(c, ans) for c in caps)
        if in_text:
            stats[cat]["in_turn_text"] += 1
        elif in_cap:
            stats[cat]["caption_only"] += 1
        else:
            stats[cat]["neither"] += 1
        if caps:
            stats[cat]["evidence_has_caption"] += 1

    print(f"原始 turn 总数 {turn_total}，带图片描述的 {cap_total} ({cap_total / turn_total:.1%})\n")
    cols = ["n", "no_evidence", "evidence_not_found", "in_turn_text", "caption_only",
            "neither", "evidence_has_caption"]
    print(" cat " + " ".join(f"{c:>18}" for c in cols))
    for cat in sorted(stats):
        s = stats[cat]
        print(f"{cat:>4} " + " ".join(f"{s[c]:>18}" for c in cols))


if __name__ == "__main__":
    main()
