"""LoCoMo 的 QA 映射到现有的 846 个块。

只读 data/raw/locomo10.json 与 data/test_sents.json，不写任何既有文件。

正确性保证：重建出的句子序列必须与 data/test_sents.json 逐条相同，
不同就在第一个差异处报错退出，不产出任何映射。这样块编号才对得上
现有的 data/test_x.npy（[846,16,1024]）。

用法：
  .conda/envs/dmem/bin/python -m improvements.dataset_v1.locomo_qa --check
  .conda/envs/dmem/bin/python -m improvements.dataset_v1.locomo_qa --out data/locomo_qa_blocks.jsonl
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prep_data import split_turn  # 与建块时完全相同的切句规则

L = 16
EV_SPLIT = re.compile(r"[;,]")


def conversation_sentences(sample):
    """复刻 prep_data.load_locomo 的顺序；同时记录 dia_id → 句子下标。

    返回 (sentences, spans)，spans 是 {dia_id: [句子下标, ...]}。
    一个 turn 可能被切成多句，所以是一个列表。
    """
    conv = sample["conversation"]
    sentences, spans, n = [], {}, 1
    while f"session_{n}" in conv:
        for turn in conv[f"session_{n}"]:
            parts = split_turn(turn.get("text", ""))
            start = len(sentences)
            sentences.extend(f"{turn['speaker']}: {p}" for p in parts)
            dia = turn.get("dia_id")
            if dia:
                spans.setdefault(dia, []).extend(range(start, len(sentences)))
        n += 1
    return sentences, spans


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def evidence_list(raw):
    ev = raw.get("evidence") or []
    if isinstance(ev, str):
        ev = [p for p in EV_SPLIT.split(ev)]
    return [str(x).strip() for x in ev if str(x).strip()]


def load_qa(path):
    """给后续评测用的读取接口。"""
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw/locomo10.json")
    ap.add_argument("--sentences", default="data/test_sents.json")
    ap.add_argument("--out", default="data/locomo_qa_blocks.jsonl")
    ap.add_argument("--dev-convs", default="0,1,2,3,4",
                    help="哪些对话算 dev；其余算 test。默认前 5 段")
    ap.add_argument("--check", action="store_true", help="只校验句子序列，不产出映射")
    ap.add_argument("--force", action="store_true", help="允许覆盖已存在的输出")
    args = ap.parse_args()

    raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    reference = json.loads(Path(args.sentences).read_text(encoding="utf-8"))
    dev = {int(x) for x in args.dev_convs.split(",") if x.strip()}

    # 第一步：重建句子序列并裁剪成 16 的整数倍（与 prep_data.dump 一致）
    per_conv, rebuilt = [], []
    for ci, sample in enumerate(raw):
        sents, spans = conversation_sentences(sample)
        kept = (len(sents) // L) * L
        per_conv.append(dict(
            conv=ci,
            n_sent=kept,
            n_block=kept // L,
            spans={k: [i for i in v if i < kept] for k, v in spans.items()},
            qa=sample.get("qa", []),
        ))
        rebuilt.extend(sents[:kept])

    # 第二步：与现有句子表逐条比对，这是整个映射的前提
    if len(rebuilt) != len(reference):
        sys.exit(f"句子数不一致：重建 {len(rebuilt)} vs 现有 {len(reference)}")
    for i, (mine, ref) in enumerate(zip(rebuilt, reference)):
        if mine != ref:
            sys.exit(f"第 {i} 句不一致：\n  重建 {mine!r}\n  现有 {ref!r}")
    if len(rebuilt) % L:
        sys.exit(f"总句数 {len(rebuilt)} 不是 {L} 的整数倍，块边界对不齐")

    n_block = len(rebuilt) // L
    print(f"句子序列校验通过：{len(rebuilt)} 句 / {n_block} 块 / {len(raw)} 段对话")
    if args.check:
        return

    # 第三步：把 evidence 映射到句子与块
    out_path = Path(args.out)
    if out_path.exists() and not args.force:
        sys.exit(f"{out_path} 已存在；确认要覆盖请加 --force")

    records, stats = [], Counter()
    offset = 0
    for c in per_conv:
        for qi, qa in enumerate(c["qa"]):
            ev = evidence_list(qa)
            sent_ids, missing = [], []
            for dia in ev:
                ids = c["spans"].get(dia)
                if not ids:
                    missing.append(dia)
                else:
                    sent_ids.extend(ids)
            sent_ids = sorted(set(sent_ids))
            blocks = sorted({offset // L + i // L for i in sent_ids})
            records.append(dict(
                qa_id=f"c{c['conv']:02d}_q{qi:03d}",
                conv=c["conv"],
                split="dev" if c["conv"] in dev else "test",
                question=qa.get("question"),
                answer=qa.get("answer"),
                adversarial_answer=qa.get("adversarial_answer"),
                category=qa.get("category"),
                evidence=ev,
                sent_ids=[offset + i for i in sent_ids],
                blocks=blocks,
                missing_evidence=missing,
            ))
            stats["qa"] += 1
            stats["with_evidence"] += bool(ev)
            stats["mapped"] += bool(sent_ids)
            stats["single_block"] += len(blocks) == 1
            stats["has_missing"] += bool(missing)
        offset += c["n_sent"]

    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    manifest = dict(
        source_raw=args.raw, source_raw_sha256=sha256_file(args.raw),
        source_sentences=args.sentences, source_sentences_sha256=sha256_file(args.sentences),
        output=str(out_path), output_sha256=sha256_file(out_path),
        sentences=len(rebuilt), blocks=n_block, conversations=len(raw),
        sentence_check="exact_match",
        dev_convs=sorted(dev),
        qa_total=stats["qa"],
        qa_with_evidence=stats["with_evidence"],
        qa_mapped=stats["mapped"],
        qa_single_block=stats["single_block"],
        qa_with_missing_evidence=stats["has_missing"],
        per_conv=[dict(conv=c["conv"], sentences=c["n_sent"], blocks=c["n_block"], qa=len(c["qa"])) for c in per_conv],
        category_counts=dict(sorted(Counter(r["category"] for r in records).items(), key=str)),
    )
    mpath = out_path.with_suffix(".manifest.json")
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"QA {stats['qa']} 条：有 evidence {stats['with_evidence']}，"
          f"成功映射 {stats['mapped']}，只落在单个块 {stats['single_block']}，"
          f"含缺失 evidence {stats['has_missing']}")
    print(f"写出 {out_path}（{out_path.stat().st_size} B）与 {mpath.name}")
    print("split:", dict(Counter(r["split"] for r in records)))
    print("category:", manifest["category_counts"])


if __name__ == "__main__":
    main()
