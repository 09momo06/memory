"""Paired RAG comparison on locally retrieved source sentences."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..qa_reader import SYSTEM_PROMPT, USER_PROMPT, score
from .train import save_csv


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--per-conv", type=int, default=20, help="0 uses all mapped category 1–4 questions")
    parser.add_argument("--model", default="/mnt/disk1/hf_models/Qwen2.5-0.5B-Instruct")
    args = parser.parse_args()
    run = args.run
    torch.set_num_threads(12)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16).eval()
    texts = json.loads(Path("data/test_sents.json").read_text())
    times = json.loads(Path("data/locomo_block_time.json").read_text())["blocks"]
    qa = [json.loads(s) for s in Path("data/locomo_qa_blocks.jsonl").read_text().splitlines()]
    mapped = {a["qa_id"]: a for a in qa if a["sent_ids"] and a["category"] != 5}
    rng = np.random.default_rng(42)
    picked = set()
    for conv in sorted({a["conv"] for a in mapped.values()}):
        ids = [key for key, a in mapped.items() if a["conv"] == conv]
        picked.update(rng.choice(ids, min(len(ids), args.per_conv or len(ids)), replace=False))
    tasks = {}
    for line in (run / "rankings.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["qa_id"] in picked:
            tasks.setdefault((row["qa_id"], tuple(sorted(row["hits"]))), []).append(row["method"])
    batch = []
    for (qid, hits), methods in tasks.items():
        memory = []
        for sid in hits:
            block = times[sid // 16]
            date = block["sessions"][str(block["sentence_sessions"][sid % 16])]
            memory.append(f"[{date}] {texts[sid]}")
        prompt = tok.apply_chat_template([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.format(
                memory="\n".join(memory), question=mapped[qid]["question"])}],
            add_generation_prompt=True, tokenize=False)
        batch.append((prompt, qid, methods))
    batch.sort(key=lambda item: len(item[0]))
    rows = []
    for start in range(0, len(batch), 24):
        group = batch[start:start + 24]
        tokens = tok([p for p, *_ in group], return_tensors="pt", padding=True)
        out = model.generate(**tokens, max_new_tokens=24, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        answers = tok.batch_decode(out[:, tokens.input_ids.shape[1]:], skip_special_tokens=True)
        for (_, qid, methods), answer in zip(group, answers):
            a = mapped[qid]
            scores = score(answer, a["answer"], a["category"])
            for method in methods:
                rows.append(dict(qa_id=qid, conv=a["conv"], method=method, prediction=answer,
                                 f1=scores["f1"], em=scores["em"]))
        if start % 120 == 0:
            print(start, len(batch), flush=True)
    summaries = []
    for method in sorted({r["method"] for r in rows}):
        subset = [r for r in rows if r["method"] == method]
        assert len(subset) == len(picked) == len(set(r["qa_id"] for r in subset))
        summaries.append(dict(method=method, n=len(subset),
                              **{k: np.mean([r[k] for r in subset]) for k in ["f1", "em"]}))
    label = str(args.per_conv or "all")
    (run / f"reader_{label}.json").write_text(json.dumps(vars(args), default=str, indent=2))
    save_csv(run / f"answers_{label}.csv", rows)
    save_csv(run / f"qa_{label}.csv", summaries)
    print(summaries)


if __name__ == "__main__":
    main()
