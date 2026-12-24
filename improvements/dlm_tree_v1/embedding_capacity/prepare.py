"""Cache frozen sentence embeddings. Run LoCoMo separately after validation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


@torch.inference_mode()
def encode(sentences, tokenizer, model, batch=128):
    order = np.argsort([len(s) for s in sentences])
    result = torch.empty(len(sentences), model.config.hidden_size)
    for start in range(0, len(order), batch):
        ids = order[start:start + batch]
        tokens = tokenizer([sentences[i] for i in ids], padding=True, truncation=True,
                           max_length=256, return_tensors="pt")
        h = model(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        result[ids] = torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1))
    return result.numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--model", default="/mnt/disk1/hf_models/all-MiniLM-L6-v2")
    parser.add_argument("--blocks", type=int, default=4096)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    data = Path("data")
    args.run.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModel.from_pretrained(args.model, local_files_only=True).eval()
    if args.test:
        assert (args.run / "validation.json").is_file()
        assert json.loads((args.run / "encoder.json").read_text())["model"] == args.model
        qa = [json.loads(line) for line in (data / "locomo_qa_blocks.jsonl").read_text().splitlines()]
        np.save(args.run / "queries.npy", encode([q["question"] for q in qa], tok, model))
    else:
        (args.run / "encoder.json").write_text(json.dumps(vars(args), default=str, indent=2))
    for split in (["test"] if args.test else ["train", "valid"]):
        texts = json.loads((data / f"{split}_sents.json").read_text())
        meta = np.load(data / f"{split}_meta.npy")
        assert len(texts) == 16 * len(meta)
        ids = np.arange(len(meta))
        if split == "train":
            ids = np.sort(np.random.default_rng(42).choice(ids, args.blocks, replace=False))
        strings = [texts[i * 16 + j] for i in ids for j in range(16)]
        x = encode(strings, tok, model).reshape(len(ids), 16, -1)
        np.save(args.run / f"{split}.npy", x)
        np.save(args.run / f"{split}_ids.npy", ids)
        print(split, x.shape, flush=True)


if __name__ == "__main__":
    main()
