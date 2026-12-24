"""Render validation curves and paired, conversation-clustered RAG differences."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .train import save_csv


def read(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def paired(rows, metric, method):
    base = {r["qa_id"]: float(r[metric]) for r in rows if r["method"] == "flat"}
    delta = [[] for _ in range(10)]
    for r in rows:
        if r["method"] == method:
            delta[int(r["conv"])].append(float(r[metric]) - base[r["qa_id"]])
    totals, counts = np.array([sum(x) for x in delta]), np.array([len(x) for x in delta])
    assert counts.sum() == len(base) and counts.min() > 0
    idx = np.random.default_rng(42).integers(0, 10, (10000, 10))
    diff = totals[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.quantile(diff, [.025, .975])
    return dict(metric=metric, n=len(base), method=method, minus_flat=totals.sum()/len(base),
                low=lo, high=hi)


def chart(run):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    depth = read(run / "depth.csv")
    diag = read(run / "diagnostics.csv")
    loss = [r for r in read(run / "loss.csv") if r["method"] == "diffusion"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.subplots_adjust(left=.06, right=.98, top=.82, bottom=.22, wspace=.22)
    colors = ["#184C88", "#078577", "#CC552A", "#8D68B2"]
    for method, name, color in zip(["direct", "pca", "diffusion", "ensemble"],
                                   ["直接回归", "主成分补零", "八步扩散", "五次扩散取均值"], colors):
        values = ([float(r["valid_ensemble_cos"]) for r in diag] if method == "ensemble" else
                  [float(r["cos"]) for r in depth if r["method"] == method and r["order"] == "semantic"])
        ax.plot(range(1, 5), values, "o-", lw=2, label=name, color=color, ms=5)
    ax.axhline(.75, color="#888888", ls="--", lw=1)
    ax.set_xticks(range(1,5), [f"{i} 层 / {2**i} 句" for i in range(1,5)], fontproperties=font)
    ax.set_ylim(.35, 1)
    ax.set_title("从单根恢复叶子的平均余弦", loc="left", fontproperties=font, fontsize=14, pad=15)
    for i, c in enumerate(colors, 1):
        bx.plot([int(r["step"]) for r in loss], [float(r[f"valid_d{i}"]) for r in loss],
                lw=2, color=c, label=f"第 {i} 层")
    bx.set_title("已知真实父节点时的验证损失", loc="left", fontproperties=font, fontsize=14, pad=15)
    bx.set_xticks(range(0,2401,600))
    bx.set_xlabel("训练步数", fontproperties=font)
    for a in [ax, bx]:
        a.spines[:].set_visible(False)
        a.grid(axis="y", color="#E5E9EE")
        a.tick_params(length=0, pad=6, colors="#394456")
        a.legend(prop=font, ncol=2, loc="upper center", bbox_to_anchor=(.5,-.17),
                 frameon=False, borderaxespad=0)
    fig.savefig(run / "capacity.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--label", default="20")
    args = parser.parse_args()
    run = args.run
    chart(run)
    rankings = [json.loads(line) for line in (run / "rankings.jsonl").read_text().splitlines()]
    answers = read(run / f"answers_{args.label}.csv")
    save_csv(run / f"paired_{args.label}.csv",
             [paired(rows, metric, method) for rows, metric in [(rankings, "hit5"), (answers, "f1")]
              for method in ["diffusion", "stream", "direct", "pca"]])


if __name__ == "__main__":
    main()
