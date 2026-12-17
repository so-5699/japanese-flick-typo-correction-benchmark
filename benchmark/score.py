#!/usr/bin/env python3
"""Score anco evaluate output against data.jsonl.

Usage: python3 score.py [result.json]
Writes scored.jsonl and report.md next to this script.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
result_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "anco_result.json"

rows = [json.loads(line) for line in (HERE / "data.jsonl").open(encoding="utf-8")]
result = json.loads(result_path.read_text(encoding="utf-8"))
items = result["items"]
assert len(items) == len(rows), f"result {len(items)} != data {len(rows)}"

scored = []
for row, item in zip(rows, items):
    assert item["query"] == row["input_kana"], (item["query"], row["input_kana"])
    outputs = [o["text"] for o in item.get("outputs", [])]
    rank = next((i + 1 for i, text in enumerate(outputs)
                 if text in row["acceptable_surfaces"]), None)
    scored.append({**row, "outputs": outputs, "rank": rank,
                   "top1": outputs[0] if outputs else None})

with (HERE / "scored.jsonl").open("w", encoding="utf-8") as f:
    for s in scored:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")


def metrics(subset):
    n = len(subset)
    if n == 0:
        return None
    return {
        "n": n,
        "r1": sum(1 for s in subset if s["rank"] == 1) / n,
        "r5": sum(1 for s in subset if s["rank"] and s["rank"] <= 5) / n,
        "r10": sum(1 for s in subset if s["rank"] and s["rank"] <= 10) / n,
        "mrr": sum(1 / s["rank"] for s in subset if s["rank"]) / n,
        "miss": sum(1 for s in subset if s["rank"] is None) / n,
    }


def table(title, key):
    groups = defaultdict(list)
    for s in scored:
        groups[key(s)].append(s)
    lines = [f"## {title}", "", "| 区分 | 件数 | R@1 | R@5 | R@10 | MRR | 候補なし |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in sorted(groups):
        m = metrics(groups[name])
        lines.append(f"| {name} | {m['n']} | {m['r1']:.1%} | {m['r5']:.1%} | "
                     f"{m['r10']:.1%} | {m['mrr']:.3f} | {m['miss']:.1%} |")
    return lines + [""]


overall = metrics(scored)
errors_only = metrics([s for s in scored if not s["is_negative"]])
negatives = [s for s in scored if s["is_negative"]]
neg_m = metrics(negatives)
exec_time = result.get("execution_time")

lines = [
    "# azooKey フリック誤タップ実測レポート",
    "",
    f"- 件数: {overall['n']}（誤りあり {errors_only['n']} / 誤りなし {neg_m['n']}）",
    f"- 全体: R@1 {overall['r1']:.1%} / R@5 {overall['r5']:.1%} / "
    f"R@10 {overall['r10']:.1%} / MRR {overall['mrr']:.3f}",
    f"- 誤りありのみ: R@1 {errors_only['r1']:.1%} / R@5 {errors_only['r5']:.1%} / "
    f"R@10 {errors_only['r10']:.1%} / MRR {errors_only['mrr']:.3f}",
    f"- 誤りなし（過剰修正チェック）: R@1 {neg_m['r1']:.1%} "
    f"（1位から外れた割合 {1 - neg_m['r1']:.1%}）",
]
if exec_time:
    lines.append(f"- 実行時間: {exec_time:.1f}秒（1件あたり {exec_time / overall['n'] * 1000:.0f}ms）")
lines.append("")
lines += table("誤り種別", lambda s: s["error_type"])
lines += table("split", lambda s: s["split"])
lines += table("ドメイン", lambda s: s["domain"])
lines += table("入力長", lambda s: "2-3" if len(s["input_kana"]) <= 3 else
               "4-6" if len(s["input_kana"]) <= 6 else "7+")

misses = [s for s in scored if s["rank"] is None and not s["is_negative"]]
lines += ["## 候補に入らなかった例（先頭30件）", ""]
for s in misses[:30]:
    lines.append(f"- {s['left_context']}｜{s['input_kana']} → 正解「{s['intended_surface']}」"
                 f"（{s['error_type']}）1位「{s['top1']}」")
lines.append("")

(HERE / "report.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:30]))
