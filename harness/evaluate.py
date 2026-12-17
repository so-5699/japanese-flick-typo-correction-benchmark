#!/usr/bin/env python3
"""Tune the baseline corrector on the training dev split, then evaluate it
once on the held-out benchmark (../data.jsonl, 1,847 records).

Metric: rank of the intended *reading* among corrected-reading candidates
(R@1/R@5/R@10, MRR), per error type, overcorrection on no-error records,
and mean latency.  A no-correction baseline (original input only) is included.
"""
from __future__ import annotations

import itertools
import json
import random
import time
from collections import defaultdict
from pathlib import Path

from corrector import CharLM, Corrector, load_rows

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "data.jsonl"


def evaluate(corrector, rows, top_k=10):
    ranks = []
    per_type = defaultdict(list)
    start = time.perf_counter()
    for r in rows:
        cands = [c for c, _ in corrector.correct(r["left_context"], r["input_kana"], top_k=top_k)]
        rank = cands.index(r["intended_reading"]) + 1 if r["intended_reading"] in cands else None
        ranks.append(rank)
        per_type[r["error_type"]].append(rank)
    elapsed = time.perf_counter() - start
    return ranks, per_type, elapsed


def metrics(ranks):
    n = len(ranks)
    return {
        "n": n,
        "r1": sum(1 for r in ranks if r == 1) / n,
        "r5": sum(1 for r in ranks if r and r <= 5) / n,
        "r10": sum(1 for r in ranks if r and r <= 10) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


def main():
    train_rows = load_rows(HERE / "train.jsonl")
    dev_rows = load_rows(HERE / "dev.jsonl")
    bench_rows = load_rows(BENCH)

    lm = CharLM()
    lm.train(train_rows)
    lm.save(HERE / "lm.json")

    # ---- tune (lm_weight, cost_scale, length_bonus) on a dev subsample
    rng = random.Random(7)
    dev_sample = rng.sample(dev_rows, 600)
    grid = list(itertools.product([0.5, 0.7], [1.4, 1.8, 2.2], [0.7]))
    results = []
    for lm_w, cost_s, len_b in grid:
        corrector = Corrector(lm, lm_weight=lm_w, cost_scale=cost_s, length_bonus=len_b, beam_width=80)
        ranks, _, _ = evaluate(corrector, dev_sample)
        m = metrics(ranks)
        results.append((m["r1"] + 0.5 * m["r5"], lm_w, cost_s, len_b, m))
        print(f"dev lm_w={lm_w} cost_s={cost_s} len_b={len_b} "
              f"R@1={m['r1']:.3f} R@5={m['r5']:.3f} R@10={m['r10']:.3f}")
    results.sort(reverse=True)
    _, lm_w, cost_s, len_b, dev_m = results[0]
    print(f"best: lm_weight={lm_w} cost_scale={cost_s} length_bonus={len_b} dev={dev_m}")

    corrector = Corrector(lm, lm_weight=lm_w, cost_scale=cost_s, length_bonus=len_b, beam_width=80)

    # ---- full dev + benchmark, once
    out = {"tuned_params": {"lm_weight": lm_w, "cost_scale": cost_s, "length_bonus": len_b},
           "dev_sample_metrics": dev_m}
    for name, rows in [("dev_full", dev_rows), ("benchmark", bench_rows)]:
        ranks, per_type, elapsed = evaluate(corrector, rows)
        err_ranks = [rk for r, rk in zip(rows, ranks) if not r["is_negative"]]
        neg_ranks = [rk for r, rk in zip(rows, ranks) if r["is_negative"]]
        out[name] = {
            "overall": metrics(ranks),
            "errors_only": metrics(err_ranks),
            "negatives": metrics(neg_ranks),
            "overcorrection_rate": 1 - metrics(neg_ranks)["r1"],
            "latency_ms_per_item": elapsed / len(rows) * 1000,
            "by_error_type": {t: metrics(rs) for t, rs in sorted(per_type.items())},
        }
        # no-correction baseline: original input is the only candidate
        base_ranks = [1 if r["input_kana"] == r["intended_reading"] else None for r in rows]
        out[name]["no_correction_baseline"] = {
            "overall": metrics(base_ranks),
            "errors_only": metrics([rk for r, rk in zip(rows, base_ranks) if not r["is_negative"]]),
            "negatives": metrics([rk for r, rk in zip(rows, base_ranks) if r["is_negative"]]),
        }
        print(name, json.dumps(out[name]["overall"]), f"{out[name]['latency_ms_per_item']:.1f} ms/item")

    (HERE / "evaluation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    b = out["benchmark"]
    lines = [
        "# ベースラインモデル評価レポート",
        "",
        "チャネルモデル＋文字trigram LM、ビーム探索（幅80、編集上限3）による",
        "訂正後読み候補の評価。パラメータは訓練データdev分割の部分標本600件で調整し、",
        "ベンチマーク1,847件は最後に一度だけ評価した。",
        "",
        f"調整結果: lm_weight={lm_w}, cost_scale={cost_s}, length_bonus={len_b}",
        "",
        "## ベンチマーク（1,847件）",
        "",
        "| 条件 | R@1 | R@5 | R@10 | MRR |",
        "|---|---:|---:|---:|---:|",
        f"| 全体 | {b['overall']['r1']:.1%} | {b['overall']['r5']:.1%} | {b['overall']['r10']:.1%} | {b['overall']['mrr']:.3f} |",
        f"| 誤りありのみ | {b['errors_only']['r1']:.1%} | {b['errors_only']['r5']:.1%} | {b['errors_only']['r10']:.1%} | {b['errors_only']['mrr']:.3f} |",
        f"| 誤りなしのみ | {b['negatives']['r1']:.1%} | {b['negatives']['r5']:.1%} | {b['negatives']['r10']:.1%} | {b['negatives']['mrr']:.3f} |",
        f"| 訂正なし（原文のみ）全体 | {b['no_correction_baseline']['overall']['r1']:.1%} | - | - | - |",
        "",
        f"- 過剰修正率（誤りなしで正解が1位から外れた割合）: {b['overcorrection_rate']:.1%}",
        f"- 遅延: {b['latency_ms_per_item']:.1f} ms/件（この環境のCPU、Python実装）",
        "",
        "## 誤り種別別（ベンチマーク）",
        "",
        "| 種別 | 件数 | R@1 | R@5 | R@10 |",
        "|---|---:|---:|---:|---:|",
    ]
    for t, m in b["by_error_type"].items():
        lines.append(f"| {t} | {m['n']} | {m['r1']:.1%} | {m['r5']:.1%} | {m['r10']:.1%} |")
    d = out["dev_full"]
    lines += [
        "",
        "## 訓練データdev分割（参考、同一分布）",
        "",
        f"全体 R@1 {d['overall']['r1']:.1%} / R@5 {d['overall']['r5']:.1%} / "
        f"R@10 {d['overall']['r10']:.1%}、誤りあり R@1 {d['errors_only']['r1']:.1%}、"
        f"過剰修正率 {d['overcorrection_rate']:.1%}、遅延 {d['latency_ms_per_item']:.1f} ms/件。",
        "devは訓練と同一のテンプレート分布なので、ベンチマークより高く出る。",
        "",
        "## 注意",
        "",
        "- 指標は訂正後「読み」の順位であり、表記変換は含まない。",
        "- LMはテンプレート合成文で学習しているため、実文の語彙・言い回しには弱い。",
        "- 左文脈は訓練で見た表記のみ読みへ変換でき、未知の左文脈では文脈なしで採点する。",
    ]
    (HERE / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
