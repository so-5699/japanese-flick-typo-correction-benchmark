#!/usr/bin/env python3
"""Combined-data ('best of both') learning comparison.

Same architecture as ../training/corrector.py (channel model + char trigram
LM, beam 80).  Only the LM training data and tuned parameters differ:

  a_ours        : enhanced training data only (92,505 rows, with context)
  b_flick       : Flick-Error-Dataset Balance train split only (word units)
  c_combined    : a + b simple sum
  d_combined_w03: a + b with Flick counts weighted 0.3
  e_combined_w3 : a + b with Flick counts weighted 3.0

Protocol (leakage control):
  * All tuning (lm_weight, cost_scale, length_bonus, and the original-input
    margin bonus) uses ONLY a stratified sample of ../training/dev.jsonl.
    The benchmark (../data.jsonl, 1,847 rows) and the real-data slices are
    evaluated once, after parameters are frozen.
  * Tuning objective, fixed in advance:
        0.5 * error R@1 + 0.5 * no-error R@1 + 0.25 * overall R@5
    i.e. error correction and overcorrection avoidance count equally,
    rather than by their dev frequency.
  * Margin is applied post-hoc to the top-50 candidate list (bonus added to
    the candidate equal to the observed input), so all margin values are
    scored from one candidate generation pass.
  * Flick-Error-Dataset is downloaded to a temp file and deleted; only
    aggregates/results are kept (MIT licence, no redistribution).  The same
    correct-word hash split as ../comparison/run_comparison.py is used, so
    held-out Flick words never enter any LM.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
import time
import urllib.request
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "training"))
from corrector import CharLM, Corrector, load_rows  # noqa: E402

FLICK_URL = ("https://raw.githubusercontent.com/enfance-prog/"
             "TypeCorrectionTrainingData-for-JapaneseIME/main/"
             "flick_errors_balance.txt")
GRID = list(itertools.product([0.3, 0.5, 0.7], [1.8, 2.6], [0.0, 0.7]))
MARGINS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
TOP_POOL = 50


class WeightedCharLM(CharLM):
    """CharLM whose training rows can carry a count weight."""

    def train_weighted(self, weighted_rows):
        for rows, weight in weighted_rows:
            for r in rows:
                self.left_reading.setdefault(r["left_context"],
                                             r.get("left_reading", ""))
                for seq in ("\x02" * (self.order - 1)
                            + r.get("left_reading", "")
                            + "\x04" + r["intended_reading"] + "\x03",
                            "\x02" * (self.order - 1)
                            + r["intended_reading"] + "\x03"):
                    for i in range(self.order - 1, len(seq)):
                        ctx = seq[i - self.order + 1:i]
                        self.counts[ctx][seq[i]] += weight
                        self.context_totals[ctx] += weight
                        self.vocab.add(seq[i])
        self.vocab_size = len(self.vocab) + 1


# ---- candidate generation (parallel over parameter combos for tuning) ----
_LM = None
_ROWS = None


def _init(lm, rows):
    global _LM, _ROWS
    _LM, _ROWS = lm, rows


def _candidates(params):
    lm_w, cost_s, len_b = params
    corrector = Corrector(_LM, lm_weight=lm_w, cost_scale=cost_s,
                          length_bonus=len_b, beam_width=80)
    lists = [corrector.correct(r["left_context"], r["input_kana"],
                               top_k=TOP_POOL) for r in _ROWS]
    return params, lists


def ranks_with_margin(lists, rows, margin):
    ranks = []
    for cands, r in zip(lists, rows):
        adjusted = sorted(
            ((score + (margin if cand == r["input_kana"] else 0.0), cand)
             for cand, score in cands),
            key=lambda kv: -kv[0])
        names = [cand for _, cand in adjusted]
        ranks.append(names.index(r["intended_reading"]) + 1
                     if r["intended_reading"] in names else None)
    return ranks


def metrics(ranks):
    n = len(ranks)
    if n == 0:
        return {"n": 0, "r1": None, "r5": None, "r10": None, "mrr": None}
    return {"n": n,
            "r1": sum(1 for r in ranks if r == 1) / n,
            "r5": sum(1 for r in ranks if r and r <= 5) / n,
            "r10": sum(1 for r in ranks if r and r <= 10) / n,
            "mrr": sum(1 / r for r in ranks if r) / n}


def split_metrics(ranks, rows):
    err = [rk for r, rk in zip(rows, ranks) if not r["is_negative"]]
    neg = [rk for r, rk in zip(rows, ranks) if r["is_negative"]]
    out = {"overall": metrics(ranks), "errors_only": metrics(err),
           "negatives": metrics(neg)}
    out["overcorrection_rate"] = (1 - out["negatives"]["r1"]
                                  if neg else None)
    return out


def objective(m):
    return (0.5 * m["errors_only"]["r1"] + 0.5 * m["negatives"]["r1"]
            + 0.25 * m["overall"]["r5"])


def tune(lm, dev_sample, label, grid):
    with Pool(4, initializer=_init, initargs=(lm, dev_sample)) as pool:
        results = pool.map(_candidates, grid)
    table = []
    best = None
    for (lm_w, cost_s, len_b), lists in results:
        for margin in MARGINS:
            m = split_metrics(ranks_with_margin(lists, dev_sample, margin),
                              dev_sample)
            entry = {"lm_weight": lm_w, "cost_scale": cost_s,
                      "length_bonus": len_b, "margin": margin,
                      "objective": objective(m), "dev": m}
            table.append(entry)
            if best is None or entry["objective"] > best["objective"]:
                best = entry
    # margin trade-off curve at the best (lm_weight, cost_scale, length_bonus)
    best_lists = dict(results)[(best["lm_weight"], best["cost_scale"],
                                best["length_bonus"])]
    curve = []
    for margin in MARGINS:
        m = split_metrics(ranks_with_margin(best_lists, dev_sample, margin),
                          dev_sample)
        curve.append({"margin": margin,
                      "dev_error_r1": m["errors_only"]["r1"],
                      "dev_overcorrection_rate": m["overcorrection_rate"],
                      "dev_overall_r1": m["overall"]["r1"],
                      "objective": objective(m)})
    print(f"{label} best lm_w={best['lm_weight']} cost={best['cost_scale']} "
          f"len_b={best['length_bonus']} margin={best['margin']} "
          f"dev_err_r1={best['dev']['errors_only']['r1']:.3f} "
          f"dev_overcorr={best['dev']['overcorrection_rate']:.3f}",
          flush=True)
    params = {k: best[k] for k in
              ("lm_weight", "cost_scale", "length_bonus", "margin")}
    return params, best["dev"], curve, table


def evaluate(lm, params, rows, label):
    """One frozen-parameter evaluation; sequential for clean latency."""
    corrector = Corrector(lm, lm_weight=params["lm_weight"],
                          cost_scale=params["cost_scale"],
                          length_bonus=params["length_bonus"], beam_width=80)
    start = time.perf_counter()
    lists = [corrector.correct(r["left_context"], r["input_kana"],
                               top_k=TOP_POOL) for r in rows]
    elapsed = time.perf_counter() - start
    ranks = ranks_with_margin(lists, rows, params["margin"])
    out = split_metrics(ranks, rows)
    per_type = defaultdict(list)
    for r, rk in zip(rows, ranks):
        per_type[r["error_type"]].append(rk)
    out["by_error_type"] = {t: metrics(rs)
                            for t, rs in sorted(per_type.items())}
    out["latency_ms_per_item"] = elapsed / len(rows) * 1000
    out["ranks"] = ranks
    print(f"{label} overall_r1={out['overall']['r1']:.3f} "
          f"err_r1={out['errors_only']['r1']:.3f} "
          f"overcorr={out['overcorrection_rate']} "
          f"latency={out['latency_ms_per_item']:.1f}ms", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny subsets and grid, for wiring check only")
    args = ap.parse_args()

    bench = load_rows(ROOT / "data.jsonl")
    train_rows = load_rows(ROOT / "training" / "train.jsonl")
    dev_rows = load_rows(ROOT / "training" / "dev.jsonl")
    jwtd = load_rows(ROOT / "real_data" / "jwtd_slice.jsonl")
    ghtc = load_rows(ROOT / "real_data" / "ghtc_slice.jsonl")
    for r in jwtd + ghtc:
        r.setdefault("is_negative", False)

    # Flick-Error-Dataset Balance: temp download, deleted after parsing.
    tmp = Path("/tmp/flick_errors_balance.txt")
    urllib.request.urlretrieve(FLICK_URL, tmp)
    pairs = [line.rstrip("\n").split("\t")
             for line in tmp.read_text(encoding="utf-8").splitlines() if line]
    tmp.unlink()
    assert all(len(p) == 2 for p in pairs), "unexpected Flick format"

    def is_dev(word):
        return int(hashlib.md5(word.encode()).hexdigest(), 16) % 10 == 0

    flick_train_rows = [{"left_context": "", "left_reading": "",
                         "intended_reading": correct}
                        for correct, _ in pairs if not is_dev(correct)]
    print(f"flick pairs={len(pairs)} lm_train_rows={len(flick_train_rows)}",
          flush=True)

    conditions = {
        "a_ours": [(train_rows, 1.0)],
        "b_flick": [(flick_train_rows, 1.0)],
        "c_combined": [(train_rows, 1.0), (flick_train_rows, 1.0)],
        "d_combined_w03": [(train_rows, 1.0), (flick_train_rows, 0.3)],
        "e_combined_w3": [(train_rows, 1.0), (flick_train_rows, 3.0)],
    }

    # stratified dev sample (seed 7), tuning only
    rng = random.Random(7)
    dev_err = [r for r in dev_rows if not r["is_negative"]]
    dev_neg = [r for r in dev_rows if r["is_negative"]]
    n_dev = 60 if args.smoke else 800
    n_neg = round(n_dev * len(dev_neg) / len(dev_rows))
    dev_sample = (rng.sample(dev_err, n_dev - n_neg)
                  + rng.sample(dev_neg, n_neg))
    rng.shuffle(dev_sample)
    grid = GRID[:2] if args.smoke else GRID
    if args.smoke:
        bench, jwtd, ghtc = bench[:60], jwtd[:30], ghtc[:10]

    out = {"protocol": {
        "architecture": "training/corrector.py channel model + char trigram "
                        "LM, beam 80, candidate pool top-50",
        "tuning": "stratified sample of training/dev.jsonl only "
                  f"(n={len(dev_sample)}, seed 7); benchmark and real "
                  "slices evaluated once with frozen parameters",
        "tuning_grid": "lm_weight x cost_scale x length_bonus x margin",
        "margins": MARGINS,
        "objective": "0.5*error_r1 + 0.5*noerror_r1 + 0.25*overall_r5 "
                     "(dev)",
        "margin_definition": "bonus added to the candidate equal to the "
                             "observed input, applied to top-50 list",
        "ours_train_rows": len(train_rows),
        "flick_pairs_total": len(pairs),
        "flick_lm_train_rows": len(flick_train_rows),
        "flick_unique_correct_words": len({p[0] for p in pairs}),
        "real_slice_conversion": "left_context passed as surface (unknown "
                                 "to LM, so effectively context-free); "
                                 "right_context unused; rank of "
                                 "intended_reading for input_kana segment",
        "smoke": args.smoke,
    }, "conditions": {}}

    overlap = {(wrong, correct) for correct, wrong in pairs}
    keep = [i for i, r in enumerate(bench)
            if (r["input_kana"], r["intended_reading"]) not in overlap]

    for label, weighted in conditions.items():
        lm = WeightedCharLM()
        lm.train_weighted(weighted)
        params, dev_m, curve, _table = tune(lm, dev_sample, label, grid)
        bench_res = evaluate(lm, params, bench, f"{label} bench")
        bench_ranks = bench_res.pop("ranks")
        jwtd_res = evaluate(lm, params, jwtd, f"{label} jwtd")
        jwtd_res.pop("ranks")
        ghtc_res = evaluate(lm, params, ghtc, f"{label} ghtc")
        ghtc_ranks = ghtc_res.pop("ranks")
        ghtc_no_particle = metrics(
            [rk for r, rk in zip(ghtc, ghtc_ranks)
             if not r.get("is_particle_pair")])
        out["conditions"][label] = {
            "lm_training": [{"rows": len(rows), "weight": w}
                            for rows, w in weighted],
            "tuned_params": params,
            "dev_sample_metrics": dev_m,
            "dev_margin_curve": curve,
            "benchmark": bench_res,
            "bench_ranks": bench_ranks,
            "benchmark_excluding_flick_overlap": {
                "n": len(keep),
                **split_metrics([bench_ranks[i] for i in keep],
                                [bench[i] for i in keep])},
            "jwtd_slice": jwtd_res,
            "ghtc_slice": ghtc_res,
            "ghtc_slice_excluding_particle_pairs": ghtc_no_particle,
        }

    name = "results_smoke.json" if args.smoke else "results.json"
    (HERE / name).write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print("wrote", HERE / name, flush=True)


if __name__ == "__main__":
    main()
