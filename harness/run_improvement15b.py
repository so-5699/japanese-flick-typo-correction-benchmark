#!/usr/bin/env python3
"""Improvement 15b: additional-paper verification (paper_review3).

Runs AFTER improvement15 (step 2). Base configuration = the
condition selected in improvement15/results.json.
Candidates, cheap first:
  1. KSPC-like saved-operations metric + candidate-validity audit
     (Komachi 2011), computed on validation base and final outputs.
  2. Diagonal-adjacency + vertical-asymmetry channel costs
     (Yokoyama 2019 / Shida-Kobayashi 2014 3x3 mask): diagonal key
     same-direction and diagonal direction chars added; adjacent-tap
     cost vertical 1.8 < horizontal 2.2 (was uniform 2.0).
  3. Training-mixture reallocation to Yokoyama measured distribution:
     reranker training rows reweighted by error type (adjacent up,
     dakuten/small down), ratio capped to [0.25, 4].
  4. Input-interval gate: design memo only (gesture track), recorded
     in the report, not implemented (no interval in kana-only input).
Selection by 5-fold CV inside OOD calibration only; validation =
check; benchmark + real slices ONCE with the single selected
condition. Pareto criterion vs improvement15 final / imp14 64.8%.
Licences as before (publishable only). Raw data deleted at end.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = HERE / "raw_tmp_b"
for p in ("training", "combined", "improvement2", "improvement3",
          "improvement10", "improvement11", "improvement12",
          "improvement13", "improvement14", "improvement15"):
    sys.path.insert(0, str(ROOT / p))
sys.path.insert(0, str(ROOT))
from corrector import KEYS, KANA_INFO, load_rows, substitution_candidates  # noqa: E402
from run_improvement3 import FROZEN, metrics, lev  # noqa: E402
import run_improvement10 as imp10  # noqa: E402
import run_improvement11 as imp11  # noqa: E402
import run_improvement12 as p1  # noqa: E402
import run_improvement12_combos as combos  # noqa: E402
import run_improvement13 as imp13  # noqa: E402
import run_improvement14 as imp14  # noqa: E402
import run_improvement15 as imp15  # noqa: E402

imp10.RAW = RAW
imp11.RAW = RAW
imp14.RAW = RAW
imp15.RAW = RAW


# ---------- 2. diagonal adjacency + vertical asymmetry ----------
class DiagAsymCorrector(combos.PhoneticAdjCorrector):
    """Phonetic + adjacent-tap with geometry-aware costs.

    - Adjacent key (Manhattan 1) direction chars (observed centre):
      vertical neighbour cost 1.8, horizontal 2.2 (Yokoyama: vertical
      slips more frequent than horizontal).
    - Diagonal key (Chebyshev 1, Manhattan 2): same-direction char
      cost 2.6; if observed is centre, diagonal direction chars 2.8
      (Shida-Kobayashi 3x3 mask / Yokoyama other-key 12.9%).
    Other channel costs unchanged (v1 substitution table, phonetic
    tier 2.4)."""

    def __init__(self, lm, diag_cost=2.6, diag_tap_cost=2.8,
                 adj_vertical=1.8, adj_horizontal=2.2, **kwargs):
        kwargs.pop("adj_cost", None)
        super().__init__(lm, adj_cost=None, **kwargs)
        self.diag_cost = diag_cost
        self.diag_tap_cost = diag_tap_cost
        self.adj_vertical = adj_vertical
        self.adj_horizontal = adj_horizontal

    def _subs(self, ch):
        seen = dict(substitution_candidates(ch))
        info = KANA_INFO.get(ch)
        if info:
            for _key, (x, y, dirs) in KEYS.items():
                dx, dy = x - info["x"], y - info["y"]
                if dx == 0 and dy == 0:
                    continue
                manhattan = abs(dx) + abs(dy)
                if manhattan == 1 and info["direction"] == "center":
                    cost = self.adj_vertical if dx == 0 \
                        else self.adj_horizontal
                    for d, cand in dirs.items():
                        if d != "center" and (cand not in seen
                                              or cost < seen[cand]):
                            seen[cand] = cost
                elif manhattan == 2:  # diagonal
                    if info["direction"] in dirs:
                        cand = dirs[info["direction"]]
                        if cand not in seen or self.diag_cost < seen[cand]:
                            seen[cand] = self.diag_cost
                    if info["direction"] == "center":
                        for d, cand in dirs.items():
                            if d != "center" and (
                                    cand not in seen
                                    or self.diag_tap_cost < seen[cand]):
                                seen[cand] = self.diag_tap_cost
        for cand in combos.PHONETIC.get(ch, ()):
            if cand not in seen or self.phonetic_cost < seen[cand]:
                seen[cand] = self.phonetic_cost
        return list(seen.items())


_CORR = None


def _init_gen(lm, diag):
    global _CORR
    if diag:
        _CORR = DiagAsymCorrector(lm, phonetic_cost=2.4, **FROZEN)
    else:
        _CORR = combos.PhoneticAdjCorrector(
            lm, adj_cost=2.0, phonetic_cost=2.4, **FROZEN)


def _gen(row):
    return _CORR.correct(row["left_context"], row["input_kana"],
                         top_k=100)


def generate(lm, diag, rows, tag):
    RAW.mkdir(exist_ok=True)
    cache = RAW / f"lists_{tag}.json"
    if cache.exists():
        lists = json.loads(cache.read_text(encoding="utf-8"))
        if len(lists) == len(rows):
            return lists
    with Pool(4, initializer=_init_gen, initargs=(lm, diag)) as pool:
        lists = pool.map(_gen, rows, chunksize=8)
    lists = [[[c, s] for c, s in lst] for lst in lists]
    cache.write_text(json.dumps(lists, ensure_ascii=False),
                     encoding="utf-8")
    return lists


# ---------- 3. Yokoyama training-mixture reweighting ----------
def yokoyama_row_weights(rows, cap=(0.25, 4.0)):
    """Per-row weights so error-type mix matches Yokoyama full shares.
    Clean rows weight 1. Error weights normalised to mean 1."""
    target = imp14.yokoyama_weights(rows)["full"]
    counts = Counter(r["error_type"] for r in rows if not r["is_negative"])
    n_err = sum(counts.values())
    w = np.ones(len(rows))
    for i, r in enumerate(rows):
        if r["is_negative"]:
            continue
        empirical = counts[r["error_type"]] / n_err
        ratio = target.get(r["error_type"], 0.0) / empirical \
            if empirical else 1.0
        w[i] = min(max(ratio, cap[0]), cap[1])
    err_mask = np.array([not r["is_negative"] for r in rows])
    w[err_mask] /= w[err_mask].mean()
    return w


# ---------- 1. KSPC-like metric + candidate validity audit ----------
def kspc_audit(rows, lists, lm, dictionary, gold_lmpc_p5):
    """Komachi-style proxies (documented approximations).

    Manual-fix ops model: fixing an erroneous input by hand costs
    2 (cursor move + confirm) + 2 per edit (delete + retype).
    Assisted ops: 0 if identity already correct; 1 (select candidate)
    if top1 correct and changed; if top1 wrong and changed,
    1 + manual ops from output to gold; if unchanged and wrong,
    manual ops from input to gold.
    KSPC proxy = assisted ops / gold chars (lower better); also
    manual baseline and saved ops per row / per error row.
    Candidate validity: a candidate is 'implausible' if it is not in
    the dictionary AND its LM per-char score is below the 5th
    percentile of intended readings on calibration."""
    out = imp13.outputs_of(rows, lists)
    manual_total = assisted_total = gold_chars = 0
    saved_err, n_err = 0.0, 0
    for r, o in zip(rows, out):
        gold, inp = r["intended_reading"], r["input_kana"]
        gold_chars += len(gold)
        manual = 0 if inp == gold else 2 + 2 * lev(inp, gold)
        if o == gold:
            assisted = 0 if o == inp else 1
        elif o == inp:
            assisted = manual
        else:
            assisted = 1 + 2 + 2 * lev(o, gold)
        manual_total += manual
        assisted_total += assisted
        if not r["is_negative"]:
            saved_err += manual - assisted
            n_err += 1

    def implausible(cand, left):
        if cand in dictionary:
            return False
        return lm.score(left, cand) / max(1, len(cand)) < gold_lmpc_p5

    audit = {}
    for k in (1, 5, 10):
        n_cand = n_bad = n_rows_bad = 0
        for r, cands in zip(rows, lists):
            left = r.get("left_reading") or \
                lm.left_reading.get(r["left_context"], "")
            bad = [implausible(c, left) for c, *_ in cands[:k]]
            n_cand += len(bad)
            n_bad += sum(bad)
            n_rows_bad += 1 if any(bad) else 0
        audit[f"top{k}"] = {
            "implausible_candidate_share": n_bad / n_cand if n_cand else None,
            "rows_with_implausible_share": n_rows_bad / len(rows)}
    return {
        "kspc_proxy_assisted_ops_per_gold_char":
            assisted_total / gold_chars,
        "kspc_proxy_manual_ops_per_gold_char": manual_total / gold_chars,
        "saved_ops_per_row": (manual_total - assisted_total) / len(rows),
        "saved_ops_per_error_row": saved_err / n_err if n_err else None,
        "gold_lmpc_p5_threshold": gold_lmpc_p5,
        "candidate_validity_audit": audit,
        "ops_model": "manual=0 if correct else 2+2*lev(input,gold); "
                     "assisted=0 identity-correct, 1 select-correct, "
                     "1+2+2*lev(output,gold) wrong-change, manual if "
                     "unchanged-wrong (proxy, not measured keystrokes)",
    }


CONDITIONS = {
    # name: (diag_asym_generation, yokoyama_reweight)
    "base15": (False, False),
    "diag_asym": (True, False),
    "yoko_reweight": (False, True),
    "diag_asym_yoko": (True, True),
}


def main():
    t_start = time.time()
    prev = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    base_cond_name = prev["selected"]
    agree, subset, clean_w = imp15.CONDITIONS[base_cond_name]
    print(f"improvement15 selected: {base_cond_name} "
          f"(agree={agree} subset={subset} clean_w={clean_w})",
          flush=True)

    train = load_rows(ROOT / "training" / "train.jsonl")
    bench = load_rows(ROOT / "data.jsonl")
    jwtd = load_rows(ROOT / "real_data" / "jwtd_slice.jsonl")
    ghtc = load_rows(ROOT / "real_data" / "ghtc_slice.jsonl")
    for r in jwtd + ghtc:
        r.setdefault("is_negative", False)
    ood = load_rows(ROOT / "improvement3" / "ood_phrase_validation.jsonl")
    calib = [r for r in ood if r["split"] == "calibration"]
    valid = [r for r in ood if r["split"] == "validation"]

    data, dictionary, freq, data_stats = imp14.load_data(train, bench, ood)
    lm = imp14.build_lm(data, True, calib, valid)
    gold_lmpc = [lm.score(r.get("left_reading", ""),
                          r["intended_reading"])
                 / max(1, len(r["intended_reading"])) for r in calib]
    gold_p5 = float(np.percentile(gold_lmpc, 5))

    results = {
        "protocol": {
            "base": f"improvement15 selected condition {base_cond_name}",
            "conditions": {k: {"diag_asym": v[0], "yoko_reweight": v[1]}
                           for k, v in CONDITIONS.items()},
            "selection": "5-fold CV inside OOD calibration; validation "
                         "check; benchmark+real slices ONCE with "
                         "selected; Pareto vs improvement15 final",
            "kspc_audit": "Komachi-style proxies, see kspc_audit()",
            "input_interval_gate_memo": "Shida-Kobayashi 2014: users "
                "with long input intervals (>=800ms continuous flick / "
                ">=1500ms context) needed almost no correction and "
                "only suffered miscorrection stress. Kana-only "
                "corrector cannot observe intervals; integration-side "
                "requirement: weaken/disable correction for slow "
                "input, expose interval as optional gesture-track "
                "feature. Design memo only, not implemented here.",
            "licences": "as improvement10/11/12/14/15 (publishable only)",
        },
        "data_rows": data_stats, "conditions": {}}
    out_path = HERE / "results_b.json"

    def save():
        out_path.write_text(json.dumps(results, ensure_ascii=False,
                                       indent=2), encoding="utf-8")

    fold_of = np.array([int(hashlib.md5(r["id"].encode()).hexdigest(),
                            16) % 5 for r in calib])
    yoko_w = yokoyama_row_weights(calib)
    print("yokoyama weights by type:",
          {t: round(float(np.mean([yoko_w[i] for i, r in enumerate(calib)
                                   if r["error_type"] == t])), 2)
           for t in sorted({r["error_type"] for r in calib})},
          flush=True)

    # candidate lists per generation variant
    lists_by_diag = {}
    for diag in (False, True):
        tag = "diag" if diag else "base"
        lists_by_diag[diag] = (
            generate(lm, diag, calib, f"{tag}_calib"),
            generate(lm, diag, valid, f"{tag}_valid"))
    vocab = imp14.build_pair_vocab(calib, lists_by_diag[False][0])
    print(f"pair vocab {len(vocab)}", flush=True)

    stores = {}
    for name, (diag, yoko) in CONDITIONS.items():
        lists_cal, lists_valid = lists_by_diag[diag]
        if subset:
            cal_lists = [imp15.expand_subsets(r, c)
                         for r, c in zip(calib, lists_cal)]
            valid_lists = [imp15.expand_subsets(r, c)
                           for r, c in zip(valid, lists_valid)]
        else:
            cal_lists, valid_lists = lists_cal, lists_valid
        feat = imp15.Featurizer15(lm, dictionary, freq, vocab,
                                  agree=agree, subset=subset)
        t0 = time.time()
        store_cal = imp15.Store15(feat, calib, cal_lists)
        store_valid = imp15.Store15(feat, valid, valid_lists)
        stores[name] = (store_cal, store_valid, feat, cal_lists,
                        valid_lists)
        print(f"{name} features {time.time()-t0:.0f}s", flush=True)

        weights = np.where([r["is_negative"] for r in calib],
                           clean_w, 1.0)
        if yoko:
            weights = weights * yoko_w
        use_w = weights if (clean_w != 1.0 or yoko) else None
        fold_objs, fold_err, fold_clean, fold_rec = [], [], [], []
        for fold in range(5):
            tr = [i for i in range(len(calib)) if fold_of[i] != fold]
            te = [i for i in range(len(calib)) if fold_of[i] == fold]
            rr = imp15.WeightedReranker("full_pair", 1.0).fit(
                store_cal, tr, len(vocab), row_weights=use_w)
            te_lists, _ = rr.rerank(store_cal, te, cal_lists)
            m = metrics([calib[i] for i in te], te_lists)
            fold_objs.append(imp15.objective(m))
            fold_err.append(m["error_r1"])
            fold_clean.append(m["clean_false_correction"])
            fold_rec.append(m["error_recall50"])
        cond = {
            "cv": {"objective_mean": float(np.mean(fold_objs)),
                   "objective_folds": fold_objs,
                   "error_r1_mean": float(np.mean(fold_err)),
                   "clean_false_mean": float(np.mean(fold_clean)),
                   "recall50_mean": float(np.mean(fold_rec))},
            "cv_objective": float(np.mean(fold_objs)),
            "pool_recall50_calib": float(np.mean([
                any(e[0] == r["intended_reading"] for e in c[:50])
                for r, c in zip(calib, cal_lists)
                if not r["is_negative"]])),
        }
        rr = imp15.WeightedReranker("full_pair", 1.0).fit(
            store_cal, list(range(len(calib))), len(vocab),
            row_weights=use_w)
        valid_new, _ = rr.rerank(store_valid, list(range(len(valid))),
                                 valid_lists)
        cond["reranked_validation"] = imp15.summarise(valid, valid_new)
        cond["yokoyama_validation"] = imp14.yokoyama_eval(valid, valid_new)
        print(f"{name}: CV obj={cond['cv_objective']:.4f} "
              f"errR1={np.mean(fold_err):.3f} "
              f"cleanFalse={np.mean(fold_clean):.3f} "
              f"R50={np.mean(fold_rec):.3f}; valid "
              f"errR1={cond['reranked_validation']['error_r1']:.3f} "
              f"cleanFalse="
              f"{cond['reranked_validation']['clean_false_correction']:.3f}",
              flush=True)
        results["conditions"][name] = cond
        save()
        if name == "base15":
            results["kspc_audit_validation_base"] = kspc_audit(
                valid, valid_new, lm, dictionary, gold_p5)
            save()

    selected = max(results["conditions"],
                   key=lambda k: results["conditions"][k]["cv_objective"])
    results["selected"] = selected
    print(f"selected: {selected}", flush=True)
    save()

    diag, yoko = CONDITIONS[selected]
    store_cal, _sv, feat, cal_lists, _vl = stores[selected]
    weights = np.where([r["is_negative"] for r in calib], clean_w, 1.0)
    if yoko:
        weights = weights * yoko_w
    rr = imp15.WeightedReranker("full_pair", 1.0).fit(
        store_cal, list(range(len(calib))), len(vocab),
        row_weights=weights if (clean_w != 1.0 or yoko) else None)

    # latency single thread, selected config
    subset_rows = calib[:300]
    corr = DiagAsymCorrector(lm, phonetic_cost=2.4, **FROZEN) if diag \
        else combos.PhoneticAdjCorrector(
            lm, adj_cost=2.0, phonetic_cost=2.4, **FROZEN)
    t0 = time.perf_counter()
    sub_lists = [corr.correct(r["left_context"], r["input_kana"],
                              top_k=100) for r in subset_rows]
    gen_ms = (time.perf_counter() - t0) / len(subset_rows) * 1000
    sub_lists = [[[c, s] for c, s in lst] for lst in sub_lists]
    t0 = time.perf_counter()
    if subset:
        sub_lists = [imp15.expand_subsets(r, c)
                     for r, c in zip(subset_rows, sub_lists)]
    expand_ms = (time.perf_counter() - t0) / len(subset_rows) * 1000

    class _S:
        pass
    t0 = time.perf_counter()
    sub_store = _S()
    out_feat = [feat.row_features(r, c)
                for r, c in zip(subset_rows, sub_lists)]
    sub_store.Xs = [o[0] for o in out_feat]
    sub_store.pairs = [o[1] for o in out_feat]
    sub_store.gold = [0] * len(subset_rows)
    feat_ms = (time.perf_counter() - t0) / len(subset_rows) * 1000
    t0 = time.perf_counter()
    rr.rerank(sub_store, list(range(len(subset_rows))), sub_lists)
    rerank_ms = (time.perf_counter() - t0) / len(subset_rows) * 1000
    results["latency_ms_per_item_single_thread"] = {
        "candidate_generation": gen_ms, "subset_expansion": expand_ms,
        "feature_extraction": feat_ms, "reranker_scoring": rerank_ms,
        "total": gen_ms + expand_ms + feat_ms + rerank_ms}
    print(f"latency gen={gen_ms:.1f} expand={expand_ms:.1f} "
          f"feat={feat_ms:.1f} rerank={rerank_ms:.1f} ms/item",
          flush=True)

    bench_lists = generate(lm, diag, bench, f"{selected}_bench")
    if subset:
        bench_lists = [imp15.expand_subsets(r, c)
                       for r, c in zip(bench, bench_lists)]
    store_bench = imp15.Store15(feat, bench, bench_lists)
    bench_new, _ = rr.rerank(store_bench, list(range(len(bench))),
                             bench_lists)
    bench_final = imp15.summarise(bench, bench_new)
    per_type = {}
    for t in sorted({r["error_type"] for r in bench
                     if not r["is_negative"]}):
        idx = [i for i, r in enumerate(bench) if r["error_type"] == t]
        rows_t = [bench[i] for i in idx]
        per_type[t] = {
            "n": len(rows_t),
            "final_r1": metrics(rows_t,
                                [bench_new[i] for i in idx])["error_r1"],
            "recall50_final": metrics(
                rows_t, [bench_new[i] for i in idx])["error_recall50"]}
    out_final = imp13.outputs_of(bench, bench_new)
    results["benchmark_final"] = {
        "condition": selected, "final": bench_final,
        "per_type": per_type,
        "yokoyama_final": imp14.yokoyama_eval(bench, bench_new),
        "bootstrap_vs_imp14": imp15.bootstrap(bench, out_final),
        "gold_absent": imp13.gold_absent_slice(bench, bench_new),
        "kspc_audit": kspc_audit(bench, bench_new, lm, dictionary,
                                 gold_p5),
        "sweep": imp15.error_rate_sweep(bench, bench_new),
        "slices": imp15.slice_eval(bench, bench_new),
    }
    print(f"benchmark final overall={bench_final['overall_r1']:.3f} "
          f"err={bench_final['error_r1']:.3f} "
          f"cleanFalse={bench_final['clean_false_correction']:.3f} "
          f"prec={bench_final['correction_precision']:.3f} "
          f"R50={bench_final['error_recall50']:.3f} "
          f"boot={results['benchmark_final']['bootstrap_vs_imp14']}",
          flush=True)

    real = {}
    for label, rows in (("jwtd", jwtd), ("ghtc", ghtc)):
        rl = generate(lm, diag, rows, f"{selected}_{label}")
        if subset:
            rl = [imp15.expand_subsets(r, c) for r, c in zip(rows, rl)]
        store_rl = imp15.Store15(feat, rows, rl)
        new_rl, _ = rr.rerank(store_rl, list(range(len(rows))), rl)
        real[label] = {"final": imp15.summarise(rows, new_rl)}
        print(f"{label}: final R1={real[label]['final']['error_r1']:.3f} "
              f"R50={real[label]['final']['error_recall50']:.3f}",
              flush=True)
    results["real_slices"] = real
    results["elapsed_sec"] = time.time() - t_start
    save()
    if RAW.exists():
        shutil.rmtree(RAW)
        print("deleted raw_tmp_b", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
