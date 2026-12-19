#!/usr/bin/env python3
"""Improvement 14: adjacent-tap tier + discriminative reranker.

Conditions (selection by 5-fold CV inside OOD calibration only):
  A adj_base10      : improvement10 LM + adjacent-tap tier (cost 2.0)
                      pool, reranker full_pair (improvement13 recipe)
  B adj_phon_pub    : A + publishable data (zenz llm-jp w0.6 +
                      mitsume-extra w0.3 + tech w0.3) + phonetic tier
                      (cost 2.4), reranker full_pair
  C adj_phon_pub_x  : B + extra reranker features (Ouyang margin /
                      valid-word penalty interactions + EDMSpell-style
                      original-vs-candidate naturalness features)
  D adj_base10_x    : A + extra features
Reranker L2 in {0.1, 1, 10} per condition, CV objective as before
(0.5*error_r1 + 0.5*clean_r1 + 0.25*recall50). Validation = check.
Benchmark + real slices ONCE with the single selected condition.
Yokoyama et al. (2019) measured error-mix weighting is reported for
calibration/validation/benchmark (strict renormalised + full-coverage
variant; see yokoyama_weights).
Licences as improvement10/11/12. Raw data / caches deleted at end.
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
RAW = HERE / "raw_tmp"
for p in ("training", "combined", "improvement2", "improvement3",
          "improvement10", "improvement11", "improvement12",
          "improvement13"):
    sys.path.insert(0, str(ROOT / p))
sys.path.insert(0, str(ROOT))
from corrector import load_rows  # noqa: E402
from run_combined import WeightedCharLM  # noqa: E402
from run_improvement3 import FROZEN, metrics  # noqa: E402
import run_improvement10 as imp10  # noqa: E402
import run_improvement11 as imp11  # noqa: E402
import run_improvement12 as p1  # noqa: E402
import run_improvement12_combos as combos  # noqa: E402
import run_improvement13 as imp13  # noqa: E402

imp10.RAW = RAW
imp11.RAW = RAW
RNG = np.random.default_rng(20261217)
ADJ = {"adj_cost": 2.0}
ADJ_PHON = {"adj_cost": 2.0, "phonetic_cost": 2.4}


# ---------- data (publishable subset of improvement12 combos) ----------
def load_data(train, bench, ood):
    exclude = {r["intended_reading"] for r in ood} | \
        {r["intended_reading"] for r in bench}
    tatoeba, _ts, tatoeba_norm = imp10.load_tatoeba_full(exclude)
    tatoeba_keys = {(r["left_reading"], r["intended_reading"])
                    for r in tatoeba}
    mitsume, _ = imp10.load_mitsume_big(train, bench)
    balance, _ = imp10.flick_rows(
        imp10.fetch("flick_balance.txt", imp10.FLICK_URL))
    hp, _ = imp10.flick_rows(
        imp10.fetch("flick_hp.txt", imp10.FLICK_HP_URL))
    existing = set(tatoeba_keys)
    existing |= {(r.get("left_reading", ""), r["intended_reading"])
                 for r in train}
    existing |= {("", r["intended_reading"]) for r in mitsume}
    existing |= {("", r["intended_reading"]) for r in hp}
    snow, snow_nonov, _hn, _ = imp10.load_snow(
        exclude, tatoeba_keys, tatoeba_norm, existing)
    cv_keys = existing | {(r["left_reading"], r["intended_reading"])
                          for r in snow_nonov}
    cv, _ = imp10.load_common_voice(exclude, cv_keys)
    zenz, _ = imp11.load_zenz(exclude, existing)
    mextra, _ = imp11.load_mitsume_extra(
        train, bench, {r["intended_reading"] for r in mitsume},
        exclude, existing)
    tech, _ = imp11.load_tech(exclude, existing)
    data = {"train": train, "hp": hp, "tatoeba": tatoeba,
            "mitsume": mitsume, "snow": snow, "cv": cv, "zenz": zenz,
            "mextra": mextra, "tech": tech}
    dictionary = {r["intended_reading"] for r in train} | \
        {r["intended_reading"] for r in balance} | \
        {r["intended_reading"] for r in mitsume} | \
        {r["intended_reading"] for r in hp}
    freq = Counter(r["intended_reading"] for r in train)
    freq.update(r["intended_reading"] for r in mitsume)
    freq.update(r["intended_reading"] for r in hp)
    return data, dictionary, freq, {k: len(v) for k, v in data.items()}


def build_lm(data, pub, calib, valid):
    parts = [(data["train"], 1.0), (data["hp"], 0.3),
             (data["tatoeba"], 0.6), (data["mitsume"], 0.3),
             (data["snow"], 0.6), (data["cv"], 1.5)]
    if pub:
        parts += [(data["zenz"], 0.6), (data["mextra"], 0.3),
                  (data["tech"], 0.3)]
    lm = WeightedCharLM()
    lm.train_weighted(parts)
    for r in calib + valid:
        lm.left_reading[r["left_context"]] = r["left_reading"]
    return lm


# ---------- candidate generation ----------
_CORR = None


def _init_gen(lm, kwargs):
    global _CORR
    if "mismatch_cost" in kwargs:
        cls = combos.MismatchCorrector
    elif "phonetic_cost" in kwargs:
        cls = combos.PhoneticAdjCorrector
    else:
        cls = p1.AdjTapCorrector
    _CORR = cls(lm, **FROZEN, **kwargs)


def _gen(row):
    return _CORR.correct(row["left_context"], row["input_kana"],
                         top_k=100)


def generate(lm, kwargs, rows, tag):
    RAW.mkdir(exist_ok=True)
    cache = RAW / f"lists_{tag}.json"
    if cache.exists():
        lists = json.loads(cache.read_text(encoding="utf-8"))
        if len(lists) == len(rows):
            return lists
    with Pool(4, initializer=_init_gen, initargs=(lm, kwargs)) as pool:
        lists = pool.map(_gen, rows, chunksize=8)
    lists = [[[c, s] for c, s in lst] for lst in lists]
    cache.write_text(json.dumps(lists, ensure_ascii=False),
                     encoding="utf-8")
    return lists


# ---------- features (parallel, single alignment per candidate) ----------
_FEAT = None


class FeaturizerX(imp13.Featurizer):
    """imp13 dense features + optional Ouyang/EDMSpell extra block."""

    def __init__(self, lm, dictionary, freq, pair_vocab, extra=False):
        super().__init__(lm, dictionary, freq, pair_vocab)
        self.extra = extra

    def row_features(self, row, cands):
        inp = row["input_kana"]
        left = self.left_reading(row)
        top1_score = cands[0][1]
        orig_score = next((s for c, s in cands if c == inp),
                          cands[-1][1] - 5.0)
        lm_orig = self.lm.score(left, inp)
        lm_orig_pc = lm_orig / max(1, len(inp))
        orig_in_dict = 1.0 if inp in self.dictionary else 0.0
        orig_logfreq = math.log1p(self.freq.get(inp, 0))
        X, pair_idx = [], []
        for rank, (cand, score) in enumerate(cands, 1):
            ops = imp13.align_ops(inp, cand)
            oc = Counter()
            prev = ""
            for op in ops:
                if op[0] == "sub":
                    oc[imp13.sub_type(op[1], op[2])] += 1
                elif op[0] == "ins":
                    ch = op[1]
                    oc["ins_sokuon" if ch == "っ" else
                       "ins_n" if ch == "ん" else
                       "ins_long" if ch == "ー" else
                       "ins_small" if ch in "ゃゅょぁぃぅぇぉ" else
                       "ins_other"] += 1
                else:
                    oc["del_double" if prev == op[1]
                       else "del_other"] += 1
                prev = op[-1]
            lm_s = self.lm.score(left, cand)
            lm_pc = lm_s / max(1, len(cand))
            ident = 1.0 if cand == inp else 0.0
            in_dict = 1.0 if cand in self.dictionary else 0.0
            logfreq = math.log1p(self.freq.get(cand, 0))
            f = [score, score - orig_score, score - top1_score,
                 math.log(rank), lm_pc,
                 (lm_s - lm_orig) / max(1, len(inp)), ident,
                 imp13.lev(inp, cand), len(cand) - len(inp), len(cand),
                 in_dict, logfreq] + \
                [float(oc.get(t, 0)) for t in imp13.OP_TYPES]
            if self.extra:
                # Ouyang: margin vs identity interacted with original
                # validity (dictionary / frequency / naturalness);
                # valid-word penalty for non-identity candidates.
                # EDMSpell-style: original vs candidate naturalness
                # (LM per char + dictionary/frequency detector proxy),
                # both-natural (min) and signed difference.
                f += [
                    ident * orig_in_dict,
                    ident * orig_logfreq,
                    ident * lm_orig_pc,
                    (1 - ident) * orig_in_dict,
                    (1 - ident) * orig_logfreq,
                    (score - orig_score) * orig_in_dict,
                    (score - orig_score) * lm_orig_pc,
                    min(lm_pc, lm_orig_pc),
                    abs(lm_pc - lm_orig_pc),
                    in_dict * orig_in_dict,
                    logfreq - orig_logfreq,
                    (1 - ident) * in_dict,
                    ident * in_dict,
                ]
            X.append(f)
            pair_idx.append([self.pair_vocab[op] for op in ops
                             if op in self.pair_vocab])
        return np.array(X), pair_idx


EXTRA_NAMES = ["ident_x_orig_dict", "ident_x_orig_logfreq",
               "ident_x_orig_lmpc", "nonident_x_orig_dict",
               "nonident_x_orig_logfreq", "delta_x_orig_dict",
               "delta_x_orig_lmpc", "both_natural_min_lmpc",
               "abs_lmpc_diff", "both_in_dict", "logfreq_diff",
               "nonident_in_dict", "ident_in_dict"]


def _init_feat(feat):
    global _FEAT
    _FEAT = feat


def _feat_one(args):
    row, cands = args
    return _FEAT.row_features(row, cands)


class Store:
    def __init__(self, feat, rows, lists):
        with Pool(4, initializer=_init_feat, initargs=(feat,)) as pool:
            out = pool.map(_feat_one, list(zip(rows, lists)),
                           chunksize=16)
        self.Xs = [o[0] for o in out]
        self.pairs = [o[1] for o in out]
        self.gold = [next((i for i, (c, _s) in enumerate(cands)
                           if c == r["intended_reading"]), -1)
                     for r, cands in zip(rows, lists)]


def _pair_counts(args):
    row, cands = args
    counts = Counter()
    for cand, _s in cands[:50]:
        for op in imp13.align_ops(row["input_kana"], cand):
            counts[op] += 1
    return counts


def build_pair_vocab(rows, lists, min_count=20):
    with Pool(4) as pool:
        parts = pool.map(_pair_counts, list(zip(rows, lists)),
                         chunksize=16)
    counts = Counter()
    for c in parts:
        counts.update(c)
    return {op: i for i, (op, c) in enumerate(
        sorted(counts.items(), key=lambda kv: -kv[1]))
        if c >= min_count}


# ---------- Yokoyama et al. (2019) scenario weighting ----------
# Measured error mix (share of all input errors): adjacent key
# (up/down/left/right) ~40.4, other key incl. diagonal 12.9,
# flick direction 21.2, transposition 3.7, dakuten/small 3.7,
# misreading (task-specific) 4.5, unknown 13.6.
YOKO_GROUPS = {
    "adjacent": (["adjacent_key_same_direction", "adjacent_key_tap"],
                 40.4),
    "direction": (["same_key_direction", "direction_to_center"], 21.2),
    "transposition": (["transposition"], 3.7),
    "modifier": (["modifier_omission_dakuten",
                  "modifier_omission_small", "modifier_extra"], 3.7),
}
YOKO_OTHER_TYPES = ["deletion", "deletion_sokuon", "insertion_double",
                    "two_errors"]


def yokoyama_weights(rows):
    """Per-error-type weights (sum=1 over error rows), two variants.

    strict: renormalise over represented groups only (69.0 of 100);
    other bench types get weight 0.
    full: other-key 12.9 added to adjacent group (diagonal approx.),
    misreading+unknown 18.1 spread over remaining bench types in
    proportion to their counts in `rows`. Within a group, split in
    proportion to counts in `rows`. Assumptions documented."""
    counts = Counter(r["error_type"] for r in rows
                     if not r["is_negative"])
    strict, full = {}, {}
    for _g, (types, share) in YOKO_GROUPS.items():
        tot = sum(counts.get(t, 0) for t in types) or 1
        for t in types:
            strict[t] = share / 69.0 * counts.get(t, 0) / tot
            full_share = share + (12.9 if _g == "adjacent" else 0.0)
            full[t] = full_share / 100.0 * counts.get(t, 0) / tot
    tot_other = sum(counts.get(t, 0) for t in YOKO_OTHER_TYPES) or 1
    for t in YOKO_OTHER_TYPES:
        strict[t] = 0.0
        full[t] = 18.1 / 100.0 * counts.get(t, 0) / tot_other
    return {"strict": strict, "full": full}


def yokoyama_eval(rows, lists):
    """Weighted error R@1 + combined overall at bench clean share and
    at Yokoyama EPC 10.5% error rate."""
    w = yokoyama_weights(rows)
    per_type = {}
    for t in sorted({r["error_type"] for r in rows
                     if not r["is_negative"]}):
        idx = [i for i, r in enumerate(rows) if r["error_type"] == t]
        per_type[t] = metrics([rows[i] for i in idx],
                              [lists[i] for i in idx])["error_r1"]
    clean = [i for i, r in enumerate(rows) if r["is_negative"]]
    clean_r1 = metrics([rows[i] for i in clean],
                       [lists[i] for i in clean])["clean_r1"] \
        if clean else None
    out = {"per_type_error_r1": per_type, "clean_r1": clean_r1,
           "weights": w}
    n_err = sum(1 for r in rows if not r["is_negative"])
    clean_share = len(clean) / len(rows)
    for variant in ("strict", "full"):
        err_w = sum(w[variant].get(t, 0.0) * per_type.get(t, 0.0)
                    for t in per_type)
        out[variant] = {
            "error_r1_weighted": err_w,
            "overall_at_split_clean_share":
                clean_share * clean_r1 + (1 - clean_share) * err_w,
            "overall_at_epc10p5":
                0.895 * clean_r1 + 0.105 * err_w,
        }
    out["n_error"] = n_err
    return out


def objective(m):
    return 0.5 * m["error_r1"] + 0.5 * m["clean_r1"] \
        + 0.25 * m["error_recall50"]


def summarise(rows, lists):
    m = metrics(rows, lists)
    return {**m, **imp13.extra_metrics(rows, lists),
            "objective": objective(m)}


def bootstrap(rows, out, ref_overall=0.6096372495939361, n_boot=4000):
    gold = np.array([r["intended_reading"] for r in rows])
    a = np.array([o == g for o, g in zip(out, gold)], dtype=float)
    err = np.array([not r["is_negative"] for r in rows])
    clean = ~err
    idx = RNG.integers(0, len(rows), size=(n_boot, len(rows)))
    means = a[idx].mean(1)
    # stratified error/clean bootstrap for Pareto check vs imp13
    ei = np.where(err)[0]
    ci = np.where(clean)[0]
    e_idx = ei[RNG.integers(0, len(ei), size=(n_boot, len(ei)))]
    c_idx = ci[RNG.integers(0, len(ci), size=(n_boot, len(ci)))]
    e_means = a[e_idx].mean(1)
    c_false = 1.0 - a[c_idx].mean(1)
    return {
        "overall_r1": float(a.mean()),
        "ci95": [float(np.percentile(means, 2.5)),
                 float(np.percentile(means, 97.5))],
        "p_gt_imp13_61p0": float((means > ref_overall).mean()),
        "error_r1": float(a[err].mean()),
        "error_r1_ci95": [float(np.percentile(e_means, 2.5)),
                          float(np.percentile(e_means, 97.5))],
        "p_error_gt_imp13_53p3": float((e_means > 0.5333333).mean()),
        "clean_false": float(1 - a[clean].mean()),
        "clean_false_ci95": [float(np.percentile(c_false, 2.5)),
                             float(np.percentile(c_false, 97.5))],
        "p_clean_false_le_imp13_2p2":
            float((c_false <= 0.0220820).mean()),
    }


CONDITIONS = {
    # name: (pub_data, gen_kwargs, extra_features)
    "A_adj_base10": (False, ADJ, False),
    "D_adj_base10_x": (False, ADJ, True),
    "B_adj_phon_pub": (True, ADJ_PHON, False),
    "C_adj_phon_pub_x": (True, ADJ_PHON, True),
}


def main():
    t_start = time.time()
    train = load_rows(ROOT / "training" / "train.jsonl")
    bench = load_rows(ROOT / "data.jsonl")
    jwtd = load_rows(ROOT / "real_data" / "jwtd_slice.jsonl")
    ghtc = load_rows(ROOT / "real_data" / "ghtc_slice.jsonl")
    for r in jwtd + ghtc:
        r.setdefault("is_negative", False)
    ood = load_rows(ROOT / "improvement3" / "ood_phrase_validation.jsonl")
    calib = [r for r in ood if r["split"] == "calibration"]
    valid = [r for r in ood if r["split"] == "validation"]
    print(f"calib {len(calib)} valid {len(valid)} bench {len(bench)}",
          flush=True)

    data, dictionary, freq, data_stats = load_data(train, bench, ood)
    print("data rows", data_stats, flush=True)
    results = {
        "protocol": {
            "conditions": {k: {"pub_data": v[0], "gen_kwargs": v[1],
                               "extra_features": v[2]}
                           for k, v in CONDITIONS.items()},
            "selection": "5-fold CV inside OOD calibration, reranker "
                         "full_pair L2 in {0.1,1,10}, objective "
                         "0.5*error_r1+0.5*clean_r1+0.25*recall50; "
                         "validation check; benchmark+real slices "
                         "ONCE with selected condition",
            "yokoyama": "Yokoyama et al. 2019 measured mix; strict = "
                        "renormalised over represented groups (69.0), "
                        "full = other-key 12.9 to adjacent, "
                        "misreading+unknown 18.1 spread over other "
                        "bench types by count; within-group split by "
                        "count. EPC overall uses 10.5% error rate.",
            "licences": "as improvement10/11/12 (publishable only)",
        },
        "data_rows": data_stats, "conditions": {}}
    out_path = HERE / "results.json"

    def save():
        out_path.write_text(json.dumps(results, ensure_ascii=False,
                                       indent=2), encoding="utf-8")

    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        if prev.get("conditions"):
            results["conditions"] = prev["conditions"]
            print("resuming conditions:", list(results["conditions"]),
                  flush=True)

    fold_of = np.array([int(hashlib.md5(r["id"].encode()).hexdigest(),
                            16) % 5 for r in calib])
    lms, stores, lists_by_cond, vocabs = {}, {}, {}, {}

    for name, (pub, gen_kwargs, extra) in CONDITIONS.items():
        if name in results["conditions"] and \
                results["conditions"][name].get("cv"):
            print(f"skip done {name}", flush=True)
            continue
        lm_key = "pub" if pub else "base10"
        if lm_key not in lms:
            lms[lm_key] = build_lm(data, pub, calib, valid)
        lm = lms[lm_key]
        lists_cal = generate(lm, gen_kwargs, calib, f"{name}_calib")
        lists_valid = generate(lm, gen_kwargs, valid, f"{name}_valid")
        lists_by_cond[name] = (lists_cal, lists_valid)
        base_cal = summarise(calib, lists_cal)
        base_valid = summarise(valid, lists_valid)
        print(f"{name} base calib errR1={base_cal['error_r1']:.3f} "
              f"cleanFalse={base_cal['clean_false_correction']:.3f} "
              f"R50={base_cal['error_recall50']:.3f} "
              f"obj={base_cal['objective']:.4f}; valid "
              f"errR1={base_valid['error_r1']:.3f} "
              f"cleanFalse={base_valid['clean_false_correction']:.3f}",
              flush=True)
        vocab = build_pair_vocab(calib, lists_cal)
        vocabs[name] = vocab
        feat = FeaturizerX(lm, dictionary, freq, vocab, extra=extra)
        t0 = time.time()
        store_cal = Store(feat, calib, lists_cal)
        store_valid = Store(feat, valid, lists_valid)
        stores[name] = (store_cal, store_valid, feat)
        print(f"{name} pair vocab {len(vocab)}, features "
              f"{time.time()-t0:.0f}s", flush=True)

        cond = {"base_calibration": base_cal,
                "base_validation": base_valid, "cv": {}}
        for l2 in (0.1, 1.0, 10.0):
            fold_objs, fold_err, fold_clean = [], [], []
            for fold in range(5):
                tr = [i for i in range(len(calib)) if fold_of[i] != fold]
                te = [i for i in range(len(calib)) if fold_of[i] == fold]
                rr = imp13.Reranker("full_pair", l2).fit(
                    store_cal, tr, len(vocab))
                te_lists, _ = rr.rerank(store_cal, te, lists_cal)
                m = metrics([calib[i] for i in te], te_lists)
                fold_objs.append(objective(m))
                fold_err.append(m["error_r1"])
                fold_clean.append(m["clean_false_correction"])
            cond["cv"][f"l2{l2}"] = {
                "objective_mean": float(np.mean(fold_objs)),
                "objective_folds": fold_objs,
                "error_r1_mean": float(np.mean(fold_err)),
                "clean_false_mean": float(np.mean(fold_clean))}
            print(f"CV {name} l2={l2}: obj={np.mean(fold_objs):.4f} "
                  f"errR1={np.mean(fold_err):.3f} "
                  f"cleanFalse={np.mean(fold_clean):.3f}", flush=True)
        best_l2 = max(cond["cv"],
                      key=lambda k: cond["cv"][k]["objective_mean"])
        cond["best_l2"] = float(best_l2[2:])
        cond["cv_objective"] = cond["cv"][best_l2]["objective_mean"]

        # retrain on full calibration, calibration (in-sample, noted)
        # + validation check + Yokoyama weighting
        rr = imp13.Reranker("full_pair", cond["best_l2"]).fit(
            store_cal, list(range(len(calib))), len(vocab))
        cal_new, _ = rr.rerank(store_cal, list(range(len(calib))),
                               lists_cal)
        valid_new, _ = rr.rerank(store_valid, list(range(len(valid))),
                                 lists_valid)
        cond["reranked_calibration_insample"] = summarise(calib, cal_new)
        cond["reranked_validation"] = summarise(valid, valid_new)
        cond["yokoyama_validation_base"] = yokoyama_eval(valid,
                                                        lists_valid)
        cond["yokoyama_validation_reranked"] = yokoyama_eval(valid,
                                                             valid_new)
        names = imp13.DENSE_NAMES + (EXTRA_NAMES if extra else [])
        cond["dense_weights_standardized"] = {
            n: float(w) for n, w in zip(names, rr.w[:rr.d])}
        pair_w = sorted(((float(rr.w[rr.d + i]), str(op))
                         for op, i in vocab.items()), reverse=True)
        cond["pair_weights_top10"] = pair_w[:10]
        cond["pair_weights_bottom10"] = pair_w[-10:]
        print(f"{name} selected l2={cond['best_l2']} "
              f"cv_obj={cond['cv_objective']:.4f}; valid reranked "
              f"errR1={cond['reranked_validation']['error_r1']:.3f} "
              f"cleanFalse="
              f"{cond['reranked_validation']['clean_false_correction']:.3f} "
              f"yoko_full_err="
              f"{cond['yokoyama_validation_reranked']['full']['error_r1_weighted']:.3f}",
              flush=True)
        results["conditions"][name] = cond
        save()

    selected = max(results["conditions"],
                   key=lambda k: results["conditions"][k]["cv_objective"])
    results["selected"] = selected
    print(f"selected condition: {selected}", flush=True)
    save()

    # ---- final: retrain selected (rebuild if resumed), bench ONCE ----
    pub, gen_kwargs, extra = CONDITIONS[selected]
    lm_key = "pub" if pub else "base10"
    if lm_key not in lms:
        lms[lm_key] = build_lm(data, pub, calib, valid)
    lm = lms[lm_key]
    if selected not in stores:
        lists_cal = generate(lm, gen_kwargs, calib, f"{selected}_calib")
        vocab = build_pair_vocab(calib, lists_cal)
        feat = FeaturizerX(lm, dictionary, freq, vocab, extra=extra)
        store_cal = Store(feat, calib, lists_cal)
        stores[selected] = (store_cal, None, feat)
        vocabs[selected] = vocab
        lists_by_cond[selected] = (lists_cal, None)
    store_cal, _sv, feat = stores[selected]
    vocab = vocabs[selected]
    lists_cal = lists_by_cond[selected][0]
    best_l2 = results["conditions"][selected]["best_l2"]
    rr = imp13.Reranker("full_pair", best_l2).fit(
        store_cal, list(range(len(calib))), len(vocab))

    # latency, single thread, calibration subset
    subset = calib[:300]
    if "mismatch_cost" in gen_kwargs:
        cls = combos.MismatchCorrector
    elif "phonetic_cost" in gen_kwargs:
        cls = combos.PhoneticAdjCorrector
    else:
        cls = p1.AdjTapCorrector
    corr = cls(lm, **FROZEN, **gen_kwargs)
    t0 = time.perf_counter()
    sub_lists = [corr.correct(r["left_context"], r["input_kana"],
                              top_k=100) for r in subset]
    gen_ms = (time.perf_counter() - t0) / len(subset) * 1000
    sub_lists = [[[c, s] for c, s in lst] for lst in sub_lists]
    t0 = time.perf_counter()
    sub_store = imp13.FeatureStore(feat, subset, sub_lists) \
        if not extra else None
    if extra:
        # FeaturizerX.dense is imp13's; use row_features directly
        class _S:
            pass
        sub_store = _S()
        out = [feat.row_features(r, c)
               for r, c in zip(subset, sub_lists)]
        sub_store.Xs = [o[0] for o in out]
        sub_store.pairs = [o[1] for o in out]
        sub_store.gold = [0] * len(subset)
    feat_ms = (time.perf_counter() - t0) / len(subset) * 1000
    t0 = time.perf_counter()
    rr.rerank(sub_store, list(range(len(subset))), sub_lists)
    rerank_ms = (time.perf_counter() - t0) / len(subset) * 1000
    results["latency_ms_per_item_single_thread"] = {
        "candidate_generation": gen_ms, "feature_extraction": feat_ms,
        "reranker_scoring": rerank_ms,
        "total": gen_ms + feat_ms + rerank_ms}
    print(f"latency gen={gen_ms:.1f} feat={feat_ms:.1f} "
          f"rerank={rerank_ms:.1f} ms/item", flush=True)

    bench_lists = generate(lm, gen_kwargs, bench, f"{selected}_bench")
    store_bench = Store(feat, bench, bench_lists)
    bench_new, _ = rr.rerank(store_bench, list(range(len(bench))),
                             bench_lists)
    bench_base = summarise(bench, bench_lists)
    bench_final = summarise(bench, bench_new)
    per_type = {}
    for t in sorted({r["error_type"] for r in bench
                     if not r["is_negative"]}):
        idx = [i for i, r in enumerate(bench) if r["error_type"] == t]
        rows_t = [bench[i] for i in idx]
        per_type[t] = {
            "n": len(rows_t),
            "base_r1": metrics(rows_t,
                               [bench_lists[i] for i in idx])["error_r1"],
            "final_r1": metrics(rows_t,
                                [bench_new[i] for i in idx])["error_r1"],
            "recall50_base": metrics(
                rows_t, [bench_lists[i] for i in idx])["error_recall50"],
            "recall50_final": metrics(
                rows_t, [bench_new[i] for i in idx])["error_recall50"]}
    out_final = imp13.outputs_of(bench, bench_new)
    results["benchmark_final"] = {
        "condition": selected, "l2": best_l2,
        "base_pool_no_rerank": bench_base, "final": bench_final,
        "per_type": per_type,
        "yokoyama_base": yokoyama_eval(bench, bench_lists),
        "yokoyama_final": yokoyama_eval(bench, bench_new),
        "bootstrap_vs_imp13": bootstrap(bench, out_final),
        "gold_absent": imp13.gold_absent_slice(bench, bench_new),
    }
    print(f"benchmark base overall={bench_base['overall_r1']:.3f} "
          f"err={bench_base['error_r1']:.3f} "
          f"cleanFalse={bench_base['clean_false_correction']:.3f}; "
          f"final overall={bench_final['overall_r1']:.3f} "
          f"err={bench_final['error_r1']:.3f} "
          f"cleanFalse={bench_final['clean_false_correction']:.3f} "
          f"prec={bench_final['correction_precision']:.3f} "
          f"R50={bench_final['error_recall50']:.3f} "
          f"boot={results['benchmark_final']['bootstrap_vs_imp13']}",
          flush=True)

    real = {}
    for label, rows in (("jwtd", jwtd), ("ghtc", ghtc)):
        rl = generate(lm, gen_kwargs, rows, f"{selected}_{label}")
        store_rl = Store(feat, rows, rl)
        new_rl, _ = rr.rerank(store_rl, list(range(len(rows))), rl)
        real[label] = {"base_pool_no_rerank": summarise(rows, rl),
                       "final": summarise(rows, new_rl)}
        print(f"{label}: base R1={real[label]['base_pool_no_rerank']['error_r1']:.3f} "
              f"R50={real[label]['base_pool_no_rerank']['error_recall50']:.3f}; "
              f"final R1={real[label]['final']['error_r1']:.3f} "
              f"R50={real[label]['final']['error_recall50']:.3f}",
              flush=True)
    results["real_slices"] = real
    results["elapsed_sec"] = time.time() - t_start
    save()
    if RAW.exists():
        shutil.rmtree(RAW)
        print("deleted raw_tmp", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
