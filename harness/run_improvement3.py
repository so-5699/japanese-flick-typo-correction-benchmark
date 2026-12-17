#!/usr/bin/env python3
"""Improvement step 3: OOD phrase validation set, gate calibration,
anti-crowding config selection, hard-negative analysis, final benchmark.

Protocol:
  * Validation set built from Benten OOD clean set (decontaminated 3,824
    sentences). Each sentence -> phrase (last 6 kana of reading) with left
    reading context; one clean row + one error-injected row (paired).
    Error mixture = geometry-centred scenario. Split calibration/validation
    50/50 by source entry hash. Benchmark is NOT used for any selection;
    it is evaluated once at the end with the frozen config + gate.
  * LM = d_combined_w03 reproduction (ours train + Flick Balance w=0.3),
    frozen params lm_weight=0.5, cost_scale=1.8, length_bonus=0.7, beam80
    (unless config overrides beam).
  * Gate: logistic regression (numpy, L2) on calibration rows where top1
    != input; label = top1 == intended. Features: score delta vs original,
    delta/len, top1-top2 margin, edit distance, length diff, dictionary
    match (top1/input), log frequency of top1 in training readings,
    proposed-edit coarse type one-hot. Threshold sweep -> trade-off curve.
  * Config selection on calibration only: gated objective at the
    clean-false-correction <=20% operating point
    (0.5*error_R@1 + 0.5*clean_R@1 + 0.25*error_Recall@50, gated R@1).
  * Flick-Error-Dataset downloaded to temp and deleted (MIT, no redistribution).
  * OOD clean set licences preserved per record (CC BY 4.0 / CC BY-SA 4.0).
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "combined"))
sys.path.insert(0, str(ROOT / "improvement2"))
sys.path.insert(0, str(ROOT))
from corrector import Corrector, load_rows, KANA_INFO, KEYS, DAKUTEN_OMISSION, SMALL_OMISSION  # noqa: E402
from corrector_v2 import CorrectorV2  # noqa: E402
from run_combined import WeightedCharLM, FLICK_URL  # noqa: E402
from generate import variants  # noqa: E402

FROZEN = {"lm_weight": 0.5, "cost_scale": 1.8, "length_bonus": 0.7,
          "beam_width": 80}
LOW_INSERT = {"っ": 0.8, "ん": 1.4, "ー": 1.4, "ゃ": 0.7, "ゅ": 0.7, "ょ": 0.7}
BASE = {"transposition_cost": 1.2, "insert_costs": LOW_INSERT}
CONFIGS = {
    "v1_baseline": None,
    "v2_base": dict(BASE),
    "v2_cap0.5": {**BASE, "beam_group_cap": 0.5},
    "v2_div2": {**BASE, "pool_diversity_lambda": 2.0},
    "v2_cap0.5_div2": {**BASE, "beam_group_cap": 0.5,
                       "pool_diversity_lambda": 2.0},
    "v2_beam40": {**BASE, "beam_width": 40},
}
# geometry-centred scenario mixture (error rows only)
MIXTURE = {
    "same_key_direction": 0.25, "direction_to_center": 0.20,
    "adjacent_key_same_direction": 0.12, "adjacent_key_tap": 0.08,
    "modifier_omission_dakuten": 0.15, "modifier_omission_small": 0.05,
    "modifier_extra": 0.02, "deletion_sokuon": 0.03, "deletion": 0.03,
    "insertion_double": 0.03, "transposition": 0.02, "two_errors": 0.02,
}
RNG = random.Random(20261216)


def kata_to_hira(s):
    return "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)


def build_validation(train_rows):
    ood = load_rows(ROOT / "ood_clean_set_benten" /
                    "ood_clean_set_decontaminated.jsonl")
    train_readings = {r["intended_reading"] for r in train_rows}
    rows, skipped = [], 0
    phrase_in_train = 0
    for r in ood:
        reading = kata_to_hira(r["input"]).strip("、。！？・ ")
        reading = "".join(c for c in reading if c not in "、。！？・ ")
        if len(reading) < 8:
            skipped += 1
            continue
        # phrase = last 5-9 kana starting just after a particle if possible
        # (avoid cutting mid-word); left = preceding reading (max 10)
        cut = len(reading) - 6
        for cand in range(len(reading) - 5, max(0, len(reading) - 10), -1):
            if reading[cand - 1] in "はがをにへとでもやの":
                cut = cand
                break
        phrase, left = reading[cut:], reading[:cut][-10:]
        if phrase in train_readings:
            phrase_in_train += 1
        split = ("calibration" if int(hashlib.md5(
            (r["source_dataset"] + r["source_key"]).encode()
        ).hexdigest(), 16) % 2 == 0 else "validation")
        common = {
            "left_context": f"ood:{r['id']}", "left_reading": left,
            "intended_reading": phrase, "intended_surface": r["output"],
            "category": r["category"], "source_dataset": r["source_dataset"],
            "source_id": r["source_id"], "source_key": r["source_key"],
            "license": r["license"], "split": split, "ood_id": r["id"],
        }
        rows.append({**common, "id": f"{r['id']}-clean",
                     "input_kana": phrase, "error_type": "none",
                     "is_negative": True})
        # error injection, weighted by geometry-centred mixture
        by_type = defaultdict(list)
        for v in variants(phrase):
            by_type[v[0]].append(v)
        # two_errors: compose two substitution-type slips
        first_types = ("modifier_omission_dakuten", "modifier_omission_small",
                       "direction_to_center", "same_key_direction",
                       "adjacent_key_same_direction")
        two = []
        for t in first_types:
            for _, mid, pos1, ic1, oc1 in by_type.get(t, []):
                for v in variants(mid):
                    if v[0] in first_types and abs(v[2] - pos1) > 1 \
                            and v[1] != phrase:
                        two.append(("two_errors", v[1], pos1, ic1, oc1))
                        break
        if two:
            by_type["two_errors"] = two
        avail = {t: w for t, w in MIXTURE.items() if by_type.get(t)}
        if not avail:
            skipped += 1
            continue
        total = sum(avail.values())
        pick, acc = RNG.random() * total, 0.0
        chosen_type = None
        for t, w in avail.items():
            acc += w
            if pick <= acc:
                chosen_type = t
                break
        v = RNG.choice(by_type[chosen_type])
        rows.append({**common, "id": f"{r['id']}-err",
                     "input_kana": v[1], "error_type": v[0],
                     "error_position": v[2], "is_negative": False})
    return rows, {"ood_sentences": len(ood), "skipped": skipped,
                  "phrase_in_training_readings": phrase_in_train}


_LM = None
_CORRECTOR = None


def make_corrector(name, kwargs, lm):
    params = dict(FROZEN)
    kw = dict(kwargs or {})
    if "beam_width" in kw:
        params["beam_width"] = kw.pop("beam_width")
    if name == "v1_baseline":
        return Corrector(lm, **params)
    return CorrectorV2(lm, **params, **kw)


def _init_worker(lm, name, kwargs):
    global _LM, _CORRECTOR
    _LM = lm
    _CORRECTOR = make_corrector(name, kwargs, lm)


def _gen(row):
    return _CORRECTOR.correct(row["left_context"], row["input_kana"],
                              top_k=100)


def generate(lm, name, kwargs, rows, tag):
    cache = HERE / "cache" / f"{tag}_{name}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    with Pool(4, initializer=_init_worker, initargs=(lm, name, kwargs)) as p:
        lists = p.map(_gen, rows, chunksize=8)
    lists = [[[c, s] for c, s in lst] for lst in lists]
    cache.write_text(json.dumps(lists, ensure_ascii=False), encoding="utf-8")
    return lists


def rank_of(cands, intended):
    for i, (c, _s) in enumerate(cands, 1):
        if c == intended:
            return i
    return None


def lev(a, b):
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def metrics(rows, lists, gate_probs=None, threshold=None):
    """gate_probs: per-row P(correct) for proposed top1 change; if below
    threshold, output = input (unchanged)."""
    out = []
    for i, (r, cands) in enumerate(zip(rows, lists)):
        top1 = cands[0][0]
        if gate_probs is not None and top1 != r["input_kana"] \
                and gate_probs[i] < threshold:
            top1 = r["input_kana"]
        out.append(top1)
    err = [(r, o, c) for r, o, c in zip(rows, out, lists)
           if not r["is_negative"]]
    neg = [(r, o) for r, o in zip(rows, out) if r["is_negative"]]

    def rate(pairs, pred):
        return sum(1 for p in pairs if pred(p)) / len(pairs) if pairs else 0.0

    m = {
        "n": len(rows), "n_error": len(err), "n_clean": len(neg),
        "overall_r1": rate(list(zip(rows, out)),
                           lambda p: p[1] == p[0]["intended_reading"]),
        "error_r1": rate(err, lambda p: p[1] == p[0]["intended_reading"]),
        "clean_r1": rate(neg, lambda p: p[1] == p[0]["intended_reading"]),
        "clean_false_correction": rate(
            neg, lambda p: p[1] != p[0]["input_kana"]),
        "error_recall5": rate(err, lambda p: (rank_of(
            p[2], p[0]["intended_reading"]) or 999) <= 5),
        "error_recall10": rate(err, lambda p: (rank_of(
            p[2], p[0]["intended_reading"]) or 999) <= 10),
        "error_recall50": rate(err, lambda p: (rank_of(
            p[2], p[0]["intended_reading"]) or 999) <= 50),
        "unchanged": rate(list(zip(rows, out)),
                          lambda p: p[1] == p[0]["input_kana"]),
        "changed_correct": rate(
            list(zip(rows, out)),
            lambda p: p[1] == p[0]["intended_reading"]
            and p[1] != p[0]["input_kana"]),
        "changed_wrong": rate(
            list(zip(rows, out)),
            lambda p: p[1] != p[0]["intended_reading"]
            and p[1] != p[0]["input_kana"]),
        "harmful_correction": rate(
            list(zip(rows, out)),
            lambda p: lev(p[1], p[0]["intended_reading"])
            > lev(p[0]["input_kana"], p[0]["intended_reading"])),
    }
    changed = m["changed_correct"] + m["changed_wrong"]
    m["correction_precision"] = m["changed_correct"] / changed if changed else 0
    m["correction_coverage"] = changed
    return m


# ---------- gate ----------
EDIT_TYPES = ["sub_dakuten_small", "sub_same_key", "sub_adjacent",
              "sub_other", "insert", "delete", "transpose_or_multi"]


def proposed_edit_type(inp, top1):
    if len(top1) == len(inp):
        diffs = [(a, b) for a, b in zip(inp, top1) if a != b]
        if len(diffs) == 1:
            a, b = diffs[0]
            if DAKUTEN_OMISSION.get(b) == a or DAKUTEN_OMISSION.get(a) == b \
                    or SMALL_OMISSION.get(b) == a \
                    or SMALL_OMISSION.get(a) == b:
                return "sub_dakuten_small"
            ia, ib = KANA_INFO.get(a), KANA_INFO.get(b)
            if ia and ib:
                if ia["key"] == ib["key"]:
                    return "sub_same_key"
                if abs(ia["x"] - ib["x"]) + abs(ia["y"] - ib["y"]) == 1:
                    return "sub_adjacent"
            return "sub_other"
        if len(diffs) == 2 and sorted(inp) == sorted(top1):
            return "transpose_or_multi"
        return "transpose_or_multi"
    if len(top1) > len(inp):
        return "insert"
    return "delete"


def gate_features(rows, lists, dictionary, freq):
    X, y, idx = [], [], []
    for i, (r, cands) in enumerate(zip(rows, lists)):
        top1, top1_score = cands[0]
        if top1 == r["input_kana"]:
            continue
        orig_score = next((s for c, s in cands if c == r["input_kana"]),
                          cands[-1][1] - 5.0)
        delta = top1_score - orig_score
        margin12 = top1_score - (cands[1][1] if len(cands) > 1
                                 else top1_score - 5.0)
        et = proposed_edit_type(r["input_kana"], top1)
        feats = [
            1.0, delta, delta / max(1, len(r["input_kana"])), margin12,
            lev(r["input_kana"], top1), len(top1) - len(r["input_kana"]),
            len(r["input_kana"]),
            1.0 if top1 in dictionary else 0.0,
            1.0 if r["input_kana"] in dictionary else 0.0,
            math.log1p(freq.get(top1, 0)),
            math.log1p(freq.get(r["input_kana"], 0)),
        ] + [1.0 if et == t else 0.0 for t in EDIT_TYPES]
        X.append(feats)
        y.append(1.0 if top1 == r["intended_reading"] else 0.0)
        idx.append(i)
    return np.array(X), np.array(y), idx


def fit_logistic(X, y, l2=1.0, iters=300, lr=0.5):
    mu, sd = X[:, 1:].mean(0), X[:, 1:].std(0) + 1e-9
    Xs = np.hstack([X[:, :1], (X[:, 1:] - mu) / sd])
    w = np.zeros(Xs.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xs @ w))
        grad = Xs.T @ (p - y) / len(y) + l2 * np.r_[0, w[1:]] / len(y)
        w -= lr * grad
    return w, mu, sd


def predict_logistic(model, X):
    w, mu, sd = model
    Xs = np.hstack([X[:, :1], (X[:, 1:] - mu) / sd])
    return 1 / (1 + np.exp(-Xs @ w))


def gate_probs_for(rows, lists, model, dictionary, freq):
    X, _y, idx = gate_features(rows, lists, dictionary, freq)
    probs = [1.0] * len(rows)  # unchanged rows: gate irrelevant
    if len(idx):
        for i, p in zip(idx, predict_logistic(model, X)):
            probs[i] = float(p)
    return probs


def sweep(rows, lists, probs):
    curve = []
    for th in [0.0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3,
               0.4, 0.5, 0.7, 0.9, 0.99]:
        m = metrics(rows, lists, probs, th)
        curve.append({"threshold": th,
                      "clean_false_correction": m["clean_false_correction"],
                      "error_r1": m["error_r1"],
                      "overall_r1": m["overall_r1"],
                      "correction_precision": m["correction_precision"],
                      "correction_coverage": m["correction_coverage"],
                      "harmful_correction": m["harmful_correction"]})
    return curve


def operating_point(curve, max_clean):
    ok = [c for c in curve if c["clean_false_correction"] <= max_clean]
    return max(ok, key=lambda c: c["error_r1"]) if ok else None


def build_lm(train):
    tmp = Path("/tmp/flick_errors_balance.txt")
    urllib.request.urlretrieve(FLICK_URL, tmp)
    pairs = [line.rstrip("\n").split("\t")
             for line in tmp.read_text(encoding="utf-8").splitlines() if line]
    tmp.unlink()

    def is_dev(word):
        return int(hashlib.md5(word.encode()).hexdigest(), 16) % 10 == 0

    flick_rows = [{"left_context": "", "left_reading": "",
                   "intended_reading": correct}
                  for correct, _ in pairs if not is_dev(correct)]
    lm = WeightedCharLM()
    lm.train_weighted([(train, 1.0), (flick_rows, 0.3)])
    dictionary = {r["intended_reading"] for r in train} | \
        {r["intended_reading"] for r in flick_rows}
    freq = Counter(r["intended_reading"] for r in train)
    return lm, dictionary, freq, len(flick_rows)


def main():
    train = load_rows(ROOT / "training" / "train.jsonl")
    bench = load_rows(ROOT / "data.jsonl")
    jwtd = load_rows(ROOT / "real_data" / "jwtd_slice.jsonl")
    ghtc = load_rows(ROOT / "real_data" / "ghtc_slice.jsonl")
    for r in jwtd + ghtc:
        r.setdefault("is_negative", False)

    val_rows, build_info = build_validation(train)
    calib = [r for r in val_rows if r["split"] == "calibration"]
    valid = [r for r in val_rows if r["split"] == "validation"]
    print(f"validation set: {len(val_rows)} rows "
          f"(calib {len(calib)} / valid {len(valid)}), {build_info}",
          flush=True)
    print("error mixture:", Counter(r["error_type"] for r in val_rows
                                    if not r["is_negative"]), flush=True)
    with (HERE / "ood_phrase_validation.jsonl").open("w",
                                                     encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lm, dictionary, freq, n_flick = build_lm(train)
    # inject OOD left readings (known context at inference time)
    for r in val_rows:
        lm.left_reading[r["left_context"]] = r["left_reading"]
    print(f"LM trained: ours={len(train)} flick={n_flick} w=0.3", flush=True)

    # --- config evaluation on calibration + gate per config ---
    config_results = {}
    calib_lists = {}
    for name, kwargs in CONFIGS.items():
        lists = generate(lm, name, kwargs, calib, "calib")
        calib_lists[name] = lists
        ungated = metrics(calib, lists)
        X, y, _idx = gate_features(calib, lists, dictionary, freq)
        model = fit_logistic(X, y)
        probs = gate_probs_for(calib, lists, model, dictionary, freq)
        curve = sweep(calib, lists, probs)
        op20 = operating_point(curve, 0.20)
        op10 = operating_point(curve, 0.10)
        gated20 = metrics(calib, lists, probs,
                          op20["threshold"] if op20 else 0.99)
        objective = (0.5 * gated20["error_r1"] + 0.5 * gated20["clean_r1"]
                     + 0.25 * ungated["error_recall50"])
        config_results[name] = {
            "kwargs": {k: v for k, v in (kwargs or {}).items()},
            "calibration_ungated": ungated,
            "calibration_curve": curve,
            "op_clean_le_10": op10, "op_clean_le_20": op20,
            "calibration_gated_op20": gated20,
            "selection_objective": objective,
            "gate_train_rows": int(len(y)),
            "gate_positive_rate": float(y.mean()) if len(y) else 0,
        }
        print(f"{name}: ungated errR1={ungated['error_r1']:.3f} "
              f"cleanFalse={ungated['clean_false_correction']:.3f} "
              f"R50={ungated['error_recall50']:.3f} | gated@20 "
              f"errR1={gated20['error_r1']:.3f} "
              f"cleanFalse={gated20['clean_false_correction']:.3f} "
              f"obj={objective:.4f}", flush=True)

    best_name = max(CONFIGS, key=lambda n:
                    config_results[n]["selection_objective"])
    best_kwargs = CONFIGS[best_name]
    print(f"selected config: {best_name}", flush=True)

    # refit gate for selected config on calibration (same as above)
    lists_cal = calib_lists[best_name]
    X, y, _ = gate_features(calib, lists_cal, dictionary, freq)
    model = fit_logistic(X, y)
    probs_cal = gate_probs_for(calib, lists_cal, model, dictionary, freq)
    curve_cal = sweep(calib, lists_cal, probs_cal)
    ops = {f"clean_le_{int(t*100)}": operating_point(curve_cal, t)
           for t in (0.10, 0.20)}
    # primary operating point: clean <=20% (chosen on calibration)
    primary_th = ops["clean_le_20"]["threshold"] if ops["clean_le_20"] else 0.99

    # --- validation check (not used for selection) ---
    lists_valid = generate(lm, best_name, best_kwargs, valid, "valid")
    probs_valid = gate_probs_for(valid, lists_valid, model, dictionary, freq)
    valid_ungated = metrics(valid, lists_valid)
    valid_gated = metrics(valid, lists_valid, probs_valid, primary_th)
    valid_curve = sweep(valid, lists_valid, probs_valid)
    print(f"validation ungated errR1={valid_ungated['error_r1']:.3f} "
          f"cleanFalse={valid_ungated['clean_false_correction']:.3f}; "
          f"gated@{primary_th} errR1={valid_gated['error_r1']:.3f} "
          f"cleanFalse={valid_gated['clean_false_correction']:.3f}",
          flush=True)

    # --- hard negative patterns (clean rows changed, ungated, calib+valid) ---
    hn_rows = calib + valid
    hn_lists = lists_cal + lists_valid
    broken = [(r, c[0][0]) for r, c in zip(hn_rows, hn_lists)
              if r["is_negative"] and c[0][0] != r["input_kana"]]
    hn = {
        "clean_rows": sum(1 for r in hn_rows if r["is_negative"]),
        "broken": len(broken),
        "by_category": Counter(r["category"] for r, _ in broken),
        "clean_by_category": Counter(r["category"] for r in hn_rows
                                     if r["is_negative"]),
        "by_proposed_edit": Counter(proposed_edit_type(r["input_kana"], t)
                                    for r, t in broken),
        "input_in_dictionary_broken": sum(
            1 for r, _ in broken if r["input_kana"] in dictionary),
        "top1_in_dictionary_broken": sum(
            1 for _, t in broken if t in dictionary),
        "examples": [{"input": r["input_kana"], "top1": t,
                      "category": r["category"],
                      "license": r["license"]} for r, t in broken[:20]],
    }
    hn["by_category"] = dict(hn["by_category"])
    hn["clean_by_category"] = dict(hn["clean_by_category"])
    hn["by_proposed_edit"] = dict(hn["by_proposed_edit"])

    # --- latency, single thread, calibration subset ---
    latency = {}
    for name in ("v1_baseline", best_name):
        corr = make_corrector(name, CONFIGS[name], lm)
        subset = calib[:300]
        t0 = time.perf_counter()
        for r in subset:
            corr.correct(r["left_context"], r["input_kana"], top_k=50)
        latency[name] = (time.perf_counter() - t0) / len(subset) * 1000

    # --- final benchmark, once, frozen config + gate ---
    lists_bench = generate(lm, best_name, best_kwargs, bench, "bench")
    probs_bench = gate_probs_for(bench, lists_bench, model, dictionary, freq)
    bench_ungated = metrics(bench, lists_bench)
    bench_gated = metrics(bench, lists_bench, probs_bench, primary_th)
    bench_gated10 = metrics(
        bench, lists_bench, probs_bench,
        ops["clean_le_10"]["threshold"] if ops["clean_le_10"] else 0.99)
    per_type = {}
    for t in sorted({r["error_type"] for r in bench if not r["is_negative"]}):
        rows_t = [r for r in bench if r["error_type"] == t]
        idx = [i for i, r in enumerate(bench) if r["error_type"] == t]
        lists_t = [lists_bench[i] for i in idx]
        probs_t = [probs_bench[i] for i in idx]
        per_type[t] = {
            "n": len(rows_t),
            "ungated_r1": metrics(rows_t, lists_t)["error_r1"],
            "gated_r1": metrics(rows_t, lists_t, probs_t,
                                primary_th)["error_r1"],
            "recall50": metrics(rows_t, lists_t)["error_recall50"],
        }
    print(f"benchmark ungated overall={bench_ungated['overall_r1']:.3f} "
          f"err={bench_ungated['error_r1']:.3f} "
          f"cleanFalse={bench_ungated['clean_false_correction']:.3f}; "
          f"gated overall={bench_gated['overall_r1']:.3f} "
          f"err={bench_gated['error_r1']:.3f} "
          f"cleanFalse={bench_gated['clean_false_correction']:.3f}",
          flush=True)

    real = {}
    for label, rows in (("jwtd", jwtd), ("ghtc", ghtc)):
        lists = generate(lm, best_name, best_kwargs, rows, label)
        probs = gate_probs_for(rows, lists, model, dictionary, freq)
        real[label] = {"ungated": metrics(rows, lists),
                       "gated": metrics(rows, lists, probs, primary_th)}

    results = {
        "protocol": {
            "validation_set": "OOD clean set phrases (last 6 kana), "
                              "clean+error pairs, geometry-centred mixture, "
                              "calibration/validation 50/50 by source entry",
            "selection": "calibration only; benchmark evaluated once at end",
            "primary_operating_point": "clean false correction <=20% on "
                                       "calibration",
            "lm": "d_combined_w03 reproduction",
            "frozen_params": FROZEN,
        },
        "build_info": build_info,
        "validation_rows": len(val_rows),
        "calibration_rows": len(calib), "validation_split_rows": len(valid),
        "error_mixture_actual": dict(Counter(
            r["error_type"] for r in val_rows if not r["is_negative"])),
        "configs": config_results,
        "selected_config": best_name,
        "selected_kwargs": {k: v for k, v in (best_kwargs or {}).items()},
        "gate": {"features": ["bias", "delta", "delta_per_char",
                              "margin12", "edit_distance", "length_diff",
                              "input_len", "top1_in_dict", "input_in_dict",
                              "log_freq_top1", "log_freq_input"]
                 + EDIT_TYPES,
                 "weights_standardised": [float(w) for w in model[0]],
                 "operating_points_calibration": ops,
                 "primary_threshold": primary_th,
                 "calibration_curve": curve_cal,
                 "validation_curve": valid_curve},
        "validation_check": {"ungated": valid_ungated, "gated": valid_gated},
        "hard_negatives": hn,
        "latency_ms_per_item_single_thread": latency,
        "benchmark_final": {"ungated": bench_ungated, "gated": bench_gated,
                            "gated_clean_le_10": bench_gated10,
                            "per_type": per_type},
        "real_slices": real,
    }
    (HERE / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote results.json", flush=True)


if __name__ == "__main__":
    main()
