#!/usr/bin/env python3
"""Improvement 13: discriminative reranker + Garg-style metrics.

Base = improvement10 best (Tatoeba full w0.6 + mitsume big w0.3 +
Flick HP w0.3 + SNOW full w0.6 + Common Voice w1.5, v1 corrector,
gate threshold 0.0). Candidate pool (top-100) is FIXED; only the
ranking changes (Suzuki & Gao style discriminative reranking):
substring-conversion features (edit-op type counts + observed->candidate
char-pair indicators) + character LM + identity (no-correction)
feature, weights learned by listwise softmax cross-entropy on the OOD
calibration split only. Hyperparameters (feature set, L2) are selected
by 5-fold cross-validation INSIDE calibration; validation is a check;
benchmark + real slices are evaluated ONCE at the end with the single
selected configuration (baseline numbers from the same candidate lists
are reported for comparison, not used for selection).

Added metrics (Garg et al. style): Attempt% (changed rate), edit-unit
Precision/Recall (alignment ops input->output vs input->gold), CER
(lev(output,gold)/len(gold)), Pass-Through Accuracy (clean rows left
unchanged). Gold-absent slice (gold not in top-100 pool): attempted /
harmful rates with and without gate. Confidence ranking quality:
risk-coverage AURC for gate prob / margin / delta / reranker softmax.

LM rows are read from improvement12/raw_tmp cache when present
(read-only, identical row counts to improvement10); otherwise rebuilt
with improvement10 loaders into raw_tmp/ here and deleted at the end.
Licences as in improvement10 (SNOW CC BY 4.0 attribution, CV CC0,
Tatoeba CC BY 2.0 FR, mitsume per-src wiki excluded, Flick MIT).
"""
from __future__ import annotations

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
CACHE12 = ROOT / "improvement12" / "raw_tmp"
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "combined"))
sys.path.insert(0, str(ROOT / "improvement3"))
sys.path.insert(0, str(ROOT / "improvement10"))
sys.path.insert(0, str(ROOT))
from corrector import (DAKUTEN_OMISSION, KANA_INFO, SMALL_OMISSION,  # noqa: E402
                       load_rows)
from run_combined import WeightedCharLM, FLICK_URL  # noqa: E402
from run_improvement3 import (fit_logistic, gate_features, gate_probs_for,  # noqa: E402
                              lev, make_corrector, metrics, operating_point,
                              proposed_edit_type, rank_of, sweep)
import run_improvement10 as imp10  # noqa: E402

FLICK_HP_URL = imp10.FLICK_HP_URL
RNG = np.random.default_rng(20261217)


# ---------- data ----------
def load_lm_rows(train, bench, ood):
    """Return dict of LM row sets identical to improvement10 best config."""
    names = {"tatoeba": "tatoeba_rows.jsonl", "mitsume": "mitsume_rows.jsonl",
             "snow": "snow_rows.jsonl", "cv": "cv_rows.jsonl"}
    if all((CACHE12 / v).exists() for v in names.values()) and \
            (CACHE12 / "flick_hp.txt").exists() and \
            (CACHE12 / "flick_balance.txt").exists():
        rows = {k: load_rows(CACHE12 / v) for k, v in names.items()}
        hp, hp_stats = imp10.flick_rows(CACHE12 / "flick_hp.txt")
        balance, bal_stats = imp10.flick_rows(CACHE12 / "flick_balance.txt")
        src = "improvement12/raw_tmp cache (read-only)"
    else:
        imp10.RAW = RAW
        exclude = {r["intended_reading"] for r in ood} | \
            {r["intended_reading"] for r in bench}
        tatoeba, _, norm_set = imp10.load_tatoeba_full(exclude)
        tatoeba_keys = {(r["left_reading"], r["intended_reading"])
                        for r in tatoeba}
        mitsume, _ = imp10.load_mitsume_big(train, bench)
        balance, bal_stats = imp10.flick_rows(
            imp10.fetch("flick_balance.txt", FLICK_URL))
        hp, hp_stats = imp10.flick_rows(
            imp10.fetch("flick_hp.txt", FLICK_HP_URL))
        existing = set(tatoeba_keys)
        existing |= {(r.get("left_reading", ""), r["intended_reading"])
                     for r in train}
        existing |= {("", r["intended_reading"]) for r in mitsume}
        existing |= {("", r["intended_reading"]) for r in hp}
        snow, snow_nonov, _hn, _ = imp10.load_snow(
            exclude, tatoeba_keys, norm_set, existing)
        cv_keys = existing | {(r["left_reading"], r["intended_reading"])
                              for r in snow_nonov}
        cv, _ = imp10.load_common_voice(exclude, cv_keys)
        rows = {"tatoeba": tatoeba, "mitsume": mitsume, "snow": snow,
                "cv": cv}
        src = "rebuilt via improvement10 loaders"
    rows["hp"], rows["balance"] = hp, balance
    counts = {k: len(v) for k, v in rows.items()}
    assert counts["snow"] == 43809 and counts["cv"] == 21404, counts
    print("lm rows", counts, "source:", src, flush=True)
    return rows, {"source": src, "counts": counts,
                  "flick_hp": hp_stats, "flick_balance": bal_stats}


_LM = None
_CORRECTOR = None


def _init_worker(lm):
    global _LM, _CORRECTOR
    _LM = lm
    _CORRECTOR = make_corrector("v1_baseline", None, lm)


def _gen(row):
    return _CORRECTOR.correct(row["left_context"], row["input_kana"],
                              top_k=100)


def generate(lm, rows, tag):
    cache = HERE / f"cache_lists_{tag}.json"
    if cache.exists():
        lists = json.loads(cache.read_text(encoding="utf-8"))
        if len(lists) == len(rows):
            return lists
    with Pool(4, initializer=_init_worker, initargs=(lm,)) as p:
        lists = p.map(_gen, rows, chunksize=8)
    lists = [[[c, s] for c, s in lst] for lst in lists]
    cache.write_text(json.dumps(lists, ensure_ascii=False), encoding="utf-8")
    return lists


# ---------- alignment / edit ops ----------
def align_ops(a, b):
    """Levenshtein alignment ops from a to b: list of tuples
    ('sub', x, y) / ('del', x) / ('ins', y). Transpositions appear as
    two substitutions (documented simplification)."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                           dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            if a[i - 1] != b[j - 1]:
                ops.append(("sub", a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", a[i - 1]))
            i -= 1
        else:
            ops.append(("ins", b[j - 1]))
            j -= 1
    return ops[::-1]


def sub_type(x, y):
    if DAKUTEN_OMISSION.get(y) == x:
        return "sub_dakuten_add"
    if DAKUTEN_OMISSION.get(x) == y:
        return "sub_dakuten_remove"
    if SMALL_OMISSION.get(y) == x:
        return "sub_small_add"
    if SMALL_OMISSION.get(x) == y:
        return "sub_small_remove"
    ix, iy = KANA_INFO.get(x), KANA_INFO.get(y)
    if ix and iy:
        if ix["key"] == iy["key"]:
            return "sub_same_key_center" if "center" in (
                ix["direction"], iy["direction"]) else "sub_same_key_dir"
        if abs(ix["x"] - iy["x"]) + abs(ix["y"] - iy["y"]) == 1:
            if ix["direction"] == iy["direction"]:
                return "sub_adj_same_dir"
            if iy["direction"] == "center":
                return "sub_adj_center_tap"
            if ix["direction"] == "center":
                return "sub_adj_from_center"
            return "sub_adj_other_dir"
    return "sub_other"


OP_TYPES = ["sub_dakuten_add", "sub_dakuten_remove", "sub_small_add",
            "sub_small_remove", "sub_same_key_center", "sub_same_key_dir",
            "sub_adj_same_dir", "sub_adj_center_tap", "sub_adj_from_center",
            "sub_adj_other_dir", "sub_other", "ins_sokuon", "ins_n",
            "ins_long", "ins_small", "ins_other", "del_double",
            "del_other"]


def op_counts(inp, cand):
    counts = Counter()
    prev = ""
    for op in align_ops(inp, cand):
        if op[0] == "sub":
            counts[sub_type(op[1], op[2])] += 1
        elif op[0] == "ins":
            ch = op[1]
            counts["ins_sokuon" if ch == "っ" else
                   "ins_n" if ch == "ん" else
                   "ins_long" if ch == "ー" else
                   "ins_small" if ch in "ゃゅょぁぃぅぇぉ" else
                   "ins_other"] += 1
        else:
            counts["del_double" if prev == op[1] else "del_other"] += 1
        prev = op[-1]
    return counts


# ---------- reranker features ----------
class Featurizer:
    def __init__(self, lm, dictionary, freq, pair_vocab=None):
        self.lm, self.dictionary, self.freq = lm, dictionary, freq
        self.pair_vocab = pair_vocab or {}

    def left_reading(self, row):
        return row.get("left_reading") or \
            self.lm.left_reading.get(row["left_context"], "")

    def dense(self, row, cands):
        inp = row["input_kana"]
        left = self.left_reading(row)
        top1_score = cands[0][1]
        orig_score = next((s for c, s in cands if c == inp),
                          cands[-1][1] - 5.0)
        lm_orig = self.lm.score(left, inp)
        feats = []
        for rank, (cand, score) in enumerate(cands, 1):
            lm_s = self.lm.score(left, cand)
            oc = op_counts(inp, cand)
            f = [
                score,                              # base score
                score - orig_score,                 # delta vs identity
                score - top1_score,
                math.log(rank),
                lm_s / max(1, len(cand)),           # LM per char
                (lm_s - lm_orig) / max(1, len(inp)),
                1.0 if cand == inp else 0.0,        # identity feature
                lev(inp, cand),
                len(cand) - len(inp),
                len(cand),
                1.0 if cand in self.dictionary else 0.0,
                math.log1p(self.freq.get(cand, 0)),
            ] + [float(oc.get(t, 0)) for t in OP_TYPES]
            feats.append(f)
        return np.array(feats)

    def pairs(self, row, cands):
        """Sparse char-pair indicator indices per candidate."""
        inp = row["input_kana"]
        out = []
        for cand, _s in cands:
            idx = []
            for op in align_ops(inp, cand):
                key = op if op[0] != "sub" else ("sub", op[1], op[2])
                if key in self.pair_vocab:
                    idx.append(self.pair_vocab[key])
            out.append(idx)
        return out


DENSE_NAMES = (["base_score", "delta_orig", "delta_top1", "log_rank",
                "lm_per_char", "lm_delta_per_char", "identity",
                "edit_dist", "len_diff", "len", "in_dict", "log_freq"]
               + OP_TYPES)
# small feature set: indices into dense
SMALL_IDX = [0, 1, 4, 6, 7, 8, 10, 11]


def build_pair_vocab(rows, lists, min_count=20):
    counts = Counter()
    for row, cands in zip(rows, lists):
        inp = row["input_kana"]
        for cand, _s in cands[:50]:
            for op in align_ops(inp, cand):
                counts[op] += 1
    vocab = {op: i for i, (op, c) in enumerate(
        sorted(counts.items(), key=lambda kv: -kv[1])) if c >= min_count}
    return vocab


class FeatureStore:
    """Precomputed dense features + pair indices for a row set."""

    def __init__(self, feat, rows, lists):
        self.Xs = [feat.dense(r, c) for r, c in zip(rows, lists)]
        self.pairs = [feat.pairs(r, c) for r, c in zip(rows, lists)]
        self.gold = [next((i for i, (c, _s) in enumerate(cands)
                           if c == r["intended_reading"]), -1)
                     for r, cands in zip(rows, lists)]


class Reranker:
    """Listwise softmax linear reranker over a fixed candidate pool,
    trained with L-BFGS (scipy) on precomputed features."""

    def __init__(self, mode, l2):
        self.mode, self.l2 = mode, l2  # mode: small | full | full_pair

    def _matrix(self, store, row_idx, n_pair):
        from scipy import sparse
        blocks, gold_pos, starts = [], [], []
        pos = 0
        for i in row_idx:
            X = store.Xs[i]
            if self.mode == "small":
                X = X[:, SMALL_IDX]
            blocks.append(X)
            starts.append(pos)
            if store.gold[i] >= 0:
                gold_pos.append(pos + store.gold[i])
            pos += len(X)
        Xd = np.vstack(blocks)
        if self.mode == "full_pair" and n_pair:
            rows_i, cols_i = [], []
            pos = 0
            for i in row_idx:
                for j, idxs in enumerate(store.pairs[i]):
                    for k in idxs:
                        rows_i.append(pos + j)
                        cols_i.append(k)
                pos += len(store.Xs[i])
            Xp = sparse.csr_matrix(
                (np.ones(len(rows_i)), (rows_i, cols_i)),
                shape=(pos, n_pair))
            return Xd, Xp, np.array(starts), np.array(gold_pos)
        return Xd, None, np.array(starts), np.array(gold_pos)

    def fit(self, store, row_idx, n_pair=0):
        from scipy.optimize import minimize
        Xd, Xp, starts, gold_pos = self._matrix(store, row_idx, n_pair)
        self.mu, self.sd = Xd.mean(0), Xd.std(0) + 1e-9
        Xs = (Xd - self.mu) / self.sd
        d = Xs.shape[1]
        n_rows = len(gold_pos)
        # segment id per candidate row (only rows with gold contribute)
        seg = np.repeat(np.arange(len(row_idx)),
                        [len(store.Xs[i]) for i in row_idx])
        gold_seg = seg[gold_pos]
        keep = np.isin(seg, gold_seg)
        # remap segments to 0..n_rows-1
        remap = {s: i for i, s in enumerate(gold_seg)}
        seg_k = np.array([remap[s] for s in seg[keep]])
        Xs_k = Xs[keep]
        Xp_k = Xp[keep] if Xp is not None else None
        gold_k = np.searchsorted(np.where(keep)[0], gold_pos)

        def loss_grad(w):
            s = Xs_k @ w[:d]
            if Xp_k is not None:
                s = s + Xp_k @ w[d:]
            # segment softmax
            mx = np.full(n_rows, -np.inf)
            np.maximum.at(mx, seg_k, s)
            e = np.exp(s - mx[seg_k])
            denom = np.bincount(seg_k, weights=e, minlength=n_rows)
            p = e / denom[seg_k]
            loss = -np.mean(s[gold_k] - mx - np.log(denom)) \
                + self.l2 / (2 * n_rows) * float(w @ w)
            p[gold_k] -= 1.0
            p /= n_rows
            grad = np.empty_like(w)
            grad[:d] = Xs_k.T @ p
            if Xp_k is not None:
                grad[d:] = Xp_k.T @ p
            grad += self.l2 / n_rows * w
            return loss, grad

        w0 = np.zeros(d + (n_pair if self.mode == "full_pair" else 0))
        w0[0] = self.sd[0]  # raw base-score coefficient 1 at init
        res = minimize(loss_grad, w0, jac=True, method="L-BFGS-B",
                       options={"maxiter": 300})
        self.w, self.d = res.x, d
        self.train_loss = float(res.fun)
        return self

    def scores(self, store, row_idx, n_pair=0):
        out = []
        for i in row_idx:
            X = store.Xs[i]
            if self.mode == "small":
                X = X[:, SMALL_IDX]
            s = ((X - self.mu) / self.sd) @ self.w[:self.d]
            if self.mode == "full_pair":
                for j, idxs in enumerate(store.pairs[i]):
                    if idxs:
                        s[j] += self.w[self.d + np.array(idxs)].sum()
            out.append(s)
        return out

    def rerank(self, store, row_idx, lists):
        all_scores = self.scores(store, row_idx)
        new_lists = []
        for pos, i in enumerate(row_idx):
            cands, s = lists[i], all_scores[pos]
            order = np.argsort(-s)
            new_lists.append([[cands[j][0], float(s[j])] for j in order])
        return new_lists, all_scores


# ---------- extra metrics ----------
def outputs_of(rows, lists, gate_probs=None, threshold=None):
    out = []
    for i, (r, cands) in enumerate(zip(rows, lists)):
        top1 = cands[0][0]
        if gate_probs is not None and top1 != r["input_kana"] \
                and gate_probs[i] < threshold:
            top1 = r["input_kana"]
        out.append(top1)
    return out


def extra_metrics(rows, lists, gate_probs=None, threshold=None):
    out = outputs_of(rows, lists, gate_probs, threshold)
    attempt = sum(o != r["input_kana"] for r, o in zip(rows, out))
    clean = [(r, o) for r, o in zip(rows, out) if r["is_negative"]]
    pass_through = (sum(o == r["input_kana"] for r, o in clean)
                    / len(clean)) if clean else None
    tp = fp = fn = 0
    cer_num = cer_den = 0
    cer_in_num = 0
    for r, o in zip(rows, out):
        gold_ops = Counter(align_ops(r["input_kana"],
                                     r["intended_reading"]))
        out_ops = Counter(align_ops(r["input_kana"], o))
        tp += sum((gold_ops & out_ops).values())
        fp += sum((out_ops - gold_ops).values())
        fn += sum((gold_ops - out_ops).values())
        cer_num += lev(o, r["intended_reading"])
        cer_in_num += lev(r["input_kana"], r["intended_reading"])
        cer_den += len(r["intended_reading"])
    return {
        "attempt_rate": attempt / len(rows),
        "pass_through_accuracy": pass_through,
        "edit_precision": tp / (tp + fp) if tp + fp else None,
        "edit_recall": tp / (tp + fn) if tp + fn else None,
        "edit_f1": (2 * tp / (2 * tp + fp + fn)) if tp else 0.0,
        "cer": cer_num / cer_den,
        "cer_input": cer_in_num / cer_den,
    }


def objective(m, ungated_recall50):
    return (0.5 * m["error_r1"] + 0.5 * m["clean_r1"]
            + 0.25 * ungated_recall50)


def gold_absent_slice(rows, lists, gate_probs=None, threshold=None,
                      pool=100):
    idx = [i for i, (r, cands) in enumerate(zip(rows, lists))
           if rank_of(cands[:pool], r["intended_reading"]) is None
           and not r["is_negative"]]
    if not idx:
        return {"n": 0}
    sub_rows = [rows[i] for i in idx]
    sub_lists = [lists[i] for i in idx]
    res = {"n": len(idx), "pool": pool}
    for label, probs, th in (("ungated", None, None),
                             ("gated", [gate_probs[i] for i in idx]
                              if gate_probs else None, threshold)):
        if label == "gated" and gate_probs is None:
            continue
        m = metrics(sub_rows, sub_lists, probs, th)
        e = extra_metrics(sub_rows, sub_lists, probs, th)
        res[label] = {"attempt_rate": e["attempt_rate"],
                      "harmful_correction": m["harmful_correction"],
                      "changed_wrong": m["changed_wrong"],
                      "cer": e["cer"], "cer_input": e["cer_input"]}
    return res


def risk_coverage(rows, lists, confidences, gate_probs=None,
                  threshold=None):
    """AURC of selective prediction: sort by confidence desc, risk =
    fraction wrong among accepted. Lower is better. Also accuracy at
    50/80/100% coverage."""
    out = outputs_of(rows, lists, gate_probs, threshold)
    correct = np.array([o == r["intended_reading"]
                        for r, o in zip(rows, out)], dtype=float)
    conf = np.array(confidences, dtype=float)
    order = np.argsort(-conf)
    cum_correct = np.cumsum(correct[order])
    ks = np.arange(1, len(rows) + 1)
    risk = 1.0 - cum_correct / ks
    aurc = float(np.trapz(risk, ks / len(rows)))
    acc = {f"acc_at_{int(c*100)}pct_coverage":
           float(cum_correct[int(c * len(rows)) - 1]
                 / int(c * len(rows))) for c in (0.5, 0.8, 1.0)}
    return {"aurc": aurc, **acc}


def bootstrap_ci(rows, out_a, out_b=None, n_boot=2000):
    gold = np.array([r["intended_reading"] for r in rows])
    a = np.array([o == g for o, g in zip(out_a, gold)], dtype=float)
    idx = RNG.integers(0, len(rows), size=(n_boot, len(rows)))
    means = a[idx].mean(1)
    res = {"overall_r1": float(a.mean()),
           "ci95": [float(np.percentile(means, 2.5)),
                     float(np.percentile(means, 97.5))]}
    if out_b is not None:
        b = np.array([o == g for o, g in zip(out_b, gold)], dtype=float)
        diff = (a - b)[idx].mean(1)
        res["diff_vs_baseline"] = float((a - b).mean())
        res["diff_ci95"] = [float(np.percentile(diff, 2.5)),
                            float(np.percentile(diff, 97.5))]
        res["p_diff_gt_0"] = float((diff > 0).mean())
    return res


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

    lm_rows, data_info = load_lm_rows(train, bench, ood)
    lm = WeightedCharLM()
    lm.train_weighted([(train, 1.0), (lm_rows["hp"], 0.3),
                       (lm_rows["tatoeba"], 0.6), (lm_rows["mitsume"], 0.3),
                       (lm_rows["snow"], 0.6), (lm_rows["cv"], 1.5)])
    dictionary = {r["intended_reading"] for r in train} | \
        {r["intended_reading"] for r in lm_rows["balance"]} | \
        {r["intended_reading"] for r in lm_rows["mitsume"]} | \
        {r["intended_reading"] for r in lm_rows["hp"]}
    freq = Counter(r["intended_reading"] for r in train)
    for rows in (lm_rows["mitsume"], lm_rows["hp"]):
        freq.update(r["intended_reading"] for r in rows)
    for r in calib + valid:
        lm.left_reading[r["left_context"]] = r["left_reading"]

    lists_cal = generate(lm, calib, "calib")
    lists_valid = generate(lm, valid, "valid")
    base_cal = metrics(calib, lists_cal)
    base_valid = metrics(valid, lists_valid)
    print(f"baseline calib errR1={base_cal['error_r1']:.3f} "
          f"cleanFalse={base_cal['clean_false_correction']:.3f} "
          f"R50={base_cal['error_recall50']:.3f} obj="
          f"{objective(base_cal, base_cal['error_recall50']):.4f}; "
          f"valid errR1={base_valid['error_r1']:.3f} "
          f"cleanFalse={base_valid['clean_false_correction']:.3f}",
          flush=True)

    results = {"protocol": {
        "base": "improvement10 best d_snow06_cv15 (Tatoeba w0.6 + "
                "mitsume w0.3 + Flick HP w0.3 + SNOW w0.6 + CV w1.5, "
                "v1 corrector, gate th=0.0)",
        "reranker": "fixed top-100 pool, listwise softmax linear model; "
                    "features: base score/deltas, char LM, identity, "
                    "edit-op type counts (substring conversion), "
                    "dictionary/frequency; full_pair adds observed->"
                    "candidate char-pair indicators (min count 20 in "
                    "calibration top-50)",
        "selection": "5-fold CV inside OOD calibration for feature set "
                     "and L2 (objective = improvement3 definition); "
                     "retrain on full calibration; validation check; "
                     "benchmark + real slices ONCE at end. Gate variant "
                     "threshold from calibration sweep (clean<=20% op).",
        "licences": "as improvement10",
    }, "data": data_info, "baseline": {
        "calibration": {**base_cal, **extra_metrics(calib, lists_cal)},
        "validation": {**base_valid, **extra_metrics(valid, lists_valid)},
        "calibration_objective": objective(
            base_cal, base_cal["error_recall50"]),
    }, "cv": {}}

    def save():
        (HERE / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8")

    pair_vocab = build_pair_vocab(calib, lists_cal)
    print(f"pair vocab {len(pair_vocab)}", flush=True)
    feat = Featurizer(lm, dictionary, freq, pair_vocab)
    n_pair = len(pair_vocab)
    t0 = time.time()
    store_cal = FeatureStore(feat, calib, lists_cal)
    store_valid = FeatureStore(feat, valid, lists_valid)
    print(f"features precomputed in {time.time()-t0:.0f}s", flush=True)

    # ---- 5-fold CV inside calibration ----
    fold_of = np.array([hash(r["id"]) % 5 for r in calib])
    # deterministic fold assignment independent of PYTHONHASHSEED
    import hashlib
    fold_of = np.array([int(hashlib.md5(r["id"].encode()).hexdigest(), 16)
                        % 5 for r in calib])
    variants = [(mode, l2) for mode in ("small", "full", "full_pair")
                for l2 in (0.1, 1.0, 10.0, 100.0)]
    if (HERE / "results.json").exists():
        prev = json.loads((HERE / "results.json").read_text(
            encoding="utf-8"))
        if prev.get("cv"):
            results["cv"] = prev["cv"]
            print("resuming CV from results.json:",
                  list(results["cv"]), flush=True)
    for mode, l2 in variants:
        if f"{mode}_l2{l2}" in results["cv"]:
            continue
        fold_objs, fold_err, fold_clean = [], [], []
        for fold in range(5):
            tr = [i for i in range(len(calib)) if fold_of[i] != fold]
            te = [i for i in range(len(calib)) if fold_of[i] == fold]
            rr = Reranker(mode, l2).fit(store_cal, tr, n_pair)
            te_lists, _ = rr.rerank(store_cal, te, lists_cal)
            m = metrics([calib[i] for i in te], te_lists)
            fold_objs.append(objective(m, m["error_recall50"]))
            fold_err.append(m["error_r1"])
            fold_clean.append(m["clean_false_correction"])
        key = f"{mode}_l2{l2}"
        results["cv"][key] = {
            "objective_mean": float(np.mean(fold_objs)),
            "objective_folds": fold_objs,
            "error_r1_mean": float(np.mean(fold_err)),
            "clean_false_mean": float(np.mean(fold_clean)),
        }
        print(f"CV {key}: obj={np.mean(fold_objs):.4f} "
              f"errR1={np.mean(fold_err):.3f} "
              f"cleanFalse={np.mean(fold_clean):.3f}", flush=True)
        save()

    best_key = max(results["cv"],
                   key=lambda k: results["cv"][k]["objective_mean"])
    best_mode, best_l2 = best_key.rsplit("_l2", 1)
    best_l2 = float(best_l2)
    print(f"selected reranker: {best_key}", flush=True)
    results["selected"] = {"variant": best_key, "mode": best_mode,
                           "l2": best_l2}

    rr = Reranker(best_mode, best_l2).fit(
        store_cal, list(range(len(calib))), n_pair)
    # feature weights (dense part) for the report
    names = ([DENSE_NAMES[i] for i in SMALL_IDX]
             if best_mode == "small" else DENSE_NAMES)
    results["selected"]["dense_weights_standardized"] = {
        n: float(w) for n, w in zip(names, rr.w[:rr.d])}
    if best_mode == "full_pair":
        pair_w = sorted(((float(rr.w[rr.d + i]), str(op))
                         for op, i in pair_vocab.items()),
                        reverse=True)
        results["selected"]["pair_weights_top10"] = pair_w[:10]
        results["selected"]["pair_weights_bottom10"] = pair_w[-10:]

    # ---- calibration / validation with reranker (+ optional gate) ----
    def eval_split(rows, lists, store):
        new_lists, scores = rr.rerank(store, list(range(len(rows))), lists)
        m = metrics(rows, new_lists)
        e = extra_metrics(rows, new_lists)
        # gate recalibrated on calibration reranked lists
        return new_lists, scores, m, e

    cal_new, cal_scores, cal_m, cal_e = eval_split(calib, lists_cal, store_cal)
    # gate trained on calibration reranked lists
    X, y, _ = gate_features(calib, cal_new, dictionary, freq)
    gate_model = fit_logistic(X, y)
    probs_cal = gate_probs_for(calib, cal_new, gate_model, dictionary, freq)
    curve = sweep(calib, cal_new, probs_cal)
    op20 = operating_point(curve, 0.20)
    gate_th = op20["threshold"] if op20 else 0.99
    cal_gated = metrics(calib, cal_new, probs_cal, gate_th)
    print(f"reranked calib errR1={cal_m['error_r1']:.3f} "
          f"cleanFalse={cal_m['clean_false_correction']:.3f} "
          f"R50={cal_m['error_recall50']:.3f} obj="
          f"{objective(cal_m, cal_m['error_recall50']):.4f}; "
          f"+gate@{gate_th} errR1={cal_gated['error_r1']:.3f} "
          f"cleanFalse={cal_gated['clean_false_correction']:.3f} obj="
          f"{objective(cal_gated, cal_m['error_recall50']):.4f}",
          flush=True)

    # decide gate use by calibration objective (pre-registered rule)
    use_gate = objective(cal_gated, cal_m["error_recall50"]) > \
        objective(cal_m, cal_m["error_recall50"])
    results["selected"]["use_gate"] = bool(use_gate)
    results["selected"]["gate_threshold"] = gate_th if use_gate else 0.0
    print(f"use_gate={use_gate} th={gate_th}", flush=True)

    valid_new, valid_scores, valid_m, valid_e = eval_split(
        valid, lists_valid, store_valid)
    probs_valid = gate_probs_for(valid, valid_new, gate_model,
                                 dictionary, freq)
    valid_gated = metrics(valid, valid_new, probs_valid, gate_th)
    print(f"reranked valid errR1={valid_m['error_r1']:.3f} "
          f"cleanFalse={valid_m['clean_false_correction']:.3f}; "
          f"+gate errR1={valid_gated['error_r1']:.3f} "
          f"cleanFalse={valid_gated['clean_false_correction']:.3f}",
          flush=True)

    results["reranked"] = {
        "calibration": {**cal_m, **cal_e,
                        "objective": objective(
                            cal_m, cal_m["error_recall50"])},
        "calibration_gated": {**cal_gated,
                              **extra_metrics(calib, cal_new,
                                              probs_cal, gate_th)},
        "validation": {**valid_m, **valid_e},
        "validation_gated": {**valid_gated,
                             **extra_metrics(valid, valid_new,
                                             probs_valid, gate_th)},
        "gate_curve_calibration": curve,
    }

    # ---- gold-absent slice + confidence ranking (calibration+validation)
    for label, rows, lists, new_lists, scores, probs in (
            ("calibration", calib, lists_cal, cal_new, cal_scores,
             probs_cal),
            ("validation", valid, lists_valid, valid_new, valid_scores,
             probs_valid)):
        base_gate_X, base_y, _ = gate_features(rows, lists, dictionary,
                                               freq)
        # baseline gate model is trained on calibration baseline lists
        results.setdefault("gold_absent", {})[label] = {
            "baseline_pool": gold_absent_slice(rows, lists),
            "reranked_pool_gated": gold_absent_slice(
                rows, new_lists, probs, gate_th),
        }
        # confidence estimators on reranked output
        conf = {}
        conf["reranker_softmax_top1"] = [
            float(np.exp(s.max() - np.logaddexp.reduce(s))) for s in scores]
        conf["margin_top1_top2"] = [
            float(s_sorted[0] - s_sorted[1]) if len(s_sorted) > 1 else 9.9
            for s_sorted in (np.sort(s)[::-1] for s in scores)]
        conf["gate_prob"] = probs
        base_conf = {
            "base_margin_top1_top2": [
                cands[0][1] - (cands[1][1] if len(cands) > 1
                               else cands[0][1] - 5.0) for cands in lists],
            "base_delta_vs_original": [
                cands[0][1] - next((s for c, s in cands
                                    if c == r["input_kana"]),
                                   cands[-1][1] - 5.0)
                for r, cands in zip(rows, lists)],
        }
        rc = {}
        for name, c in conf.items():
            rc[name] = risk_coverage(rows, new_lists, c,
                                     probs if use_gate else None,
                                     gate_th if use_gate else None)
        for name, c in base_conf.items():
            rc[name] = risk_coverage(rows, lists, c)
        results.setdefault("confidence_ranking", {})[label] = rc
        print(f"{label} gold-absent baseline "
              f"{results['gold_absent'][label]['baseline_pool']}; "
              f"AURC " + " ".join(f"{k}={v['aurc']:.4f}"
                                  for k, v in rc.items()), flush=True)
    save()

    # ---- latency: reranker only, single thread, calibration subset ----
    subset_rows, subset_lists = calib[:300], lists_cal[:300]
    t0 = time.perf_counter()
    store_sub = FeatureStore(feat, subset_rows, subset_lists)
    feat_ms = (time.perf_counter() - t0) / len(subset_rows) * 1000
    t0 = time.perf_counter()
    rr.rerank(store_sub, list(range(len(subset_rows))), subset_lists)
    rerank_ms = (time.perf_counter() - t0) / len(subset_rows) * 1000
    corr = make_corrector("v1_baseline", None, lm)
    t0 = time.perf_counter()
    for r in subset_rows:
        corr.correct(r["left_context"], r["input_kana"], top_k=100)
    gen_ms = (time.perf_counter() - t0) / len(subset_rows) * 1000
    results["latency_ms_per_item_single_thread"] = {
        "candidate_generation": gen_ms, "feature_extraction": feat_ms,
        "reranker_scoring": rerank_ms,
        "total": gen_ms + feat_ms + rerank_ms}
    print(f"latency gen={gen_ms:.1f}ms feat={feat_ms:.1f}ms "
          f"rerank={rerank_ms:.1f}ms",
          flush=True)

    # ---- benchmark + real slices ONCE ----
    final_th = gate_th if use_gate else None
    bench_lists = generate(lm, bench, "bench")
    store_bench = FeatureStore(feat, bench, bench_lists)
    bench_new, bench_scores = rr.rerank(
        store_bench, list(range(len(bench))), bench_lists)
    probs_bench = gate_probs_for(bench, bench_new, gate_model,
                                 dictionary, freq)
    bench_base = metrics(bench, bench_lists)
    bench_m = metrics(bench, bench_new, probs_bench if use_gate else None,
                      final_th)
    bench_ungated_new = metrics(bench, bench_new)
    per_type = {}
    for t in sorted({r["error_type"] for r in bench
                     if not r["is_negative"]}):
        idx = [i for i, r in enumerate(bench) if r["error_type"] == t]
        rows_t = [bench[i] for i in idx]
        per_type[t] = {
            "n": len(rows_t),
            "baseline_r1": metrics(
                rows_t, [bench_lists[i] for i in idx])["error_r1"],
            "reranked_r1": metrics(
                rows_t, [bench_new[i] for i in idx],
                [probs_bench[i] for i in idx] if use_gate else None,
                final_th)["error_r1"],
            "recall50_baseline": metrics(
                rows_t, [bench_lists[i] for i in idx])["error_recall50"],
            "recall50_reranked": metrics(
                rows_t, [bench_new[i] for i in idx])["error_recall50"],
        }
    out_final = outputs_of(bench, bench_new,
                           probs_bench if use_gate else None, final_th)
    out_base = outputs_of(bench, bench_lists)
    boot = bootstrap_ci(bench, out_final, out_base)
    results["benchmark_final"] = {
        "baseline_from_same_lists": {**bench_base,
                                     **extra_metrics(bench, bench_lists)},
        "reranked_ungated": bench_ungated_new,
        "final": {**bench_m,
                  **extra_metrics(bench, bench_new,
                                  probs_bench if use_gate else None,
                                  final_th)},
        "per_type": per_type,
        "bootstrap": boot,
        "gold_absent": gold_absent_slice(
            bench, bench_new, probs_bench, gate_th),
    }
    print(f"benchmark baseline overall={bench_base['overall_r1']:.3f} "
          f"err={bench_base['error_r1']:.3f} "
          f"cleanFalse={bench_base['clean_false_correction']:.3f}; "
          f"final overall={bench_m['overall_r1']:.3f} "
          f"err={bench_m['error_r1']:.3f} "
          f"cleanFalse={bench_m['clean_false_correction']:.3f} "
          f"prec={bench_m['correction_precision']:.3f} "
          f"R50={bench_m['error_recall50']:.3f} boot={boot}", flush=True)

    real = {}
    for label, rows in (("jwtd", jwtd), ("ghtc", ghtc)):
        rl = generate(lm, rows, label)
        store_rl = FeatureStore(feat, rows, rl)
        new_rl, _ = rr.rerank(store_rl, list(range(len(rows))), rl)
        probs = gate_probs_for(rows, new_rl, gate_model, dictionary, freq)
        real[label] = {
            "baseline": {**metrics(rows, rl), **extra_metrics(rows, rl)},
            "final": {**metrics(rows, new_rl,
                                probs if use_gate else None, final_th),
                      **extra_metrics(rows, new_rl,
                                      probs if use_gate else None,
                                      final_th)},
            "gold_absent": gold_absent_slice(rows, new_rl, probs, gate_th),
        }
        print(f"{label}: baseline R1={real[label]['baseline']['error_r1']:.3f} "
              f"R50={real[label]['baseline']['error_recall50']:.3f}; "
              f"final R1={real[label]['final']['error_r1']:.3f} "
              f"R50={real[label]['final']['error_recall50']:.3f}",
              flush=True)
    results["real_slices"] = real
    results["elapsed_sec"] = time.time() - t_start
    save()
    if RAW.exists():
        shutil.rmtree(RAW)
        print("deleted raw_tmp", flush=True)
    for cache in HERE.glob("cache_lists_*.json"):
        cache.unlink()
    print("deleted candidate-list caches", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
