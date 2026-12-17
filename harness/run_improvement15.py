#!/usr/bin/env python3
"""Improvement 15: step-2 items from paper_review2 (7 papers).

Order fixed by user:
  1. Error-rate sweep + Baba-Suzuki slices (evaluation only, on
     validation base and on the final benchmark outputs).
  2. Edit-level agreement features (Goto et al. style): support of
     each edit across diverse scoring paths over the candidate pool,
     identity support rate, interactions with estimated error density.
  3. Edit-subset selection (Cao et al. style): proper non-empty
     subsets of edits of top pool candidates are added as candidates
     (empty subset = identity, already in pool), with subset /
     symmetric-comparison features; hard-negative training variant
     upweights clean rows in the reranker loss.

Base = improvement14 condition B (publishable-data LM + adjacent-tap
tier cost 2.0 + phonetic tier cost 2.4 pool + discriminative reranker
full_pair, L2=1.0). Selection by 5-fold CV inside OOD calibration
only; validation = check; benchmark + real slices ONCE with the
single selected condition. Pareto criterion: clean false correction
not increased while error R@1 rises.
Licences as improvement10/11/12/14 (publishable only). Raw data /
caches deleted at end. Requires pykakasi (improvement10 loaders).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import shutil
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = HERE / "raw_tmp"
for p in ("training", "combined", "improvement2", "improvement3",
          "improvement10", "improvement11", "improvement12",
          "improvement13", "improvement14"):
    sys.path.insert(0, str(ROOT / p))
sys.path.insert(0, str(ROOT))
from corrector import load_rows  # noqa: E402
from run_improvement3 import FROZEN, metrics, lev, KANA_INFO  # noqa: E402
import run_improvement10 as imp10  # noqa: E402
import run_improvement11 as imp11  # noqa: E402
import run_improvement12 as p1  # noqa: E402
import run_improvement12_combos as combos  # noqa: E402
import run_improvement13 as imp13  # noqa: E402
import run_improvement14 as imp14  # noqa: E402

imp10.RAW = RAW
imp11.RAW = RAW
imp14.RAW = RAW
RNG = np.random.default_rng(20261217)
GEN_KWARGS = {"adj_cost": 2.0, "phonetic_cost": 2.4}
IMP14_OVERALL = 0.6475365457498646
IMP14_ERROR_R1 = 0.5797385620915033
IMP14_CLEAN_FALSE = 0.025236593059936908


# ---------- positional alignment ----------
def align_ops_pos(a, b):
    """Edit ops from a to b with input positions:
    ('sub', i, x, y) / ('del', i, x) / ('ins', i, y) where ins is
    inserted before a[i] (i may == len(a))."""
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
                ops.append(("sub", i - 1, a[i - 1], b[j - 1]))
            i, j = i - 1, j - 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, a[i - 1]))
            i -= 1
        else:
            ops.append(("ins", i, b[j - 1]))
            j -= 1
    return ops[::-1]


def apply_subset(inp, ops, keep):
    """Apply the subset of positional ops indexed by `keep` to inp."""
    keep = set(keep)
    ins_at = defaultdict(list)
    sub_at, del_at = {}, set()
    for idx, op in enumerate(ops):
        if idx not in keep:
            continue
        if op[0] == "ins":
            ins_at[op[1]].append(op[2])
        elif op[0] == "sub":
            sub_at[op[1]] = op[3]
        else:
            del_at.add(op[1])
    out = []
    for i, ch in enumerate(inp):
        out.extend(ins_at.get(i, []))
        if i in del_at:
            continue
        out.append(sub_at.get(i, ch))
    out.extend(ins_at.get(len(inp), []))
    return "".join(out)


def expand_subsets(row, cands, max_parent=10, max_new=30):
    """Cao-style: add proper non-empty edit subsets of top candidates.
    Empty subset = identity (already in pool). New candidate score is
    interpolated between identity and parent score by subset fraction;
    third element records the fraction (-1 for original pool rows)."""
    inp = row["input_kana"]
    existing = {c for c, *_ in cands}
    orig_score = next((s for c, s, *_ in cands if c == inp),
                      cands[-1][1] - 5.0)
    new = {}
    for cand, score, *_ in cands[:max_parent]:
        if cand == inp:
            continue
        ops = align_ops_pos(inp, cand)
        if not 2 <= len(ops) <= 4:
            continue
        for k in range(1, len(ops)):
            for keep in itertools.combinations(range(len(ops)), k):
                s = apply_subset(inp, ops, keep)
                if not s or s in existing:
                    continue
                frac = k / len(ops)
                sc = orig_score + (score - orig_score) * frac
                if s not in new or sc > new[s][0]:
                    new[s] = (sc, frac)
    added = sorted(new.items(), key=lambda kv: -kv[1][0])[:max_new]
    return ([[c, s, -1.0] for c, s, *_ in cands]
            + [[c, sc, frac] for c, (sc, frac) in added])


# ---------- featurizer with agreement / subset blocks ----------
class Featurizer15(imp14.FeaturizerX):
    def __init__(self, lm, dictionary, freq, pair_vocab,
                 agree=False, subset=False):
        super().__init__(lm, dictionary, freq, pair_vocab, extra=False)
        self.agree = agree
        self.subset = subset

    def row_features(self, row, cands):
        inp = row["input_kana"]
        left = self.left_reading(row)
        top1_score = cands[0][1]
        orig_score = next((s for c, s, *_ in cands if c == inp),
                          cands[-1][1] - 5.0)
        lm_orig = self.lm.score(left, inp)
        lm_orig_pc = lm_orig / max(1, len(inp))
        orig_in_dict = 1.0 if inp in self.dictionary else 0.0
        orig_logfreq = math.log1p(self.freq.get(inp, 0))
        lm_scores = [self.lm.score(left, c) for c, *_ in cands]
        pos_ops = [align_ops_pos(inp, c) for c, *_ in cands]
        top1_nedits = len(pos_ops[0])

        # --- Goto-style agreement: diverse scoring paths vote ---
        support = Counter()
        identity_support = 0.0
        pool_support = Counter()
        pool_identity = 0.0
        if self.agree:
            lev_d = [lev(inp, c) for c, *_ in cands]
            scorers = [
                [s for _c, s, *_ in cands],                       # base
                [lm / max(1, len(c)) for (c, *_), lm
                 in zip(cands, lm_scores)],                       # LM/char
                [s - 3.0 * d for (_c, s, *_), d
                 in zip(cands, lev_d)],                           # channel-ish
                [lm + 2.0 * (c in self.dictionary)
                 + math.log1p(self.freq.get(c, 0))
                 for (c, *_), lm in zip(cands, lm_scores)],      # dict/freq
            ]
            for sc in scorers:
                order = np.argsort(-np.array(sc))[:5]
                wts = np.array([1.0 / math.log2(r + 2)
                                for r in range(len(order))])
                wts = wts / wts.sum()
                for j, w in zip(order, wts):
                    if cands[j][0] == inp:
                        identity_support += w / len(scorers)
                    for op in pos_ops[j]:
                        support[op] += w / len(scorers)
            # pool-weighted support (softmax over top-20 base scores)
            top = cands[:20]
            mx = max(s for _c, s, *_ in top)
            ws = np.exp(np.array([s - mx for _c, s, *_ in top]))
            ws = ws / ws.sum()
            for j, w in enumerate(ws):
                if top[j][0] == inp:
                    pool_identity = float(w)
                for op in pos_ops[j]:
                    pool_support[op] += float(w)

        X, pair_idx = [], []
        for rank, (cand_entry, lm_s, ops) in enumerate(
                zip(cands, lm_scores, pos_ops), 1):
            cand, score = cand_entry[0], cand_entry[1]
            subset_frac = cand_entry[2] if len(cand_entry) > 2 else -1.0
            oc = Counter()
            prev = ""
            for op in imp13.align_ops(inp, cand):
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
            lm_pc = lm_s / max(1, len(cand))
            ident = 1.0 if cand == inp else 0.0
            in_dict = 1.0 if cand in self.dictionary else 0.0
            logfreq = math.log1p(self.freq.get(cand, 0))
            f = [score, score - orig_score, score - top1_score,
                 math.log(rank), lm_pc,
                 (lm_s - lm_orig) / max(1, len(inp)), ident,
                 lev(inp, cand), len(cand) - len(inp), len(cand),
                 in_dict, logfreq] + \
                [float(oc.get(t, 0)) for t in imp13.OP_TYPES]
            if self.agree:
                sup = [support.get(op, 0.0) for op in ops]
                psup = [pool_support.get(op, 0.0) for op in ops]
                mean_sup = float(np.mean(sup)) if sup else identity_support
                min_sup = float(np.min(sup)) if sup else identity_support
                max_sup = float(np.max(sup)) if sup else identity_support
                mean_psup = float(np.mean(psup)) if psup else pool_identity
                err_density = 1.0 - identity_support
                f += [
                    mean_sup, min_sup, max_sup, mean_psup,
                    identity_support, pool_identity,
                    ident * identity_support,
                    (1 - ident) * identity_support,
                    len(ops) * identity_support,
                    mean_sup - identity_support,
                    mean_sup * err_density,
                    err_density,
                ]
            if self.subset:
                f += [
                    1.0 if subset_frac >= 0 else 0.0,
                    max(subset_frac, 0.0),
                    float(len(ops)),
                    float(len(ops) ** 2),
                    abs(len(cand) - len(inp)),
                    abs(lm_pc - lm_orig_pc),
                    in_dict * orig_in_dict,
                    in_dict - orig_in_dict,
                    logfreq - orig_logfreq,
                    float(len(ops) - top1_nedits),
                    abs(len(ops) - top1_nedits),
                    (1 - ident) * orig_in_dict,
                ]
            X.append(f)
            pair_idx.append([self.pair_vocab[op]
                             for op in imp13.align_ops(inp, cand)
                             if op in self.pair_vocab])
        return np.array(X), pair_idx


AGREE_NAMES = ["edit_support_mean", "edit_support_min",
               "edit_support_max", "pool_support_mean",
               "identity_support", "pool_identity",
               "ident_x_id_support", "nonident_x_id_support",
               "nedits_x_id_support", "support_minus_identity",
               "support_x_err_density", "err_density"]
SUBSET_NAMES = ["is_subset_generated", "subset_fraction", "n_edits",
                "n_edits_sq", "abs_len_diff", "abs_lmpc_diff",
                "both_in_dict", "in_dict_diff", "logfreq_diff",
                "nedits_diff_top1", "abs_nedits_diff_top1",
                "nonident_x_orig_dict"]


# ---------- reranker with optional clean-row upweighting ----------
class WeightedReranker(imp13.Reranker):
    def fit(self, store, row_idx, n_pair=0, row_weights=None):
        if row_weights is None:
            return super().fit(store, row_idx, n_pair)
        from scipy.optimize import minimize
        Xd, Xp, starts, gold_pos = self._matrix(store, row_idx, n_pair)
        self.mu, self.sd = Xd.mean(0), Xd.std(0) + 1e-9
        Xs = (Xd - self.mu) / self.sd
        d = Xs.shape[1]
        seg = np.repeat(np.arange(len(row_idx)),
                        [len(store.Xs[i]) for i in row_idx])
        gold_seg = seg[gold_pos]
        keep = np.isin(seg, gold_seg)
        remap = {s: i for i, s in enumerate(gold_seg)}
        seg_k = np.array([remap[s] for s in seg[keep]])
        Xs_k = Xs[keep]
        Xp_k = Xp[keep] if Xp is not None else None
        gold_k = np.searchsorted(np.where(keep)[0], gold_pos)
        # weight per kept segment, normalised to mean 1
        w_seg = np.array([row_weights[row_idx[s]] for s in gold_seg],
                         dtype=float)
        w_seg = w_seg / w_seg.mean()
        n_rows = len(gold_pos)

        def loss_grad(w):
            s = Xs_k @ w[:d]
            if Xp_k is not None:
                s = s + Xp_k @ w[d:]
            mx = np.full(n_rows, -np.inf)
            np.maximum.at(mx, seg_k, s)
            e = np.exp(s - mx[seg_k])
            denom = np.bincount(seg_k, weights=e, minlength=n_rows)
            p = e / denom[seg_k]
            per_row = -(s[gold_k] - mx - np.log(denom))
            loss = float(np.mean(w_seg * per_row)) \
                + self.l2 / (2 * n_rows) * float(w @ w)
            p[gold_k] -= 1.0
            p = p * w_seg[seg_k] / n_rows
            grad = np.empty_like(w)
            grad[:d] = Xs_k.T @ p
            if Xp_k is not None:
                grad[d:] = Xp_k.T @ p
            grad += self.l2 / n_rows * w
            return loss, grad

        w0 = np.zeros(d + (n_pair if self.mode == "full_pair" else 0))
        w0[0] = self.sd[0]
        res = minimize(loss_grad, w0, jac=True, method="L-BFGS-B",
                       options={"maxiter": 300})
        self.w, self.d = res.x, d
        self.train_loss = float(res.fun)
        return self



class Store15:
    """imp14.Store variant tolerating 3-element candidate entries
    (subset fraction as third element)."""

    def __init__(self, feat, rows, lists):
        with Pool(4, initializer=imp14._init_feat, initargs=(feat,)) as pool:
            out = pool.map(imp14._feat_one, list(zip(rows, lists)),
                           chunksize=16)
        self.Xs = [o[0] for o in out]
        self.pairs = [o[1] for o in out]
        self.gold = [next((i for i, entry in enumerate(cands)
                           if entry[0] == r["intended_reading"]), -1)
                     for r, cands in zip(rows, lists)]


# ---------- step 1: sweep + slices ----------
def error_rate_sweep(rows, lists):
    """EDMSpell-style: vary clean share; report overall R@1,
    correction precision, attempt rate as functions of clean share.
    Also identity-margin threshold sweep on reranked scores."""
    out = imp13.outputs_of(rows, lists)
    err = [(r, o) for r, o in zip(rows, out) if not r["is_negative"]]
    clean = [(r, o) for r, o in zip(rows, out) if r["is_negative"]]

    def frac(pairs, pred):
        return sum(1 for p in pairs if pred(p)) / len(pairs) if pairs else 0.0

    err_r1 = frac(err, lambda p: p[1] == p[0]["intended_reading"])
    clean_r1 = frac(clean, lambda p: p[1] == p[0]["intended_reading"])
    cc_err = frac(err, lambda p: p[1] == p[0]["intended_reading"]
                  and p[1] != p[0]["input_kana"])
    cw_err = frac(err, lambda p: p[1] != p[0]["intended_reading"]
                  and p[1] != p[0]["input_kana"])
    att_err = frac(err, lambda p: p[1] != p[0]["input_kana"])
    false_clean = frac(clean, lambda p: p[1] != p[0]["input_kana"])
    sweep = []
    for share in (0.0, 0.1, 0.3, 0.5, 0.7, 0.8, 0.895, 0.9, 0.95, 0.99):
        tp = (1 - share) * cc_err
        changed = (1 - share) * (cc_err + cw_err) + share * false_clean
        sweep.append({
            "clean_share": share,
            "overall_r1": share * clean_r1 + (1 - share) * err_r1,
            "correction_precision": tp / changed if changed else None,
            "attempt_rate": (1 - share) * att_err + share * false_clean,
            "clean_false_correction": false_clean,
            "error_r1": err_r1,
        })
    # identity-margin threshold sweep (tau on top1 - identity score)
    margins = []
    for r, cands in zip(rows, lists):
        top1, top1_s = cands[0][0], cands[0][1]
        ident_s = next((s for c, s, *_ in cands
                        if c == r["input_kana"]), None)
        margins.append((top1, top1_s - ident_s
                        if ident_s is not None else 99.0))
    tau_sweep = []
    for tau in (-1.0, -0.5, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
        outs = [top1 if (top1 == r["input_kana"] or m >= tau)
                else r["input_kana"]
                for r, (top1, m) in zip(rows, margins)]
        e = [(r, o) for r, o in zip(rows, outs) if not r["is_negative"]]
        c = [(r, o) for r, o in zip(rows, outs) if r["is_negative"]]
        tau_sweep.append({
            "tau": tau,
            "error_r1": frac(e, lambda p: p[1] == p[0]["intended_reading"]),
            "clean_false_correction":
                frac(c, lambda p: p[1] != p[0]["input_kana"]),
            "overall_r1": frac(list(zip(rows, outs)),
                               lambda p: p[1] == p[0]["intended_reading"]),
        })
    return {"clean_share_sweep": sweep, "identity_margin_tau_sweep": tau_sweep,
            "error_r1": err_r1, "clean_r1": clean_r1}


def slice_labels(row):
    """Baba-Suzuki derived slices for an error row (gold edit)."""
    inp, gold = row["input_kana"], row["intended_reading"]
    labels = []
    ops = align_ops_pos(inp, gold)
    subs = [op for op in ops if op[0] == "sub"]
    # vowel preserved: same direction (vowel), different key (consonant)
    # consonant preserved: same key, different direction
    for _t, _i, x, y in subs:
        ix, iy = KANA_INFO.get(x), KANA_INFO.get(y)
        if ix and iy:
            if ix["direction"] == iy["direction"] and ix["key"] != iy["key"]:
                labels.append("vowel_preserved_sub")
            if ix["key"] == iy["key"] and ix["direction"] != iy["direction"]:
                labels.append("consonant_preserved_sub")
    # adjacent kana swap (transposition of neighbours)
    if len(inp) == len(gold):
        diffs = [i for i, (a, b) in enumerate(zip(inp, gold)) if a != b]
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1 and \
                inp[diffs[0]] == gold[diffs[1]] and \
                inp[diffs[1]] == gold[diffs[0]]:
            labels.append("adjacent_kana_swap")
        # anticipation: observed char equals next intended char
        # perseveration: observed char equals previous intended char
        for i in diffs:
            if i + 1 < len(gold) and inp[i] == gold[i + 1]:
                labels.append("anticipation")
            if i - 1 >= 0 and inp[i] == gold[i - 1]:
                labels.append("perseveration")
    # duplication: doubled char in input not in gold, or missing double
    if any(inp[i] == inp[i - 1] for i in range(1, len(inp))) and \
            len(inp) > len(gold):
        labels.append("duplication_extra")
    if any(gold[i] == gold[i - 1] for i in range(1, len(gold))) and \
            len(gold) > len(inp):
        labels.append("duplication_missing")
    # position of first gold edit
    if ops:
        pos = ops[0][1]
        rel = pos / max(1, len(inp))
        labels.append("pos_first" if pos == 0 else
                      "pos_last" if pos >= len(inp) - 1 else
                      "pos_early" if rel < 0.34 else
                      "pos_mid" if rel < 0.67 else "pos_late")
    return labels


def slice_eval(rows, lists):
    out = imp13.outputs_of(rows, lists)
    groups = defaultdict(list)
    for r, o in zip(rows, out):
        if r["is_negative"]:
            continue
        for lab in set(slice_labels(r)):
            groups[lab].append((r, o))
    res = {}
    for lab in sorted(groups):
        pairs = groups[lab]
        res[lab] = {
            "n": len(pairs),
            "error_r1": sum(o == r["intended_reading"]
                            for r, o in pairs) / len(pairs),
            "unchanged_rate": sum(o == r["input_kana"]
                                  for r, o in pairs) / len(pairs),
            "harmful_rate": sum(
                lev(o, r["intended_reading"])
                > lev(r["input_kana"], r["intended_reading"])
                for r, o in pairs) / len(pairs),
        }
    return res


# ---------- shared helpers ----------
def objective(m):
    return 0.5 * m["error_r1"] + 0.5 * m["clean_r1"] \
        + 0.25 * m["error_recall50"]


def summarise(rows, lists):
    m = metrics(rows, lists)
    return {**m, **imp13.extra_metrics(rows, lists),
            "objective": objective(m)}


def bootstrap(rows, out, n_boot=4000):
    gold = np.array([r["intended_reading"] for r in rows])
    a = np.array([o == g for o, g in zip(out, gold)], dtype=float)
    err = np.array([not r["is_negative"] for r in rows])
    clean = ~err
    idx = RNG.integers(0, len(rows), size=(n_boot, len(rows)))
    means = a[idx].mean(1)
    ei, ci = np.where(err)[0], np.where(clean)[0]
    e_idx = ei[RNG.integers(0, len(ei), size=(n_boot, len(ei)))]
    c_idx = ci[RNG.integers(0, len(ci), size=(n_boot, len(ci)))]
    e_means = a[e_idx].mean(1)
    c_false = 1.0 - a[c_idx].mean(1)
    return {
        "overall_r1": float(a.mean()),
        "ci95": [float(np.percentile(means, 2.5)),
                 float(np.percentile(means, 97.5))],
        "p_gt_imp14_64p8": float((means > IMP14_OVERALL).mean()),
        "error_r1": float(a[err].mean()),
        "error_r1_ci95": [float(np.percentile(e_means, 2.5)),
                          float(np.percentile(e_means, 97.5))],
        "p_error_gt_imp14_58p0": float((e_means > IMP14_ERROR_R1).mean()),
        "clean_false": float(1 - a[clean].mean()),
        "clean_false_ci95": [float(np.percentile(c_false, 2.5)),
                             float(np.percentile(c_false, 97.5))],
        "p_clean_false_le_imp14_2p5":
            float((c_false <= IMP14_CLEAN_FALSE).mean()),
    }


CONDITIONS = {
    # name: (agree, subset_expand, clean_weight)
    "base": (False, False, 1.0),
    "agree": (True, False, 1.0),
    "subset": (False, True, 1.0),
    "subset_hn2": (False, True, 2.0),
    "subset_hn4": (False, True, 4.0),
    "agree_subset_hn2": (True, True, 2.0),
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

    data, dictionary, freq, data_stats = imp14.load_data(train, bench, ood)
    print("data rows", data_stats, flush=True)
    lm = imp14.build_lm(data, True, calib, valid)

    results = {
        "protocol": {
            "base": "improvement14 B (publishable LM + adj-tap 2.0 + "
                    "phonetic 2.4 pool + reranker full_pair L2=1.0)",
            "conditions": {k: {"agree": v[0], "subset_expand": v[1],
                               "clean_weight": v[2]}
                           for k, v in CONDITIONS.items()},
            "selection": "5-fold CV inside OOD calibration, objective "
                         "0.5*error_r1+0.5*clean_r1+0.25*recall50; "
                         "validation check; benchmark+real slices "
                         "ONCE with selected condition; Pareto check "
                         "vs imp14 (clean false 2.5%, error R@1 58.0%)",
            "step1": "error-rate (clean-share) sweep + identity-margin "
                     "tau sweep + Baba-Suzuki slices on validation "
                     "base and final benchmark outputs",
            "licences": "as improvement10/11/12/14 (publishable only)",
        },
        "data_rows": data_stats, "conditions": {}}
    out_path = HERE / "results.json"

    def save():
        out_path.write_text(json.dumps(results, ensure_ascii=False,
                                       indent=2), encoding="utf-8")

    lists_cal = imp14.generate(lm, GEN_KWARGS, calib, "calib")
    lists_valid = imp14.generate(lm, GEN_KWARGS, valid, "valid")
    vocab = imp14.build_pair_vocab(calib, lists_cal)
    print(f"pair vocab {len(vocab)}", flush=True)
    fold_of = np.array([int(hashlib.md5(r["id"].encode()).hexdigest(),
                            16) % 5 for r in calib])
    clean_w_cal = np.array([1.0] * len(calib))

    stores = {}
    for name, (agree, subset, clean_w) in CONDITIONS.items():
        cal_lists = [expand_subsets(r, c) for r, c in zip(calib, lists_cal)] \
            if subset else lists_cal
        valid_lists = [expand_subsets(r, c)
                       for r, c in zip(valid, lists_valid)] \
            if subset else lists_valid
        if subset:
            n_new = np.mean([len(a) - len(b) for a, b
                             in zip(cal_lists, lists_cal)])
            print(f"{name}: subset expansion +{n_new:.1f} cands/row calib",
                  flush=True)
        feat = Featurizer15(lm, dictionary, freq, vocab,
                            agree=agree, subset=subset)
        t0 = time.time()
        store_cal = Store15(feat, calib, cal_lists)
        store_valid = Store15(feat, valid, valid_lists)
        stores[name] = (store_cal, store_valid, feat, cal_lists,
                        valid_lists)
        print(f"{name} features {time.time()-t0:.0f}s", flush=True)

        weights = np.where([r["is_negative"] for r in calib],
                           clean_w, 1.0)
        fold_objs, fold_err, fold_clean, fold_rec = [], [], [], []
        for fold in range(5):
            tr = [i for i in range(len(calib)) if fold_of[i] != fold]
            te = [i for i in range(len(calib)) if fold_of[i] == fold]
            rr = WeightedReranker("full_pair", 1.0).fit(
                store_cal, tr, len(vocab),
                row_weights=weights if clean_w != 1.0 else None)
            te_lists, _ = rr.rerank(store_cal, te, cal_lists)
            m = metrics([calib[i] for i in te], te_lists)
            fold_objs.append(objective(m))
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
        }
        rr = WeightedReranker("full_pair", 1.0).fit(
            store_cal, list(range(len(calib))), len(vocab),
            row_weights=weights if clean_w != 1.0 else None)
        valid_new, _ = rr.rerank(store_valid, list(range(len(valid))),
                                 valid_lists)
        cond["reranked_validation"] = summarise(valid, valid_new)
        cond["yokoyama_validation"] = imp14.yokoyama_eval(valid, valid_new)
        names = imp13.DENSE_NAMES + (AGREE_NAMES if agree else []) \
            + (SUBSET_NAMES if subset else [])
        cond["dense_weights_standardized"] = {
            n: float(w) for n, w in zip(names, rr.w[:rr.d])}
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
        if name == "base":
            # step 1 on validation base outputs
            results["step1_validation_base"] = {
                "sweep": error_rate_sweep(valid, valid_new),
                "slices": slice_eval(valid, valid_new),
            }
            save()

    selected = max(results["conditions"],
                   key=lambda k: results["conditions"][k]["cv_objective"])
    results["selected"] = selected
    print(f"selected: {selected}", flush=True)
    save()

    # ---- final: selected condition, benchmark + real slices ONCE ----
    agree, subset, clean_w = CONDITIONS[selected]
    store_cal, _sv, feat, cal_lists, _vl = stores[selected]
    weights = np.where([r["is_negative"] for r in calib], clean_w, 1.0)
    rr = WeightedReranker("full_pair", 1.0).fit(
        store_cal, list(range(len(calib))), len(vocab),
        row_weights=weights if clean_w != 1.0 else None)

    # latency single thread on calibration subset (selected config)
    subset_rows = calib[:300]
    corr = combos.PhoneticAdjCorrector(lm, **FROZEN, **GEN_KWARGS)
    t0 = time.perf_counter()
    sub_lists = [corr.correct(r["left_context"], r["input_kana"],
                              top_k=100) for r in subset_rows]
    gen_ms = (time.perf_counter() - t0) / len(subset_rows) * 1000
    sub_lists = [[[c, s] for c, s in lst] for lst in sub_lists]
    t0 = time.perf_counter()
    if subset:
        sub_lists = [expand_subsets(r, c)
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

    bench_lists = imp14.generate(lm, GEN_KWARGS, bench, "bench")
    if subset:
        bench_lists = [expand_subsets(r, c)
                       for r, c in zip(bench, bench_lists)]
    store_bench = Store15(feat, bench, bench_lists)
    bench_new, _ = rr.rerank(store_bench, list(range(len(bench))),
                             bench_lists)
    bench_final = summarise(bench, bench_new)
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
        "bootstrap_vs_imp14": bootstrap(bench, out_final),
        "gold_absent": imp13.gold_absent_slice(bench, bench_new),
        "step1_sweep": error_rate_sweep(bench, bench_new),
        "step1_slices": slice_eval(bench, bench_new),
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
        rl = imp14.generate(lm, GEN_KWARGS, rows, label)
        if subset:
            rl = [expand_subsets(r, c) for r, c in zip(rows, rl)]
        store_rl = Store15(feat, rows, rl)
        new_rl, _ = rr.rerank(store_rl, list(range(len(rows))), rl)
        real[label] = {"final": summarise(rows, new_rl)}
        print(f"{label}: final R1={real[label]['final']['error_r1']:.3f} "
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
