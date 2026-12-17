#!/usr/bin/env python3
"""Improvement 12: adjacent-key-tap generation-hole countermeasures.

Base = improvement10 best (Tatoeba full w0.6 + mitsume big w0.3 +
Flick HP w0.3 + SNOW full w0.6 + Common Voice w1.5, v1 corrector,
gate threshold 0.0; benchmark overall 56.3%, error 48.1%, clean
false 4.1%, adjacent_key_tap R@1 8.9% / Recall@50 25.0%).

The hole: intended direction char, observed = centre tap of a
neighbouring key. v1 substitution offers same-key directions and
neighbouring centres, but not neighbouring direction chars, so the
intended char is structurally ungenerable in one substitution.
improvement2 v2 added this plus other-direction + modifier
composition + cheaper transposition/insertion and lost to candidate
congestion; improvement7 re-evaluated v2 under a natural LM and it
still lost (Recall@50 up, R@1 and clean false worse).

Here the adjacent-tap operation is isolated (v1 otherwise unchanged)
and tried as a low-trust tier in several designs:
  B  in-beam, channel-cost grid (cost learning on calibration)
  F  in-beam with at most one adjacent-tap edit per candidate
  D  in-beam + beam group cap / pool diversity (congestion control)
  G  in-beam + modifier composition on adjacent candidates only
  C  two-stage merge: v1 pool untouched, adjacent-only candidates
     enter with score penalty grid
  E  gate with an adjacent-tap-proposal origin feature, recalibrated
Gate is refit per condition on calibration; operating point
clean-false<=20% as before. Selection objective (improvement3):
0.5*gated error R@1 + 0.5*gated clean R@1 + 0.25*ungated Recall@50,
on OOD calibration only. Validation is a check. Benchmark + real
slices once at the end, only if a new design is selected (if the
reference wins, its benchmark numbers are improvement10's and are
not re-measured).

Licences as improvement10. Raw downloads in raw_tmp/, deleted at end.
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
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "combined"))
sys.path.insert(0, str(ROOT / "improvement2"))
sys.path.insert(0, str(ROOT / "improvement3"))
sys.path.insert(0, str(ROOT / "improvement10"))
sys.path.insert(0, str(ROOT))
from corrector import (  # noqa: E402
    ADD_MODIFIER, KANA_INFO, KEYS, load_rows, substitution_candidates)
from corrector_v2 import CorrectorV2  # noqa: E402
from run_combined import WeightedCharLM  # noqa: E402
from run_improvement3 import (  # noqa: E402
    FROZEN, fit_logistic, gate_features, gate_probs_for, metrics,
    operating_point, predict_logistic, sweep)
import run_improvement10 as imp10  # noqa: E402

imp10.RAW = RAW  # data loaders write into our raw_tmp, not improvement10's


def adj_tap_chars(observed):
    """Direction chars of neighbouring keys, when observed is a centre tap."""
    info = KANA_INFO.get(observed)
    if not info or info["direction"] != "center":
        return []
    out = []
    for _key, (x, y, dirs) in KEYS.items():
        if abs(x - info["x"]) + abs(y - info["y"]) == 1:
            out += [ch for d, ch in dirs.items() if d != "center"]
    return out


class AdjTapCorrector(CorrectorV2):
    """v1 channel + isolated adjacent-tap substitution (low-trust tier)."""

    def __init__(self, lm, adj_cost=None, max_adj=None, compose_adj=False,
                 **kwargs):
        super().__init__(lm, compose=False, **kwargs)
        self.adj_cost = adj_cost
        self.max_adj = max_adj
        self.compose_adj = compose_adj
        self._adj_cache = {}

    def _adj_set(self, ch):
        if ch not in self._adj_cache:
            s = set(adj_tap_chars(ch))
            if self.compose_adj:
                extra = set()
                for c in s:
                    extra |= set(ADD_MODIFIER.get(c, []))
                s |= extra
            self._adj_cache[ch] = s
        return self._adj_cache[ch]

    def _subs(self, ch):
        if ch not in self._sub_cache:
            seen = dict(substitution_candidates(ch))
            if self.adj_cost is not None:
                for cand in adj_tap_chars(ch):
                    if cand not in seen or self.adj_cost < seen[cand]:
                        seen[cand] = self.adj_cost
                    if self.compose_adj:
                        for mod in ADD_MODIFIER.get(cand, []):
                            c = self.adj_cost + 0.7
                            if mod not in seen or c < seen[mod]:
                                seen[mod] = c
            self._sub_cache[ch] = list(seen.items())
        return self._sub_cache[ch]

    def correct(self, left_context, input_kana, top_k=10):
        left_reading = self.lm.left_reading.get(left_context, "")
        n = len(input_kana)
        init_ctx = ("\x02" * (self.lm.order - 1)
                    + (left_reading + "\x04" if left_reading else ""))
        # state: score, i, out, channel_cost, edits, inserts, adj_used
        beam = [(0.0, 0, "", 0.0, 0, 0, 0)]
        finished = []
        for _step in range(n + 4):
            nxt = {}
            for score, i, out, cost, edits, inserts, adj_used in beam:
                ctx = init_ctx + out
                if i >= n:
                    finished.append((
                        score + self.lm_weight * self._lp(ctx, "\x03"),
                        out, cost))
                    if edits < self.max_edits and inserts < 2:
                        for ch, icost in self.insert_costs.items():
                            if cost + icost <= self.max_cost:
                                finished.append((
                                    score + self.lm_weight * (
                                        self._lp(ctx, ch)
                                        + self._lp(ctx + ch, "\x03")),
                                    out + ch, cost + icost))
                    continue

                def push(ni, nout, add_cost, add_edits, n_inserts,
                         n_adj, emitted):
                    ncost = cost + add_cost
                    if ncost > self.max_cost \
                            or edits + add_edits > self.max_edits:
                        return
                    if self.max_adj is not None and n_adj > self.max_adj:
                        return
                    s, c = score, ctx
                    for ch in emitted:
                        s += (self.lm_weight * self._lp(c, ch)
                              + self.length_bonus)
                        c += ch
                    s -= self.cost_scale * add_cost
                    key = (ni, nout, n_adj)
                    if key not in nxt or s > nxt[key][0]:
                        nxt[key] = (s, ni, nout, ncost, edits + add_edits,
                                    n_inserts, n_adj)

                obs = input_kana[i]
                push(i + 1, out + obs, 0.0, 0, inserts, adj_used, obs)
                if edits < self.max_edits:
                    adj_set = self._adj_set(obs) \
                        if self.adj_cost is not None else ()
                    for cand, scost in self._subs(obs):
                        push(i + 1, out + cand, scost, 1, inserts,
                             adj_used + (1 if cand in adj_set else 0), cand)
                    dcost = 1.8 if (out and out[-1] == obs) else 3.5
                    push(i + 1, out, dcost, 1, inserts, adj_used, "")
                    if inserts < 2:
                        for ch, icost in self.insert_costs.items():
                            if not out or out[-1] != ch:
                                push(i, out + ch, icost, 1, inserts + 1,
                                     adj_used, ch)
                    if i + 1 < n and input_kana[i + 1] != obs:
                        pair = input_kana[i + 1] + obs
                        push(i + 2, out + pair, self.transposition_cost,
                             1, inserts, adj_used, pair)
            if not nxt:
                break
            ordered = sorted(nxt.values(), reverse=True)
            if self.beam_group_cap < 1.0:
                cap = max(4, int(self.beam_width * self.beam_group_cap))
                counts, beam, rest = {}, [], []
                for st in ordered:
                    group = (st[1], st[4])
                    if counts.get(group, 0) < cap:
                        beam.append(st)
                        counts[group] = counts.get(group, 0) + 1
                    else:
                        rest.append(st)
                    if len(beam) >= self.beam_width:
                        break
                if len(beam) < self.beam_width:
                    beam.extend(rest[:self.beam_width - len(beam)])
            else:
                beam = ordered[:self.beam_width]
        for score, i, out, cost, edits, inserts, adj_used in beam:
            if i >= n:
                finished.append((
                    score + self.lm_weight
                    * self._lp(init_ctx + out, "\x03"), out, cost))
        best = {}
        for score, out, cost in finished:
            if out and (out not in best or score > best[out]):
                best[out] = score
        orig_score = (self.lm_weight * self.lm.score(left_reading, input_kana)
                      + self.length_bonus * len(input_kana))
        if input_kana not in best or orig_score > best[input_kana]:
            best[input_kana] = orig_score
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        if self.pool_diversity_lambda > 0 and len(ranked) > top_k:
            ranked = self._diversify(ranked[:300], top_k)
        return ranked[:top_k]


# design name -> corrector kwargs (adj_cost None = v1 reference)
DESIGNS = {
    "ref_v1": {},
    "adj16": {"adj_cost": 1.6},
    "adj20": {"adj_cost": 2.0},
    "adj24": {"adj_cost": 2.4},
    "adj28": {"adj_cost": 2.8},
    "adj32": {"adj_cost": 3.2},
    "adj36": {"adj_cost": 3.6},
    "adj20_max1": {"adj_cost": 2.0, "max_adj": 1},
    "adj24_max1": {"adj_cost": 2.4, "max_adj": 1},
    "adj24_cap05": {"adj_cost": 2.4, "beam_group_cap": 0.5},
    "adj24_div2": {"adj_cost": 2.4, "pool_diversity_lambda": 2.0},
    "adj24_compose": {"adj_cost": 2.4, "compose_adj": True},
}
MERGE_PENALTIES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]

_LM = None
_CORRECTOR = None


def _init_worker(lm, kwargs):
    global _LM, _CORRECTOR
    _LM = lm
    _CORRECTOR = AdjTapCorrector(lm, **FROZEN, **kwargs)


def _gen(row):
    return _CORRECTOR.correct(row["left_context"], row["input_kana"],
                              top_k=100)


def generate(lm, name, rows, tag):
    RAW.mkdir(exist_ok=True)
    cache = RAW / f"cache_{tag}_{name}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    with Pool(4, initializer=_init_worker,
              initargs=(lm, DESIGNS[name])) as p:
        lists = p.map(_gen, rows, chunksize=8)
    lists = [[[c, s] for c, s in lst] for lst in lists]
    cache.write_text(json.dumps(lists, ensure_ascii=False),
                     encoding="utf-8")
    return lists


def merge_lists(v1_lists, adj_lists, penalty):
    out = []
    for v1, adj in zip(v1_lists, adj_lists):
        best = {c: s for c, s in v1}
        for c, s in adj:
            if c not in best:
                best[c] = s - penalty
        out.append([[c, s] for c, s in
                    sorted(best.items(), key=lambda kv: -kv[1])[:100]])
    return out


def is_adj_tap_proposal(inp, top1):
    if len(inp) != len(top1):
        return 0.0
    diffs = [(a, b) for a, b in zip(inp, top1) if a != b]
    if len(diffs) != 1:
        return 0.0
    a, b = diffs[0]
    return 1.0 if b in adj_tap_chars(a) else 0.0


def gate_eval(rows, lists, dictionary, freq, origin_feature=False):
    """Refit gate on these rows (calibration use) and return objective etc."""
    X, y, idx = gate_features(rows, lists, dictionary, freq)
    if origin_feature:
        extra = np.array([[is_adj_tap_proposal(rows[i]["input_kana"],
                                               lists[i][0][0])]
                          for i in idx])
        X = np.hstack([X, extra])
    model = fit_logistic(X, y)
    probs = probs_with(rows, lists, model, dictionary, freq, origin_feature)
    curve = sweep(rows, lists, probs)
    op = operating_point(curve, 0.20)
    th = op["threshold"] if op else 0.99
    ungated = metrics(rows, lists)
    gated = metrics(rows, lists, probs, th)
    objective = (0.5 * gated["error_r1"] + 0.5 * gated["clean_r1"]
                 + 0.25 * ungated["error_recall50"])
    return {"threshold": th, "objective": objective, "ungated": ungated,
            "gated": gated, "curve": curve}, model


def probs_with(rows, lists, model, dictionary, freq, origin_feature=False):
    if not origin_feature:
        return gate_probs_for(rows, lists, model, dictionary, freq)
    X, _y, idx = gate_features(rows, lists, dictionary, freq)
    extra = np.array([[is_adj_tap_proposal(rows[i]["input_kana"],
                                           lists[i][0][0])] for i in idx])
    X = np.hstack([X, extra])
    probs = [1.0] * len(rows)
    for i, p in zip(idx, predict_logistic(model, X)):
        probs[i] = float(p)
    return probs


def per_type(rows, lists, probs=None, th=None):
    out = {}
    for t in sorted({r["error_type"] for r in rows if not r["is_negative"]}):
        idx = [i for i, r in enumerate(rows) if r["error_type"] == t]
        rt = [rows[i] for i in idx]
        lt = [lists[i] for i in idx]
        pt = [probs[i] for i in idx] if probs is not None else None
        m = metrics(rt, lt, pt, th)
        out[t] = {"n": len(rt), "gated_r1": m["error_r1"],
                  "recall50": m["error_recall50"],
                  "recall5": m["error_recall5"]}
    return out


def build_best_lm(train, bench, ood):
    exclude = {r["intended_reading"] for r in ood} | \
        {r["intended_reading"] for r in bench}
    tatoeba, tatoeba_stats, tatoeba_norm = imp10.load_tatoeba_full(exclude)
    tatoeba_keys = {(r["left_reading"], r["intended_reading"])
                    for r in tatoeba}
    mitsume, mitsume_stats = imp10.load_mitsume_big(train, bench)
    balance, balance_stats = imp10.flick_rows(
        imp10.fetch("flick_balance.txt", imp10.FLICK_URL))
    hp, hp_stats = imp10.flick_rows(
        imp10.fetch("flick_hp.txt", imp10.FLICK_HP_URL))
    existing_keys = set(tatoeba_keys)
    existing_keys |= {(r.get("left_reading", ""), r["intended_reading"])
                      for r in train}
    existing_keys |= {("", r["intended_reading"]) for r in mitsume}
    existing_keys |= {("", r["intended_reading"]) for r in hp}
    snow, snow_nonov, hn_rows, snow_stats = imp10.load_snow(
        exclude, tatoeba_keys, tatoeba_norm, existing_keys)
    cv_keys = existing_keys | {(r["left_reading"], r["intended_reading"])
                               for r in snow_nonov}
    cv, cv_stats = imp10.load_common_voice(exclude, cv_keys)
    print(f"tatoeba={len(tatoeba)} mitsume={len(mitsume)} hp={len(hp)} "
          f"snow={len(snow)} cv={len(cv)}", flush=True)
    assert len(tatoeba) == 215858 and len(mitsume) == 163001
    assert len(snow) == 43809 and len(cv) == 21404
    lm = WeightedCharLM()
    lm.train_weighted([(train, 1.0), (hp, 0.3), (tatoeba, 0.6),
                       (mitsume, 0.3), (snow, 0.6), (cv, 1.5)])
    dictionary = {r["intended_reading"] for r in train} | \
        {r["intended_reading"] for r in balance} | \
        {r["intended_reading"] for r in mitsume} | \
        {r["intended_reading"] for r in hp}
    freq = Counter(r["intended_reading"] for r in train)
    freq.update(r["intended_reading"] for r in mitsume)
    freq.update(r["intended_reading"] for r in hp)
    stats = {"tatoeba_rows": len(tatoeba), "mitsume_rows": len(mitsume),
             "flick_hp_rows": len(hp), "snow_rows": len(snow),
             "common_voice_rows": len(cv)}
    return lm, dictionary, freq, stats


def main():
    train = load_rows(ROOT / "training" / "train.jsonl")
    bench = load_rows(ROOT / "data.jsonl")
    jwtd = load_rows(ROOT / "real_data" / "jwtd_slice.jsonl")
    ghtc = load_rows(ROOT / "real_data" / "ghtc_slice.jsonl")
    for r in jwtd + ghtc:
        r.setdefault("is_negative", False)
    ood = load_rows(ROOT / "improvement3" / "ood_phrase_validation.jsonl")
    calib = [r for r in ood if r["split"] == "calibration"]
    valid = [r for r in ood if r["split"] == "validation"]
    print(f"calib {len(calib)} valid {len(valid)} bench {len(bench)} "
          f"calib adj_tap={sum(r['error_type']=='adjacent_key_tap' for r in calib)}",
          flush=True)

    lm, dictionary, freq, data_stats = build_best_lm(train, bench, ood)
    for r in calib + valid:
        lm.left_reading[r["left_context"]] = r["left_reading"]

    results = {"protocol": {
        "base": "improvement10 best: train w1.0 + Flick HP w0.3 + "
                "Tatoeba full w0.6 + mitsume big w0.3 + SNOW full w0.6 "
                "+ Common Voice w1.5; frozen corrector params; gate "
                "refit per condition on calibration, operating point "
                "clean-false<=20%",
        "selection": "OOD calibration objective 0.5*gated error R@1 + "
                     "0.5*gated clean R@1 + 0.25*ungated Recall@50; "
                     "validation check; benchmark+real slices once at "
                     "end only if a new design is selected",
        "frozen_params": FROZEN,
        "licences": "as improvement10 (SNOW CC BY 4.0 attribution; "
                    "Common Voice CC0; Tatoeba CC BY 2.0 FR; mitsume "
                    "per-src, wiki excluded; Flick MIT)",
    }, "data_stats": data_stats, "calibration": {}, "validation": {}}

    def save():
        (HERE / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8")

    if (HERE / "results.json").exists():
        prev = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        for k in ("calibration", "validation"):
            results[k] = prev.get(k, {})
        print("resuming calib done:", list(results["calibration"]),
              flush=True)

    # --- calibration: all designs ---
    calib_lists = {}
    for name in DESIGNS:
        lists = generate(lm, name, calib, "calib")
        calib_lists[name] = lists
        if name in results["calibration"]:
            continue
        res, _model = gate_eval(calib, lists, dictionary, freq)
        probs = probs_with(calib, lists, _model, dictionary, freq)
        res["per_type"] = per_type(calib, lists, probs, res["threshold"])
        results["calibration"][name] = res
        save()
        g, u = res["gated"], res["ungated"]
        adj = res["per_type"].get("adjacent_key_tap", {})
        print(f"calib {name}: obj={res['objective']:.4f} th="
              f"{res['threshold']} errR1={g['error_r1']:.3f} cleanFalse="
              f"{g['clean_false_correction']:.3f} R50="
              f"{u['error_recall50']:.3f} adjR1={adj.get('gated_r1',0):.3f} "
              f"adjR50={adj.get('recall50',0):.3f}", flush=True)

    # merge designs from ref + adj24 pools
    for pen in MERGE_PENALTIES:
        name = f"merge_p{pen}"
        if name in results["calibration"]:
            continue
        lists = merge_lists(calib_lists["ref_v1"], calib_lists["adj24"], pen)
        res, _model = gate_eval(calib, lists, dictionary, freq)
        probs = probs_with(calib, lists, _model, dictionary, freq)
        res["per_type"] = per_type(calib, lists, probs, res["threshold"])
        results["calibration"][name] = res
        save()
        g, u = res["gated"], res["ungated"]
        adj = res["per_type"].get("adjacent_key_tap", {})
        print(f"calib {name}: obj={res['objective']:.4f} errR1="
              f"{g['error_r1']:.3f} cleanFalse="
              f"{g['clean_false_correction']:.3f} R50="
              f"{u['error_recall50']:.3f} adjR1={adj.get('gated_r1',0):.3f} "
              f"adjR50={adj.get('recall50',0):.3f}", flush=True)

    # gate origin feature on adj24 pool
    if "adj24_gate_origin" not in results["calibration"]:
        lists = calib_lists["adj24"]
        res, _model = gate_eval(calib, lists, dictionary, freq,
                                origin_feature=True)
        probs = probs_with(calib, lists, _model, dictionary, freq, True)
        res["per_type"] = per_type(calib, lists, probs, res["threshold"])
        results["calibration"]["adj24_gate_origin"] = res
        save()
        g = res["gated"]
        print(f"calib adj24_gate_origin: obj={res['objective']:.4f} "
              f"th={res['threshold']} errR1={g['error_r1']:.3f} "
              f"cleanFalse={g['clean_false_correction']:.3f}", flush=True)

    cal = results["calibration"]
    ranked = sorted(cal, key=lambda n: -cal[n]["objective"])
    print("calibration ranking:", [(n, round(cal[n]["objective"], 4))
                                   for n in ranked], flush=True)
    selected = ranked[0]
    results["selected"] = selected
    save()

    # --- validation check: reference, selected, and family representatives ---
    valid_names = []
    for n in ["ref_v1", selected, "adj24", "adj24_max1", "adj24_cap05",
              "adj24_div2", "adj24_compose"]:
        if n in DESIGNS and n not in valid_names:
            valid_names.append(n)
    valid_lists = {}
    for name in valid_names:
        lists = generate(lm, name, valid, "valid")
        valid_lists[name] = lists
        if name in results["validation"]:
            continue
        # gate refit on calibration lists of same design, applied to valid
        _res, model = gate_eval(calib, calib_lists[name], dictionary, freq)
        th = cal[name]["threshold"]
        probs = probs_with(valid, lists, model, dictionary, freq)
        ungated = metrics(valid, lists)
        gated = metrics(valid, lists, probs, th)
        results["validation"][name] = {
            "threshold_from_calibration": th, "ungated": ungated,
            "gated": gated,
            "per_type": per_type(valid, lists, probs, th)}
        save()
        adj = results["validation"][name]["per_type"].get(
            "adjacent_key_tap", {})
        print(f"valid {name}: errR1={gated['error_r1']:.3f} cleanFalse="
              f"{gated['clean_false_correction']:.3f} R50="
              f"{ungated['error_recall50']:.3f} adjR1="
              f"{adj.get('gated_r1',0):.3f} adjR50={adj.get('recall50',0):.3f}",
              flush=True)
    # validation for merge / gate-origin if selected (or best merge)
    merge_names = [n for n in cal if n.startswith("merge_")]
    best_merge = max(merge_names, key=lambda n: cal[n]["objective"])
    for name in {best_merge, "adj24_gate_origin"}:
        if name in results["validation"]:
            continue
        if name.startswith("merge_"):
            pen = float(name.split("_p")[1])
            lists_cal = merge_lists(calib_lists["ref_v1"],
                                    calib_lists["adj24"], pen)
            lists_val = merge_lists(valid_lists["ref_v1"],
                                    valid_lists["adj24"], pen)
            origin = False
        else:
            lists_cal, lists_val, origin = (calib_lists["adj24"],
                                            valid_lists["adj24"], True)
        _res, model = gate_eval(calib, lists_cal, dictionary, freq,
                                origin_feature=origin)
        th = cal[name]["threshold"]
        probs = probs_with(valid, lists_val, model, dictionary, freq, origin)
        ungated = metrics(valid, lists_val)
        gated = metrics(valid, lists_val, probs, th)
        results["validation"][name] = {
            "threshold_from_calibration": th, "ungated": ungated,
            "gated": gated,
            "per_type": per_type(valid, lists_val, probs, th)}
        save()
        print(f"valid {name}: errR1={gated['error_r1']:.3f} cleanFalse="
              f"{gated['clean_false_correction']:.3f} R50="
              f"{ungated['error_recall50']:.3f}", flush=True)

    # latency: reference vs selected design (single thread, calib subset)
    subset = calib[:300]
    latency = {}
    for name in ["ref_v1"] + ([selected] if selected in DESIGNS else []):
        corr = AdjTapCorrector(lm, **FROZEN, **DESIGNS[name])
        t0 = time.perf_counter()
        for r in subset:
            corr.correct(r["left_context"], r["input_kana"], top_k=100)
        latency[name] = (time.perf_counter() - t0) / len(subset) * 1000
        print(f"latency {name}: {latency[name]:.1f} ms/item", flush=True)
    results["latency_ms_per_item_single_thread"] = latency
    save()

    # --- benchmark once, only if a new design selected ---
    if selected == "ref_v1":
        results["benchmark_final"] = {
            "note": "reference selected on calibration; benchmark not "
                    "re-measured (improvement10: overall 56.3%, error "
                    "48.1%, clean false 4.1%, Recall@50 89.9%)"}
        save()
        print("reference selected; benchmark not re-measured", flush=True)
    else:
        if selected in DESIGNS:
            bench_lists = generate(lm, selected, bench, "bench")
            lists_cal, origin = calib_lists[selected], False
            gen_name = selected
        elif selected.startswith("merge_"):
            pen = float(selected.split("_p")[1])
            bench_lists = merge_lists(generate(lm, "ref_v1", bench, "bench"),
                                      generate(lm, "adj24", bench, "bench"),
                                      pen)
            lists_cal = merge_lists(calib_lists["ref_v1"],
                                    calib_lists["adj24"], pen)
            origin, gen_name = False, "adj24"
        else:  # adj24_gate_origin
            bench_lists = generate(lm, "adj24", bench, "bench")
            lists_cal, origin, gen_name = calib_lists["adj24"], True, "adj24"
        _res, model = gate_eval(calib, lists_cal, dictionary, freq,
                                origin_feature=origin)
        th = cal[selected]["threshold"]
        probs = probs_with(bench, bench_lists, model, dictionary, freq,
                           origin)
        ungated = metrics(bench, bench_lists)
        gated = metrics(bench, bench_lists, probs, th)
        # bootstrap CIs on gated outputs
        out = []
        for i, (r, cands) in enumerate(zip(bench, bench_lists)):
            top1 = cands[0][0]
            if top1 != r["input_kana"] and probs[i] < th:
                top1 = r["input_kana"]
            out.append(top1)
        rng = np.random.default_rng(20261217)
        n = len(bench)
        correct = np.array([o == r["intended_reading"]
                            for o, r in zip(out, bench)], dtype=float)
        boot = np.array([correct[rng.integers(0, n, n)].mean()
                         for _ in range(2000)])
        ci = [float(np.percentile(boot, 2.5)),
              float(np.percentile(boot, 97.5))]
        p_gt_56 = float((boot > 0.56).mean())
        p_gt_563 = float((boot > 0.563).mean())
        print(f"benchmark {selected}: overall={gated['overall_r1']:.3f} "
              f"CI{ci} P(>56%)={p_gt_56:.3f} err={gated['error_r1']:.3f} "
              f"cleanFalse={gated['clean_false_correction']:.3f} "
              f"prec={gated['correction_precision']:.3f} "
              f"harmful={gated['harmful_correction']:.3f} "
              f"R50={ungated['error_recall50']:.3f}", flush=True)
        real = {}
        for label, rows in (("jwtd", jwtd), ("ghtc", ghtc)):
            if selected in DESIGNS:
                rl = generate(lm, selected, rows, label)
            elif selected.startswith("merge_"):
                pen = float(selected.split("_p")[1])
                rl = merge_lists(generate(lm, "ref_v1", rows, label),
                                 generate(lm, "adj24", rows, label), pen)
            else:
                rl = generate(lm, "adj24", rows, label)
            rp = probs_with(rows, rl, model, dictionary, freq, origin)
            real[label] = {"ungated": metrics(rows, rl),
                           "gated": metrics(rows, rl, rp, th),
                           "per_type": per_type(rows, rl, rp, th)}
            print(f"{label}: gated R1={real[label]['gated']['error_r1']:.3f} "
                  f"R50={real[label]['ungated']['error_recall50']:.3f}",
                  flush=True)
        results["benchmark_final"] = {
            "design": selected, "threshold": th, "ungated": ungated,
            "gated": gated, "per_type": per_type(bench, bench_lists,
                                                 probs, th),
            "overall_r1_bootstrap95ci": ci,
            "p_overall_gt_56pct": p_gt_56,
            "p_overall_gt_56_3pct_improvement10": p_gt_563}
        results["real_slices"] = real
        save()

    if RAW.exists():
        shutil.rmtree(RAW)
        print("deleted raw_tmp", flush=True)
    print("done, selected:", selected, flush=True)


if __name__ == "__main__":
    main()
