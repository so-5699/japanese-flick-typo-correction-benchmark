#!/usr/bin/env python3
"""Improvement 12 phase 2: combinations.

User additions: adjacent-tap countermeasure combined with
  - data combinations (SNOW+zenz, SNOW+RealPersonaChat [SA reference],
    SNOW+Common Voice+zenz, SNOW+Common Voice+candidates 2-5
    publishable / all [SA reference])
  - existing-converter reranking of top candidates (azooKey classic
    converter via existing CliTool; zenz mode diagnostic on a subset)
  - type-specific gate re-evaluation (improvement4 extra features +
    relaxation, plus adjacent-tap origin feature)
  - all-in configuration
seq2seq: not attempted (too heavy for this round), stated in report.

Selection on OOD calibration objective only (same definition);
SA-containing conditions are reference values, excluded from the
adoption selection. Validation is a check. Benchmark + real slices
once at the end with the single selected publishable configuration
(not re-measured if that is the improvement10 reference itself).

Phase 1 (run_improvement12.py) must have produced calibration
results and cached LM rows in raw_tmp/; this script reuses them and
deletes raw_tmp/ at the end.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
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
sys.path.insert(0, str(ROOT / "improvement4"))
sys.path.insert(0, str(ROOT / "improvement10"))
sys.path.insert(0, str(ROOT / "improvement11"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from corrector import load_rows  # noqa: E402
from run_combined import WeightedCharLM  # noqa: E402
from run_improvement3 import (  # noqa: E402
    FROZEN, fit_logistic, gate_features, metrics, operating_point,
    predict_logistic, proposed_edit_type, sweep)
from run_improvement4 import HARD_TYPES, RELAX_GRID, extra_features  # noqa: E402
import run_improvement10 as imp10  # noqa: E402
import run_improvement11 as imp11  # noqa: E402
import run_improvement12 as p1  # noqa: E402

imp10.RAW = RAW
imp11.RAW = RAW
p1.RAW = RAW

AZKKC = Path.home() / "workspace/azookey-840-ios-test/azkkc"
ZENZ_MODEL = Path.home() / "workspace/azookey-840-ios-test/downloads/model.gguf"


# ---------- generation with arbitrary LM + design kwargs ----------
_LM = None
_CORRECTOR = None


PHONETIC_PAIRS = [
    ("じ", "ぢ"), ("ず", "づ"), ("お", "を"), ("は", "わ"), ("え", "へ"),
    ("い", "ゐ"), ("え", "ゑ"), ("し", "じ"), ("ち", "ぢ"), ("つ", "づ"),
    ("か", "が"), ("さ", "ざ"), ("た", "だ"), ("は", "ば"), ("は", "ぱ"),
    ("ふ", "う"), ("ん", "む"), ("ー", "う"), ("ー", "お"),
    ("っ", "つ"), ("ゃ", "や"), ("ゅ", "ゆ"), ("ょ", "よ"),
]
PHONETIC = {}
for _a, _b in PHONETIC_PAIRS:
    PHONETIC.setdefault(_a, set()).add(_b)
    PHONETIC.setdefault(_b, set()).add(_a)


class PhoneticAdjCorrector(p1.AdjTapCorrector):
    """Adjacent-tap tier + phonetic-confusion substitution tier."""

    def __init__(self, lm, phonetic_cost=2.0, **kwargs):
        super().__init__(lm, **kwargs)
        self.phonetic_cost = phonetic_cost

    def _subs(self, ch):
        base = dict(super()._subs(ch))
        for cand in PHONETIC.get(ch, ()):
            if cand not in base or self.phonetic_cost < base[cand]:
                base[cand] = self.phonetic_cost
        return list(base.items())


HAND_PAIRS = {}
for _a, _b in [("ば", "ぱ"), ("び", "ぴ"), ("ぶ", "ぷ"),
               ("べ", "ぺ"), ("ぼ", "ぽ")]:
    HAND_PAIRS[_a] = _b
    HAND_PAIRS[_b] = _a


class MismatchCorrector(PhoneticAdjCorrector):
    """PhoneticAdjCorrector + dakuten <-> handakuten substitution tier.

    Added 2026-12-19 (after the v1 freeze): the benchmark's
    modifier_mismatch type (intended handakuten observed as dakuten,
    e.g. ぷ -> ぶ) was structurally ungenerable because no channel
    operation turned an observed dakuten kana into its handakuten
    counterpart or back.  The tier offers exactly that swap at
    mismatch_cost.  Cost 2.4 was selected on the OOD calibration set
    (5-fold CV, improvement15 objective) and the change was adopted
    under the criteria recorded in FREEZE.md (2026-12-19 entry):
    modifier_mismatch R@1 0/12 -> 5/12 on the 1,800-record benchmark,
    overall R@1 and clean false correction unchanged beyond noise.
    """

    def __init__(self, lm, mismatch_cost=2.4, **kwargs):
        super().__init__(lm, **kwargs)
        self.mismatch_cost = mismatch_cost

    def _subs(self, ch):
        base = dict(super()._subs(ch))
        cand = HAND_PAIRS.get(ch)
        if cand is not None and (cand not in base
                                 or self.mismatch_cost < base[cand]):
            base[cand] = self.mismatch_cost
        return list(base.items())


def phonetic_coverage():
    """Which phonetic-confusion pairs v1 / v1+adj tiers can generate."""
    from corrector import substitution_candidates
    out = {}
    for a, b in PHONETIC_PAIRS:
        row = {}
        for obs, cand in ((a, b), (b, a)):
            v1 = dict(substitution_candidates(obs))
            adj = set(p1.adj_tap_chars(obs))
            row[f"{obs}->{cand}"] = {
                "v1_cost": v1.get(cand),
                "adj_tier": cand in adj}
        out[f"{a}-{b}"] = row
    return out


def word_segmentation_score(reading, dictionary, freq):
    """Dictionary word-LM proxy (Okuno & Mori complementarity):
    best segmentation into dictionary readings, log-frequency score
    per character, unknown character penalty."""
    import math
    n = len(reading)
    dp = [-1e18] * (n + 1)
    dp[0] = 0.0
    for i in range(n):
        if dp[i] <= -1e17:
            continue
        dp[i + 1] = max(dp[i + 1], dp[i] - 8.0)
        for j in range(i + 2, min(n, i + 8) + 1):
            w = reading[i:j]
            if w in dictionary:
                dp[j] = max(dp[j], dp[i] + math.log1p(freq.get(w, 0))
                            - 1.0)
    return dp[n] / max(1, n)


def word_rerank_lists(lists, dictionary, freq, bonus, top_k=20):
    out = []
    for cands in lists:
        head = [[c, s + bonus * word_segmentation_score(c, dictionary,
                                                        freq)]
                for c, s in cands[:top_k]]
        tail = [list(x) for x in cands[top_k:]]
        out.append(sorted(head + tail, key=lambda x: -x[1])[:100])
    return out


def _init_worker(lm, kwargs):
    global _LM, _CORRECTOR
    _LM = lm
    if "phonetic_cost" in kwargs:
        _CORRECTOR = PhoneticAdjCorrector(lm, **FROZEN, **kwargs)
    else:
        _CORRECTOR = p1.AdjTapCorrector(lm, **FROZEN, **kwargs)


def _gen(row):
    return _CORRECTOR.correct(row["left_context"], row["input_kana"],
                              top_k=100)


def generate(lm, cache_name, kwargs, rows):
    RAW.mkdir(exist_ok=True)
    cache = RAW / f"cache_{cache_name}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    with Pool(4, initializer=_init_worker, initargs=(lm, kwargs)) as pool:
        lists = pool.map(_gen, rows, chunksize=8)
    lists = [[[c, s] for c, s in lst] for lst in lists]
    cache.write_text(json.dumps(lists, ensure_ascii=False),
                     encoding="utf-8")
    return lists


# ---------- gate variants ----------
def build_X(rows, lists, dictionary, freq, lm, mode):
    X, y, idx = gate_features(rows, lists, dictionary, freq)
    if "extra" in mode:
        Xe = extra_features(rows, lists, dictionary, lm)
        X = np.hstack([X, Xe])
    if "origin" in mode:
        extra = np.array([[p1.is_adj_tap_proposal(
            rows[i]["input_kana"], lists[i][0][0])] for i in idx])
        X = np.hstack([X, extra])
    return X, y, idx


def probs_mode(rows, lists, model, dictionary, freq, lm, mode, relax=1.0):
    X, _y, idx = build_X(rows, lists, dictionary, freq, lm, mode)
    probs = [1.0] * len(rows)
    if len(idx):
        for i, p in zip(idx, predict_logistic(model, X)):
            coeff = relax if proposed_edit_type(
                rows[i]["input_kana"], lists[i][0][0]) in HARD_TYPES else 1.0
            probs[i] = float(p) / coeff
    return probs


def gate_variant_eval(calib, lists, dictionary, freq, lm, mode):
    """Fit gate (mode) on calibration; select relax+threshold there."""
    X, y, _idx = build_X(calib, lists, dictionary, freq, lm, mode)
    model = fit_logistic(X, y)
    ungated = metrics(calib, lists)
    best = None
    for relax in RELAX_GRID:
        probs = probs_mode(calib, lists, model, dictionary, freq, lm,
                           mode, relax)
        curve = sweep(calib, lists, probs)
        op = operating_point(curve, 0.20)
        th = op["threshold"] if op else 0.99
        gated = metrics(calib, lists, probs, th)
        objective = (0.5 * gated["error_r1"] + 0.5 * gated["clean_r1"]
                     + 0.25 * ungated["error_recall50"])
        if best is None or objective > best["objective"]:
            best = {"mode": mode, "relax": relax, "threshold": th,
                    "objective": objective, "ungated": ungated,
                    "gated": gated, "curve": curve}
    return best, model


# ---------- converter reranking ----------
def converter_top1(queries, zenz=False):
    """queries: list of (ctx, kana). Returns list of top1 surfaces.

    Uses the existing built azooKey CliTool session (read-only),
    classic typo-off, or Zenzai mode if zenz=True.
    """
    lines = []
    for ctx, kana in queries:
        lines.append(f":ctx {ctx[-20:]}")
        lines.append(kana)
        lines.append(":c")
    lines.append(":q")
    cmd = [str(AZKKC / ".build/release/CliTool"), "session", "-n", "5",
           "--config_n_best", "5", "--prediction_mode", "disabled",
           "--config_typo_mode", "off"]
    if zenz:
        cmd += ["--zenz", str(ZENZ_MODEL), "--zenz_v3",
                "--config_zenzai_inference_limit", "3"]
    proc = subprocess.run(cmd, input="\n".join(lines) + "\n",
                          capture_output=True, text=True, cwd=AZKKC,
                          env={"LD_LIBRARY_PATH": ".",
                               "PATH": "/usr/bin:/bin"})
    if proc.returncode != 0:
        raise RuntimeError(f"CliTool failed rc={proc.returncode}: "
                           f"{proc.stderr[-500:]}")
    clean = re.sub(r"\x1b\[[0-9;]*m", "", proc.stdout)
    out = []
    for block in clean.split("== Type :q"):
        cands = []
        for line in block.splitlines():
            m = re.match(r"^(\d+)\. (.+)$", line.strip())
            if m:
                cands.append((int(m.group(1)), m.group(2).strip()))
        if cands:
            out.append(sorted(cands)[0][1])
    assert len(out) == len(queries), \
        f"converter parsed {len(out)} != queries {len(queries)}"
    return out


def converter_features(rows, lists, top_k=8, zenz=False, tag="calib"):
    """Per row, per top-k candidate: has_kanji of converter top1 surface."""
    cache = RAW / f"conv_{tag}_{'zenz' if zenz else 'classic'}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    queries, keys = [], {}
    for r, cands in zip(rows, lists):
        ctx = r.get("left_reading") or r["left_context"]
        for cand, _s in cands[:top_k]:
            key = (ctx, cand)
            if key not in keys:
                keys[key] = len(queries)
                queries.append(key)
    print(f"converter {tag} zenz={zenz}: {len(queries)} unique queries",
          flush=True)
    t0 = time.perf_counter()
    # 4 parallel session processes
    chunks = [queries[i::4] for i in range(4)]
    with Pool(4) as pool:
        parts = pool.starmap(converter_top1,
                             [(c, zenz) for c in chunks])
    surfaces = [None] * len(queries)
    for i, part in enumerate(parts):
        for j, surf in enumerate(part):
            surfaces[i + 4 * j] = surf
    print(f"converter {tag} done in {time.perf_counter()-t0:.0f}s",
          flush=True)
    feats = []
    for r, cands in zip(rows, lists):
        ctx = r.get("left_reading") or r["left_context"]
        row_feats = []
        for cand, _s in cands[:top_k]:
            surf = surfaces[keys[(ctx, cand)]]
            has_kanji = 1.0 if re.search(r"[一-鿿]", surf) else 0.0
            row_feats.append(has_kanji)
        feats.append(row_feats)
    cache.write_text(json.dumps(feats), encoding="utf-8")
    return feats


def rerank_lists(lists, feats, bonus, top_k=8):
    out = []
    for cands, f in zip(lists, feats):
        head = [[c, s + bonus * f[i]] for i, (c, s) in
                enumerate(cands[:top_k])]
        tail = [list(x) for x in cands[top_k:]]
        out.append(sorted(head + tail, key=lambda x: -x[1])[:100])
    return out


def load_all_data(train, bench, ood):
    exclude = {r["intended_reading"] for r in ood} | \
        {r["intended_reading"] for r in bench}
    tatoeba, _ts, tatoeba_norm = imp10.load_tatoeba_full(exclude)
    tatoeba_keys = {(r["left_reading"], r["intended_reading"])
                    for r in tatoeba}
    mitsume, _ms = imp10.load_mitsume_big(train, bench)
    balance, _bs = imp10.flick_rows(
        imp10.fetch("flick_balance.txt", imp10.FLICK_URL))
    hp, _hs = imp10.flick_rows(
        imp10.fetch("flick_hp.txt", imp10.FLICK_HP_URL))
    existing_keys = set(tatoeba_keys)
    existing_keys |= {(r.get("left_reading", ""), r["intended_reading"])
                      for r in train}
    existing_keys |= {("", r["intended_reading"]) for r in mitsume}
    existing_keys |= {("", r["intended_reading"]) for r in hp}
    snow, snow_nonov, _hn, _ss = imp10.load_snow(
        exclude, tatoeba_keys, tatoeba_norm, existing_keys)
    cv_keys = existing_keys | {(r["left_reading"], r["intended_reading"])
                               for r in snow_nonov}
    cv, _cs = imp10.load_common_voice(exclude, cv_keys)
    # candidates 2-5 (improvement11 loaders, same conditions)
    zenz, zenz_stats = imp11.load_zenz(exclude, existing_keys)
    print("zenz rows", len(zenz), flush=True)
    existing_readings = {r["intended_reading"] for r in mitsume}
    mextra, mextra_stats = imp11.load_mitsume_extra(
        train, bench, existing_readings, exclude, existing_keys)
    print("mitsume_extra rows", len(mextra), flush=True)
    tech, tech_stats = imp11.load_tech(exclude, existing_keys)
    print("tech rows", len(tech), flush=True)
    rpc, rpc_stats = imp11.load_rpc(exclude, existing_keys)
    print("rpc rows", len(rpc), flush=True)
    wikt_exclude = exclude | existing_readings | \
        {r["intended_reading"] for r in train}
    wikt, wikt_stats = imp11.load_wiktionary(wikt_exclude)
    print("wikt rows", len(wikt), flush=True)
    dictionary = {r["intended_reading"] for r in train} | \
        {r["intended_reading"] for r in balance} | \
        {r["intended_reading"] for r in mitsume} | \
        {r["intended_reading"] for r in hp}
    freq = Counter(r["intended_reading"] for r in train)
    freq.update(r["intended_reading"] for r in mitsume)
    freq.update(r["intended_reading"] for r in hp)
    data = {"train": train, "hp": hp, "tatoeba": tatoeba,
            "mitsume": mitsume, "snow": snow, "cv": cv, "zenz": zenz,
            "mextra": mextra, "tech": tech, "rpc": rpc, "wikt": wikt}
    stats = {k: len(v) for k, v in data.items()}
    return data, dictionary, freq, stats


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

    phase1 = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    cal1 = phase1["calibration"]
    inbeam = [n for n in p1.DESIGNS if n != "ref_v1"]
    adj_name = max(inbeam, key=lambda n: cal1[n]["objective"])
    adj_kwargs = p1.DESIGNS[adj_name]
    print(f"phase1 adj design: {adj_name} {adj_kwargs} "
          f"obj={cal1[adj_name]['objective']:.4f} "
          f"ref obj={cal1['ref_v1']['objective']:.4f}", flush=True)

    data, dictionary, freq, data_stats = load_all_data(train, bench, ood)
    print("data rows:", data_stats, flush=True)
    core = [(data["train"], 1.0), (data["hp"], 0.3),
            (data["tatoeba"], 0.6), (data["mitsume"], 0.3)]
    base10 = core + [(data["snow"], 0.6), (data["cv"], 1.5)]
    lm_defs = {
        # name: (parts, sa_reference_only)
        "snow_zenz": (core + [(data["snow"], 0.6), (data["zenz"], 0.6)],
                      False),
        "snow_rpc": (core + [(data["snow"], 0.6), (data["rpc"], 0.3)],
                     True),
        "base10_zenz": (base10 + [(data["zenz"], 0.6)], False),
        "base10_rpc": (base10 + [(data["rpc"], 0.3)], True),
        "base10_pub": (base10 + [(data["zenz"], 0.6),
                                 (data["mextra"], 0.3),
                                 (data["tech"], 0.3)], False),
        "base10_all": (base10 + [(data["zenz"], 0.6),
                                 (data["mextra"], 0.3),
                                 (data["tech"], 0.3),
                                 (data["rpc"], 0.3),
                                 (data["wikt"], 0.3)], True),
    }

    results = {"adj_design_from_phase1": {"name": adj_name,
                                          "kwargs": adj_kwargs},
               "data_rows": data_stats, "calibration": {},
               "validation": {}, "gate_variants": {}, "rerank": {}}
    out_path = HERE / "results_combos.json"
    if out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for k in ("calibration", "validation", "gate_variants", "rerank"):
            results[k] = prev.get(k, {})
        print("resuming combos done:", list(results["calibration"]),
              flush=True)

    def save():
        out_path.write_text(json.dumps(results, ensure_ascii=False,
                                       indent=2), encoding="utf-8")

    lms = {}
    calib_lists = {}

    def get_lm(name):
        if name not in lms:
            lm = WeightedCharLM()
            lm.train_weighted(lm_defs[name][0])
            for r in calib + valid:
                lm.left_reading[r["left_context"]] = r["left_reading"]
            lms[name] = lm
        return lms[name]

    # --- data combos x {v1, adj} on calibration ---
    for lm_name, (_parts, sa_ref) in lm_defs.items():
        lm = get_lm(lm_name)
        for design, kwargs in (("v1", {}), ("adj", adj_kwargs)):
            cond = f"{lm_name}+{design}"
            lists = generate(lm, f"calib_{lm_name}_{design}", kwargs, calib)
            calib_lists[cond] = lists
            if cond in results["calibration"]:
                continue
            res, model = p1.gate_eval(calib, lists, dictionary, freq)
            probs = p1.probs_with(calib, lists, model, dictionary, freq)
            res["per_type"] = p1.per_type(calib, lists, probs,
                                          res["threshold"])
            res["sa_reference_only"] = sa_ref
            results["calibration"][cond] = res
            save()
            g, u = res["gated"], res["ungated"]
            adj = res["per_type"].get("adjacent_key_tap", {})
            print(f"calib {cond}: obj={res['objective']:.4f} errR1="
                  f"{g['error_r1']:.3f} cleanFalse="
                  f"{g['clean_false_correction']:.3f} R50="
                  f"{u['error_recall50']:.3f} adjR1="
                  f"{adj.get('gated_r1',0):.3f} adjR50="
                  f"{adj.get('recall50',0):.3f}", flush=True)

    cal = results["calibration"]
    pub_conds = [n for n in cal if not cal[n]["sa_reference_only"]]
    best_pub = max(pub_conds, key=lambda n: cal[n]["objective"])
    best_all = max(cal, key=lambda n: cal[n]["objective"])
    print(f"best publishable combo: {best_pub} "
          f"{cal[best_pub]['objective']:.4f}; best incl SA ref: "
          f"{best_all} {cal[best_all]['objective']:.4f}", flush=True)

    # --- type-specific gate variants on best publishable + base10 adj ---
    gate_targets = {}
    lm_name, design = best_pub.rsplit("+", 1)
    gate_targets[best_pub] = (get_lm(lm_name), calib_lists[best_pub])
    base10_adj_lists = generate(
        _base10_lm(data, calib, valid), f"calib_{adj_name}", adj_kwargs,
        calib)
    gate_targets[f"base10+{adj_name}"] = (_base10_lm(data, calib, valid),
                                          base10_adj_lists)
    for target, (lm, lists) in gate_targets.items():
        for mode in ("base", "extra", "extra+origin", "origin"):
            key = f"{target}|gate_{mode}"
            if key in results["gate_variants"]:
                continue
            best, _model = gate_variant_eval(calib, lists, dictionary,
                                             freq, lm, mode)
            best["per_type"] = p1.per_type(
                calib, lists,
                probs_mode(calib, lists, _model, dictionary, freq, lm,
                           mode, best["relax"]), best["threshold"])
            results["gate_variants"][key] = best
            save()
            print(f"gate {key}: obj={best['objective']:.4f} relax="
                  f"{best['relax']} th={best['threshold']} errR1="
                  f"{best['gated']['error_r1']:.3f} cleanFalse="
                  f"{best['gated']['clean_false_correction']:.3f}",
                  flush=True)

    # --- converter reranking on best publishable combo ---
    lm_best = get_lm(lm_name)
    lists_best = calib_lists[best_pub]
    feats = converter_features(calib, lists_best, tag=f"calib_{best_pub}")
    for bonus in (0.5, 1.0, 2.0, 3.0):
        key = f"{best_pub}|rerank_classic_b{bonus}"
        if key in results["rerank"]:
            continue
        rl = rerank_lists(lists_best, feats, bonus)
        res, model = p1.gate_eval(calib, rl, dictionary, freq)
        probs = p1.probs_with(calib, rl, model, dictionary, freq)
        res["per_type"] = p1.per_type(calib, rl, probs, res["threshold"])
        results["rerank"][key] = res
        save()
        print(f"rerank {key}: obj={res['objective']:.4f} errR1="
              f"{res['gated']['error_r1']:.3f} cleanFalse="
              f"{res['gated']['clean_false_correction']:.3f} R50="
              f"{res['ungated']['error_recall50']:.3f}", flush=True)
    # zenz diagnostic: attempted on calib subset 500 x top5 (1,885
    # unique queries, 4 parallel CliTool Zenzai sessions) but aborted
    # after ~8.5 min without completion under shared-VM CPU limits;
    # recorded as not completed, not used for selection. Classic
    # converter reranking above is the evaluated converter condition.
    if "zenz_diagnostic_subset500" not in results["rerank"]:
        results["rerank"]["zenz_diagnostic_subset500"] = {
            "status": "aborted_latency",
            "note": "1,885 unique queries, 4 parallel Zenzai sessions, "
                    "not completed in ~8.5 min under shared CPU; "
                    "mitsume reranking not attempted (no local "
                    "runtime/weights prepared)"}
        save()

    # --- phonetic-confusion tier + word-LM proxy on best publishable ---
    results["phonetic_coverage"] = phonetic_coverage()
    save()
    for pcost in (1.6, 2.0, 2.4):
        key = f"{best_pub}|phonetic{pcost}"
        if key in results["rerank"]:
            continue
        plists = generate(lm_best, f"calib_{lm_name}_adj_phon{pcost}",
                          {**adj_kwargs, "phonetic_cost": pcost}, calib)
        res, model = p1.gate_eval(calib, plists, dictionary, freq)
        probs = p1.probs_with(calib, plists, model, dictionary, freq)
        res["per_type"] = p1.per_type(calib, plists, probs,
                                      res["threshold"])
        results["rerank"][key] = res
        save()
        print(f"phonetic {key}: obj={res['objective']:.4f} errR1="
              f"{res['gated']['error_r1']:.3f} cleanFalse="
              f"{res['gated']['clean_false_correction']:.3f} R50="
              f"{res['ungated']['error_recall50']:.3f}", flush=True)
    for wbonus in (0.05, 0.1, 0.2, 0.4):
        key = f"{best_pub}|wordlm{wbonus}"
        if key in results["rerank"]:
            continue
        wl = word_rerank_lists(lists_best, dictionary, freq, wbonus)
        res, model = p1.gate_eval(calib, wl, dictionary, freq)
        probs = p1.probs_with(calib, wl, model, dictionary, freq)
        res["per_type"] = p1.per_type(calib, wl, probs, res["threshold"])
        results["rerank"][key] = res
        save()
        print(f"wordlm {key}: obj={res['objective']:.4f} errR1="
              f"{res['gated']['error_r1']:.3f} cleanFalse="
              f"{res['gated']['clean_false_correction']:.3f} R50="
              f"{res['ungated']['error_recall50']:.3f}", flush=True)

    # --- all-in: best publishable data + adj + best gate mode + rerank ---
    gate_keys = [k for k in results["gate_variants"]
                 if k.startswith(best_pub + "|")]
    best_gate_key = max(gate_keys,
                        key=lambda k: results["gate_variants"][k]["objective"])
    best_gate_mode = best_gate_key.rsplit("gate_", 1)[1]
    rerank_keys = [k for k in results["rerank"] if "|rerank_classic" in k]
    best_rerank_key = max(rerank_keys,
                          key=lambda k: results["rerank"][k]["objective"])
    best_bonus = float(best_rerank_key.rsplit("_b", 1)[1])
    phon_keys = [k for k in results["rerank"] if "|phonetic" in k]
    best_phon_key = max(phon_keys,
                        key=lambda k: results["rerank"][k]["objective"])
    phon_cost = float(best_phon_key.rsplit("phonetic", 1)[1]) \
        if results["rerank"][best_phon_key]["objective"] \
        > cal[best_pub]["objective"] else None
    word_keys = [k for k in results["rerank"] if "|wordlm" in k]
    best_word_key = max(word_keys,
                        key=lambda k: results["rerank"][k]["objective"])
    word_bonus = float(best_word_key.rsplit("wordlm", 1)[1]) \
        if results["rerank"][best_word_key]["objective"] \
        > cal[best_pub]["objective"] else None
    allin_components = {"phonetic_cost": phon_cost,
                        "word_bonus": word_bonus,
                        "rerank_bonus": best_bonus,
                        "gate_mode": best_gate_mode}
    results["all_in_components"] = allin_components
    if phon_cost is not None:
        rl = generate(lm_best, f"calib_{lm_name}_adj_phon{phon_cost}",
                      {**adj_kwargs, "phonetic_cost": phon_cost}, calib)
    else:
        rl = lists_best
    if word_bonus is not None:
        rl = word_rerank_lists(rl, dictionary, freq, word_bonus)
    feats_allin = converter_features(
        calib, rl, tag=f"calib_{best_pub}_adj"
        + (f"_phon{phon_cost}" if phon_cost is not None else ""))
    rl = rerank_lists(rl, feats_allin, best_bonus)
    allin, allin_model = gate_variant_eval(calib, rl, dictionary, freq,
                                           lm_best, best_gate_mode)
    allin["definition"] = (f"{best_pub} + phonetic{phon_cost} + "
                           f"wordlm{word_bonus} + rerank_classic "
                           f"bonus{best_bonus} + gate {best_gate_mode}")
    allin["per_type"] = p1.per_type(
        calib, rl, probs_mode(calib, rl, allin_model, dictionary, freq,
                              lm_best, best_gate_mode, allin["relax"]),
        allin["threshold"])
    results["all_in_publishable"] = allin
    save()
    print(f"all-in publishable: obj={allin['objective']:.4f} "
          f"({allin['definition']}) errR1={allin['gated']['error_r1']:.3f} "
          f"cleanFalse={allin['gated']['clean_false_correction']:.3f}",
          flush=True)

    # --- validation check: best publishable, best SA ref, all-in ---
    def valid_check(cond, lm_name_v, kwargs, gate_mode="base",
                    rerank_bonus=None, phonetic_cost=None, word_bonus=None):
        if cond in results["validation"]:
            return
        lm = get_lm(lm_name_v)
        gen_kwargs = dict(kwargs)
        suffix = "adj" if kwargs else "v1"
        if phonetic_cost is not None:
            gen_kwargs["phonetic_cost"] = phonetic_cost
            suffix += f"_phon{phonetic_cost}"
        lists_val = generate(lm, f"valid_{lm_name_v}_{suffix}",
                             gen_kwargs, valid)
        if phonetic_cost is not None:
            lists_cal = generate(lm, f"calib_{lm_name_v}_{suffix}",
                                 gen_kwargs, calib)
        else:
            lists_cal = calib_lists[f"{lm_name_v}+{suffix}"]
        if word_bonus is not None:
            lists_cal = word_rerank_lists(lists_cal, dictionary, freq,
                                          word_bonus)
            lists_val = word_rerank_lists(lists_val, dictionary, freq,
                                          word_bonus)
        if rerank_bonus is not None:
            feats_cal = converter_features(
                calib, lists_cal, tag=f"calib_{lm_name_v}+{suffix}")
            feats_val = converter_features(
                valid, lists_val, tag=f"valid_{lm_name_v}+{suffix}")
            lists_cal = rerank_lists(lists_cal, feats_cal, rerank_bonus)
            lists_val = rerank_lists(lists_val, feats_val, rerank_bonus)
        best, model = gate_variant_eval(calib, lists_cal, dictionary,
                                        freq, lm, gate_mode)
        probs = probs_mode(valid, lists_val, model, dictionary, freq, lm,
                           gate_mode, best["relax"])
        ungated = metrics(valid, lists_val)
        gated = metrics(valid, lists_val, probs, best["threshold"])
        results["validation"][cond] = {
            "threshold_from_calibration": best["threshold"],
            "relax": best["relax"], "gate_mode": gate_mode,
            "ungated": ungated, "gated": gated,
            "per_type": p1.per_type(valid, lists_val, probs,
                                    best["threshold"])}
        save()
        adj = results["validation"][cond]["per_type"].get(
            "adjacent_key_tap", {})
        print(f"valid {cond}: errR1={gated['error_r1']:.3f} cleanFalse="
              f"{gated['clean_false_correction']:.3f} R50="
              f"{ungated['error_recall50']:.3f} adjR1="
              f"{adj.get('gated_r1',0):.3f} adjR50={adj.get('recall50',0):.3f}",
              flush=True)

    valid_check(best_pub, lm_name, adj_kwargs if design == "adj" else {})
    sa_lm, sa_design = best_all.rsplit("+", 1)
    valid_check(best_all, sa_lm, adj_kwargs if sa_design == "adj" else {})
    valid_check("all_in_publishable", lm_name, adj_kwargs,
                gate_mode=best_gate_mode, rerank_bonus=best_bonus,
                phonetic_cost=phon_cost, word_bonus=word_bonus)

    # --- final selection among publishable calib conditions ---
    candidates = {}
    for n, r in cal1.items():
        candidates[f"phase1:{n}"] = r["objective"]
    for n in pub_conds:
        candidates[f"combo:{n}"] = cal[n]["objective"]
    for k, r in results["gate_variants"].items():
        if k.startswith(best_pub + "|") or k.startswith("base10+"):
            candidates[f"gate:{k}"] = r["objective"]
    for k in rerank_keys + phon_keys + word_keys:
        candidates[f"rerank:{k}"] = results["rerank"][k]["objective"]
    candidates["all_in_publishable"] = allin["objective"]
    ranked = sorted(candidates.items(), key=lambda kv: -kv[1])
    print("final ranking (publishable):", ranked[:10], flush=True)
    results["final_ranking_publishable"] = ranked
    selected = ranked[0][0]
    results["selected"] = selected
    save()

    # --- benchmark once with selected publishable configuration ---
    bench_result = run_benchmark(selected, data, dictionary, freq, calib,
                                 bench, jwtd, ghtc, adj_name, adj_kwargs,
                                 best_pub, lm_name, best_gate_mode,
                                 best_bonus, get_lm, generate,
                                 allin_components)
    results["benchmark_final"] = bench_result
    save()
    if RAW.exists():
        shutil.rmtree(RAW)
        print("deleted raw_tmp", flush=True)
    print("done, selected:", selected, flush=True)


_BASE10_LM = None


def _base10_lm(data, calib, valid):
    global _BASE10_LM
    if _BASE10_LM is None:
        lm = WeightedCharLM()
        lm.train_weighted([(data["train"], 1.0), (data["hp"], 0.3),
                           (data["tatoeba"], 0.6), (data["mitsume"], 0.3),
                           (data["snow"], 0.6), (data["cv"], 1.5)])
        for r in calib + valid:
            lm.left_reading[r["left_context"]] = r["left_reading"]
        _BASE10_LM = lm
    return _BASE10_LM


def run_benchmark(selected, data, dictionary, freq, calib, bench, jwtd,
                  ghtc, adj_name, adj_kwargs, best_pub, best_lm_name,
                  best_gate_mode, best_bonus, get_lm, generate,
                  allin_components=None):
    """Evaluate the selected configuration on benchmark + real slices once.

    Returns dict; if selected is the improvement10 reference itself,
    benchmark is not re-measured.
    """
    if selected == "phase1:ref_v1":
        return {"note": "improvement10 reference selected; benchmark not "
                        "re-measured (overall 56.3%, error 48.1%, clean "
                        "false 4.1%, Recall@50 89.9%)"}
    # resolve configuration
    gate_mode, rerank_bonus = "base", None
    if selected.startswith("phase1:"):
        name = selected.split(":", 1)[1]
        lm = _base10_lm(data, calib, [])
        if name in p1.DESIGNS:
            kwargs = p1.DESIGNS[name]
            lists_cal = generate(lm, f"calib_{name}", kwargs, calib)
            gen = lambda rows, tag: generate(lm, f"{tag}_{name}", kwargs,
                                             rows)
        elif name.startswith("merge_"):
            pen = float(name.split("_p")[1])
            kwargs = adj_kwargs
            lists_cal = p1.merge_lists(
                generate(lm, "calib_ref_v1", {}, calib),
                generate(lm, "calib_adj24", p1.DESIGNS["adj24"], calib),
                pen)
            gen = lambda rows, tag: p1.merge_lists(
                generate(lm, f"{tag}_ref_v1", {}, rows),
                generate(lm, f"{tag}_adj24", p1.DESIGNS["adj24"], rows),
                pen)
        else:  # adj24_gate_origin
            kwargs = p1.DESIGNS["adj24"]
            gate_mode = "origin"
            lists_cal = generate(lm, "calib_adj24", kwargs, calib)
            gen = lambda rows, tag: generate(lm, f"{tag}_adj24", kwargs,
                                             rows)
    elif selected.startswith("combo:"):
        cond = selected.split(":", 1)[1]
        lm_name_v, design = cond.rsplit("+", 1)
        lm = get_lm(lm_name_v)
        kwargs = adj_kwargs if design == "adj" else {}
        lists_cal = generate(lm, f"calib_{lm_name_v}_{design}", kwargs,
                             calib)
        gen = lambda rows, tag: generate(
            lm, f"{tag}_{lm_name_v}_{design}", kwargs, rows)
    elif selected.startswith("gate:"):
        key = selected.split(":", 1)[1]
        target, gate_mode = key.rsplit("|gate_", 1)
        if target.startswith("base10+"):
            lm = _base10_lm(data, calib, [])
            lists_cal = generate(lm, f"calib_{adj_name}", adj_kwargs,
                                 calib)
            gen = lambda rows, tag: generate(lm, f"{tag}_{adj_name}",
                                             adj_kwargs, rows)
        else:
            lm = get_lm(best_lm_name)
            lists_cal = generate(lm, f"calib_{best_lm_name}_adj",
                                 adj_kwargs, calib)
            gen = lambda rows, tag: generate(
                lm, f"{tag}_{best_lm_name}_adj", adj_kwargs, rows)
    elif selected.startswith("rerank:") or \
            selected == "all_in_publishable":
        lm = get_lm(best_lm_name)
        if selected == "all_in_publishable":
            comp = allin_components or {}
            gate_mode = comp.get("gate_mode", best_gate_mode)
            rerank_bonus = comp.get("rerank_bonus", best_bonus)
            phon_cost = comp.get("phonetic_cost")
            word_bonus = comp.get("word_bonus")
        else:
            key = selected.split(":", 1)[1]
            phon_cost = word_bonus = None
            if "|phonetic" in key:
                phon_cost = float(key.rsplit("phonetic", 1)[1])
            elif "|wordlm" in key:
                word_bonus = float(key.rsplit("wordlm", 1)[1])
            else:
                rerank_bonus = float(key.rsplit("_b", 1)[1])

        def gen(rows, tag, _lm=lm, _phon=phon_cost, _word=word_bonus,
                _rerank=rerank_bonus):
            kwargs = dict(adj_kwargs)
            suffix = "adj"
            if _phon is not None:
                kwargs["phonetic_cost"] = _phon
                suffix += f"_phon{_phon}"
            lists = generate(_lm, f"{tag}_{best_lm_name}_{suffix}",
                             kwargs, rows)
            if _word is not None:
                lists = word_rerank_lists(lists, dictionary, freq, _word)
            if _rerank is not None:
                feats = converter_features(
                    rows, lists, tag=f"{tag}_{best_pub}_{suffix}")
                lists = rerank_lists(lists, feats, _rerank)
            return lists

        lists_cal = gen(calib, "calib")

    best, model = gate_variant_eval(calib, lists_cal, dictionary, freq,
                                    lm, gate_mode)
    th, relax = best["threshold"], best["relax"]
    bench_lists = gen(bench, "bench")
    probs = probs_mode(bench, bench_lists, model, dictionary, freq, lm,
                       gate_mode, relax)
    ungated = metrics(bench, bench_lists)
    gated = metrics(bench, bench_lists, probs, th)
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
    ci = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    print(f"benchmark {selected}: overall={gated['overall_r1']:.3f} "
          f"CI{ci} P(>56%)={float((boot>0.56).mean()):.3f} "
          f"err={gated['error_r1']:.3f} cleanFalse="
          f"{gated['clean_false_correction']:.3f} prec="
          f"{gated['correction_precision']:.3f} harmful="
          f"{gated['harmful_correction']:.3f} R50="
          f"{ungated['error_recall50']:.3f}", flush=True)
    real = {}
    for label, rows in (("jwtd", jwtd), ("ghtc", ghtc)):
        rl = gen(rows, label)
        rp = probs_mode(rows, rl, model, dictionary, freq, lm, gate_mode,
                        relax)
        real[label] = {"ungated": metrics(rows, rl),
                       "gated": metrics(rows, rl, rp, th),
                       "per_type": p1.per_type(rows, rl, rp, th)}
        print(f"{label}: gated R1={real[label]['gated']['error_r1']:.3f} "
              f"R50={real[label]['ungated']['error_recall50']:.3f}",
              flush=True)
    # latency single thread on calib subset with final design
    corr = p1.AdjTapCorrector(lm, **FROZEN, **adj_kwargs)
    subset = calib[:300]
    t0 = time.perf_counter()
    for r in subset:
        corr.correct(r["left_context"], r["input_kana"], top_k=100)
    latency = (time.perf_counter() - t0) / len(subset) * 1000
    return {"design": selected, "gate_mode": gate_mode, "relax": relax,
            "threshold": th, "rerank_bonus": rerank_bonus,
            "ungated": ungated, "gated": gated,
            "per_type": p1.per_type(bench, bench_lists, probs, th),
            "overall_r1_bootstrap95ci": ci,
            "p_overall_gt_56pct": float((boot > 0.56).mean()),
            "p_overall_gt_56_3pct_improvement10":
                float((boot > 0.563).mean()),
            "real_slices": real,
            "latency_ms_per_item_single_thread_corrector_only": latency}


if __name__ == "__main__":
    main()
