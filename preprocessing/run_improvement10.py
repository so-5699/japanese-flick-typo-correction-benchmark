#!/usr/bin/env python3
"""Improvement 10: full SNOW + Common Voice combination.

Base = improvement7 best combo (Tatoeba full w0.6 + mitsume big w0.3 +
Flick High-Precision w0.3). References (calibration/validation only,
NOT in selection pool, already benchmarked): base_best,
ref_snowfull06 (improvement8 best, base + full SNOW simplified
43,809 rows w0.6), ref_cv1 (improvement9 best, base + Common Voice
21,404 rows w1.0).

New conditions:
  (d) full SNOW x Common Voice grid: SNOW w0.3/0.6/1.0 x CV
      w0.6/1.0/1.5 (9 conditions). SNOW rows and CV rows are built
      exactly as in improvement8/9 respectively (same holdout, same
      dedup), so row counts must reproduce 43,809 / 21,404.
  (e) Common Voice alone above w1.0 (w1.5, w2.0), untested in
      improvement9.

Selection on OOD calibration objective (improvement3 definition)
among the new (d)/(e) conditions only; validation check; benchmark +
real slices ONCE at the end with the single selected configuration.
Adoption is judged against the reference objectives.

Licences: SNOW T15/T23 CC BY 4.0 (Nagaoka University of Technology
NLP Lab, attribution required); Common Voice CC0
(fsicoli/common_voice_22_0 mirror; official v28.0 requires Mozilla
Data Collective API key); Tatoeba CC BY 2.0 FR; mitsume per-src
(web/casual ODC-BY 1.0, kokkai/gov CC BY 4.0, wiki CC BY-SA 4.0
excluded); Flick-Error-Dataset MIT. Raw downloads in raw_tmp/,
deleted at the end.
"""
from __future__ import annotations

import bz2
import csv
import unicodedata
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = HERE / "raw_tmp"
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "combined"))
sys.path.insert(0, str(ROOT / "improvement3"))
sys.path.insert(0, str(ROOT / "improvement4"))
sys.path.insert(0, str(ROOT))
from corrector import load_rows  # noqa: E402
from run_combined import WeightedCharLM, FLICK_URL  # noqa: E402
from run_improvement3 import (  # noqa: E402
    FROZEN, fit_logistic, gate_features, gate_probs_for, kata_to_hira,
    make_corrector, metrics, operating_point, sweep)
from run_improvement4 import probs_for  # noqa: E402

KANA_ONLY = re.compile(r"^[ぁ-んー]+$")
HF = "https://huggingface.co/datasets/sizumita/mitsume-v1-dataset/resolve/main"
TATOEBA_URL = ("https://downloads.tatoeba.org/exports/per_language/jpn/"
               "jpn_sentences.tsv.bz2")
FLICK_HP_URL = ("https://raw.githubusercontent.com/enfance-prog/"
                "TypeCorrectionTrainingData-for-JapaneseIME/main/"
                "flick_errors_high_precision.txt")
CV_URL = ("https://huggingface.co/datasets/fsicoli/common_voice_22_0/"
          "resolve/main/transcript/ja/validated_sentences.tsv")
SNOW_URLS = {
    "T15.xlsx": "https://filedn.com/lit4DCIlHwxfS1gj9zcYuDJ/SNOW/T15-2020.1.7.xlsx",
    "T23.xlsx": "https://filedn.com/lit4DCIlHwxfS1gj9zcYuDJ/SNOW/T23-2020.1.7.xlsx",
}


def fetch(name, url):
    RAW.mkdir(exist_ok=True)
    p = RAW / name
    if not p.exists():
        print(f"downloading {name}", flush=True)
        urllib.request.urlretrieve(url, p)
    return p


def save_rows(name, rows):
    with (RAW / name).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_cached(name):
    p = RAW / name
    if p.exists():
        return [json.loads(l) for l in p.open(encoding="utf-8")]
    return None


_KAKASI = None


def _init_kakasi():
    global _KAKASI
    import pykakasi
    _KAKASI = pykakasi.kakasi()


def _convert(s):
    return "".join(x["hira"] for x in _KAKASI.convert(s))


def split_suffix(reading):
    if len(reading) < 8:
        return "", reading
    cut = len(reading) - 6
    for cand in range(len(reading) - 5, max(0, len(reading) - 10), -1):
        if reading[cand - 1] in "はがをにへとでもやの":
            cut = cand
            break
    return reading[:cut][-20:], reading[cut:]


def sentences_to_rows(sents, exclude, prefix, exclude_keys=None):
    """Reading conversion + suffix split, same as improvement7 Tatoeba."""
    with Pool(4, initializer=_init_kakasi) as pool:
        readings = pool.map(_convert, sents, chunksize=500)
    rows, stats, seen = [], Counter(), set()
    for reading in readings:
        reading = "".join(c for c in reading if c not in "、。！？・ ")
        if not KANA_ONLY.match(reading) or not (5 <= len(reading) <= 60):
            stats["filtered_non_kana_or_len"] += 1
            continue
        left, suffix = split_suffix(reading)
        if suffix in exclude:
            stats["excluded_eval_suffix"] += 1
            continue
        key = (left, suffix)
        if exclude_keys is not None and key in exclude_keys:
            stats["excluded_exact_duplicate_of_existing_lm"] += 1
            continue
        if key in seen:
            stats["deduped"] += 1
            continue
        seen.add(key)
        rows.append({"left_context": f"{prefix}:{len(rows)}",
                     "left_reading": left, "intended_reading": suffix})
    stats["rows"] = len(rows)
    return rows, dict(stats)


def norm_text(s):
    """NFKC + punctuation/whitespace-insensitive form for source-overlap
    checks (conservative: keeps long-vowel mark and kana distinctions)."""
    s = unicodedata.normalize("NFKC", s or "")
    return re.sub(r"[\s、。！？!?・「」『』（）()\[\]…‥:：;；,，.．\"\'“”‘’]",
                  "", s)


def load_tatoeba_full(exclude):
    """Returns (rows, stats, normalized_sentence_set_of_full_export)."""
    p = fetch("jpn_sentences.tsv.bz2", TATOEBA_URL)
    sents, total, norm_set = [], 0, set()
    with bz2.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            total += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3:
                norm_set.add(norm_text(parts[2]))
                if 5 <= len(parts[2]) <= 40:
                    sents.append(parts[2])
    cached = load_cached("tatoeba_rows.jsonl")
    if cached is not None:
        return cached, {"cached": True, "rows": len(cached),
                        "input_sentences_total": total,
                        "normalized_unique": len(norm_set)}, norm_set
    rows, stats = sentences_to_rows(sents, exclude, "tatoeba")
    stats["input_sentences_total"] = total
    stats["input_sentences_len_filtered"] = len(sents)
    stats["normalized_unique"] = len(norm_set)
    save_rows("tatoeba_rows.jsonl", rows)
    return rows, stats, norm_set


def load_snow(exclude, tatoeba_keys, tatoeba_norm_set, extra_keys):
    cached = load_cached("snow_rows.jsonl")
    hn_cached = load_cached("snow_hardneg_rows.jsonl")
    nonov_cached = load_cached("snow_nonoverlap_rows.jsonl")
    if cached is not None and hn_cached is not None and nonov_cached:
        return (cached, nonov_cached, hn_cached,
                {"cached": True, "simplified_rows": len(cached),
                 "nonoverlap_rows": len(nonov_cached),
                 "hardneg_rows": len(hn_cached)})
    import openpyxl
    pairs = []  # (corpus, id, original, simplified)
    for name, url in SNOW_URLS.items():
        p = fetch(name, url)
        wb = openpyxl.load_workbook(p, read_only=True)
        ws = wb.active
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if i == 0:
                continue
            pairs.append((name, str(row[0]), row[1] or "", row[2] or ""))
    print(f"snow pairs total={len(pairs)}", flush=True)

    def held_out(corpus, pid):
        h = hashlib.md5(f"{corpus}:{pid}".encode()).hexdigest()
        return int(h, 16) % 10 == 0

    train_pairs = [p for p in pairs if not held_out(p[0], p[1])]
    hn_pairs = [p for p in pairs if held_out(p[0], p[1])]
    simpl_sents = [p[3] for p in train_pairs if 5 <= len(p[3]) <= 40]
    simpl_rows, simpl_stats = sentences_to_rows(
        simpl_sents, exclude, "snow", tatoeba_keys)
    # non-overlap subset: original AND simplified both absent from the
    # full Tatoeba export (normalized exact match). Pair-level source
    # decontamination, stricter than LM-row dedup.
    def overlaps_tatoeba(pair):
        return (norm_text(pair[2]) in tatoeba_norm_set
                or norm_text(pair[3]) in tatoeba_norm_set)
    nonov_all = [p for p in pairs if not overlaps_tatoeba(p)]
    nonov_train = [p for p in train_pairs if not overlaps_tatoeba(p)]
    nonov_sents = [p[3] for p in nonov_train if 5 <= len(p[3]) <= 40]
    nonov_rows, nonov_stats = sentences_to_rows(
        nonov_sents, exclude, "snownonov", extra_keys)
    nonov_stats["pairs_nonoverlap_total"] = len(nonov_all)
    nonov_stats["pairs_nonoverlap_by_corpus"] = dict(
        Counter(p[0] for p in nonov_all))
    nonov_stats["pairs_nonoverlap_train90"] = len(nonov_train)
    nonov_stats["pairs_excluded_tatoeba_overlap"] = \
        len(pairs) - len(nonov_all)
    # hard negatives: held-out simplified phrases, correct input
    hn_sents = [p[3] for p in hn_pairs if 5 <= len(p[3]) <= 40]
    hn_base, hn_stats = sentences_to_rows(hn_sents, exclude, "snowhn")
    hn_rows = [{"left_context": r["left_context"],
                "left_reading": r["left_reading"],
                "input_kana": r["intended_reading"],
                "intended_reading": r["intended_reading"],
                "is_negative": True, "error_type": "none"}
               for r in hn_base]
    stats = {"pairs_total": len(pairs),
             "pairs_by_corpus": dict(Counter(p[0] for p in pairs)),
             "train_pairs": len(train_pairs), "heldout_pairs": len(hn_pairs),
             "simplified": simpl_stats, "nonoverlap": nonov_stats,
             "hardneg": hn_stats}
    save_rows("snow_rows.jsonl", simpl_rows)
    save_rows("snow_nonoverlap_rows.jsonl", nonov_rows)
    save_rows("snow_hardneg_rows.jsonl", hn_rows)
    return simpl_rows, nonov_rows, hn_rows, stats


def load_common_voice(exclude, existing_keys):
    cached = load_cached("cv_rows.jsonl")
    if cached is not None:
        return cached, {"cached": True, "rows": len(cached)}
    p = fetch("cv22_validated_sentences.tsv", CV_URL)
    with p.open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    sents = [r["sentence"].strip() for r in records if r.get("sentence")]
    unique = sorted(set(sents))
    len_filtered = [s for s in unique if 5 <= len(s) <= 40]
    rows, stats = sentences_to_rows(len_filtered, exclude, "cv",
                                    existing_keys)
    stats["source"] = ("fsicoli/common_voice_22_0 transcript/ja/"
                       "validated_sentences.tsv (CC0; official v28.0 "
                       "requires Mozilla Data Collective API key)")
    stats["records"] = len(records)
    stats["unique_sentences"] = len(unique)
    stats["unique_len_filtered_5_40"] = len(len_filtered)
    stats["source_column_top"] = Counter(
        r.get("source", "") for r in records).most_common(10)
    save_rows("cv_rows.jsonl", rows)
    return rows, stats



def stream_head(url, n, dst):
    if dst.exists():
        return
    print(f"streaming {url} head {n}", flush=True)
    with dst.open("wb") as out:
        curl = subprocess.Popen(["curl", "-sL", url], stdout=subprocess.PIPE)
        zstd = subprocess.Popen(["zstd", "-dc"], stdin=curl.stdout,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)
        head = subprocess.Popen(["head", "-n", str(n)],
                                stdin=zstd.stdout, stdout=out)
        head.wait()
        zstd.kill()
        curl.kill()


def iter_jsonl_zst(path):
    p = subprocess.Popen(["zstd", "-dc", str(path)],
                         stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        yield json.loads(line)
    p.wait()


def load_mitsume_big(train_rows, bench_rows):
    cached = load_cached("mitsume_rows.jsonl")
    if cached is not None:
        return cached, {"cached": True, "rows": len(cached)}
    RAW.mkdir(exist_ok=True)
    for name in ("dev", "test"):
        fetch(f"{name}.jsonl.zst", f"{HF}/eval/{name}.jsonl.zst")
    stream_head(f"{HF}/train/train_000.jsonl.zst", 400000,
                RAW / "train000_head400k.jsonl")
    stream_head(f"{HF}/train/train_001.jsonl.zst", 800000,
                RAW / "train001_head800k.jsonl")
    bench_readings = {r["intended_reading"] for r in bench_rows}
    bench_surfaces = {r["intended_surface"] for r in bench_rows}
    train_readings = {r["intended_reading"] for r in train_rows}
    train_surfaces = {r["intended_surface"] for r in train_rows}
    stats, src_kept = Counter(), Counter()
    kept, seen = [], set()
    sources = [("dev", iter_jsonl_zst(RAW / "dev.jsonl.zst")),
               ("test", iter_jsonl_zst(RAW / "test.jsonl.zst")),
               ("train000_head400k",
                (json.loads(l) for l in
                 (RAW / "train000_head400k.jsonl").open(encoding="utf-8"))),
               ("train001_head800k",
                (json.loads(l) for l in
                 (RAW / "train001_head800k.jsonl").open(encoding="utf-8")))]
    for split_name, it in sources:
        for r in it:
            stats[f"raw_{split_name}"] += 1
            if r["src"] == "wiki":
                stats["excluded_wiki_cc_by_sa"] += 1
                continue
            reading = kata_to_hira(r["input"]).strip()
            if not (3 <= len(reading) <= 12) or not KANA_ONLY.match(reading):
                stats["excluded_not_kana_phrase"] += 1
                continue
            if reading in bench_readings or r["output"] in bench_surfaces:
                stats["excluded_benchmark_overlap"] += 1
                continue
            if reading in train_readings or r["output"] in train_surfaces:
                stats["excluded_training_overlap"] += 1
                continue
            if reading in seen:
                stats["excluded_duplicate_reading"] += 1
                continue
            seen.add(reading)
            src_kept[r["src"]] += 1
            kept.append({"left_context": "", "left_reading": "",
                         "intended_reading": reading,
                         "intended_surface": r["output"],
                         "src": r["src"], "kind": r["kind"],
                         "from_split": split_name})
    stats["kept"] = len(kept)
    save_rows("mitsume_rows.jsonl", kept)
    return kept, {"counts": dict(stats), "src_kept": dict(src_kept)}


def flick_rows(path):
    pairs = [line.rstrip("\n").split("\t")
             for line in path.read_text(encoding="utf-8").splitlines() if line]

    def is_dev(word):
        return int(hashlib.md5(word.encode()).hexdigest(), 16) % 10 == 0

    rows = [{"left_context": "", "left_reading": "",
             "intended_reading": correct}
            for correct, _ in pairs if not is_dev(correct)]
    return rows, {"pairs": len(pairs), "lm_rows": len(rows),
                  "unique_correct": len({p[0] for p in pairs})}


_LM = None
_CORRECTOR = None


def _init_worker(lm):
    global _LM, _CORRECTOR
    _LM = lm
    _CORRECTOR = make_corrector("v1_baseline", None, lm)


def _gen(row):
    return _CORRECTOR.correct(row["left_context"], row["input_kana"],
                              top_k=100)


def generate(lm, rows):
    with Pool(4, initializer=_init_worker, initargs=(lm,)) as p:
        lists = p.map(_gen, rows, chunksize=8)
    return [[[c, s] for c, s in lst] for lst in lists]


def evaluate_condition(name, lm, dictionary, freq, calib, valid, hn_rows):
    for r in calib + valid + hn_rows:
        lm.left_reading[r["left_context"]] = r["left_reading"]
    lists_cal = generate(lm, calib)
    ungated_cal = metrics(calib, lists_cal)
    X, y, _ = gate_features(calib, lists_cal, dictionary, freq)
    model = fit_logistic(X, y)
    probs_cal = gate_probs_for(calib, lists_cal, model, dictionary, freq)
    curve = sweep(calib, lists_cal, probs_cal)
    op20 = operating_point(curve, 0.20)
    th = op20["threshold"] if op20 else 0.99
    gated_cal = metrics(calib, lists_cal, probs_cal, th)
    objective = (0.5 * gated_cal["error_r1"] + 0.5 * gated_cal["clean_r1"]
                 + 0.25 * ungated_cal["error_recall50"])
    lists_valid = generate(lm, valid)
    probs_valid = gate_probs_for(valid, lists_valid, model, dictionary, freq)
    valid_gated = metrics(valid, lists_valid, probs_valid, th)
    valid_ungated = metrics(valid, lists_valid)
    lists_hn = generate(lm, hn_rows)
    probs_hn = gate_probs_for(hn_rows, lists_hn, model, dictionary, freq)
    hn_ungated = metrics(hn_rows, lists_hn)
    hn_gated = metrics(hn_rows, lists_hn, probs_hn, th)
    print(f"{name}: obj={objective:.4f} th={th} calib errR1="
          f"{gated_cal['error_r1']:.3f} cleanFalse="
          f"{gated_cal['clean_false_correction']:.3f} R50="
          f"{ungated_cal['error_recall50']:.3f} | valid errR1="
          f"{valid_gated['error_r1']:.3f} cleanFalse="
          f"{valid_gated['clean_false_correction']:.3f} | snowHN false "
          f"ungated={hn_ungated['clean_false_correction']:.3f} gated="
          f"{hn_gated['clean_false_correction']:.3f}", flush=True)
    result = {
        "threshold": th, "op_clean_le_20": op20,
        "selection_objective_calibration": objective,
        "calibration_ungated": ungated_cal,
        "calibration_gated": gated_cal, "calibration_curve": curve,
        "validation_ungated": valid_ungated,
        "validation_gated": valid_gated,
        "snow_hardneg_ungated": hn_ungated,
        "snow_hardneg_gated": hn_gated,
    }
    return result, model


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
    exclude = {r["intended_reading"] for r in ood} | \
        {r["intended_reading"] for r in bench}
    print(f"calib {len(calib)} valid {len(valid)} bench {len(bench)}",
          flush=True)

    tatoeba, tatoeba_stats, tatoeba_norm_set = load_tatoeba_full(exclude)
    print("tatoeba", tatoeba_stats, flush=True)
    tatoeba_keys = {(r["left_reading"], r["intended_reading"])
                    for r in tatoeba}
    mitsume, mitsume_stats = load_mitsume_big(train, bench)
    print("mitsume kept", len(mitsume), flush=True)
    balance, balance_stats = flick_rows(fetch("flick_balance.txt", FLICK_URL))
    hp, hp_stats = flick_rows(fetch("flick_hp.txt", FLICK_HP_URL))
    print("flick balance", balance_stats, "hp", hp_stats, flush=True)
    # existing LM rows of the base configuration, for exact dedup of the
    # new data (left_reading, intended_reading) keys
    existing_keys = set(tatoeba_keys)
    existing_keys |= {(r.get("left_reading", ""), r["intended_reading"])
                      for r in train}
    existing_keys |= {("", r["intended_reading"]) for r in mitsume}
    existing_keys |= {("", r["intended_reading"]) for r in hp}
    snow, snow_nonov, hn_rows, snow_stats = load_snow(
        exclude, tatoeba_keys, tatoeba_norm_set, existing_keys)
    print("snow", json.dumps(snow_stats, ensure_ascii=False), flush=True)
    print(f"snow simplified rows={len(snow)} "
          f"nonoverlap rows={len(snow_nonov)} "
          f"hardneg rows={len(hn_rows)}", flush=True)
    cv_keys = existing_keys | {(r["left_reading"], r["intended_reading"])
                               for r in snow_nonov}
    cv, cv_stats = load_common_voice(exclude, cv_keys)
    print("common_voice", json.dumps(cv_stats, ensure_ascii=False),
          flush=True)
    print(f"common voice rows={len(cv)}", flush=True)

    base_dictionary = {r["intended_reading"] for r in train} | \
        {r["intended_reading"] for r in balance}
    base_freq = Counter(r["intended_reading"] for r in train)

    T, M, S, SN, CV = tatoeba, mitsume, snow, snow_nonov, cv
    assert len(S) == 43809, f"SNOW full rows {len(S)} != 43809"
    assert len(CV) == 21404, f"CV rows {len(CV)} != 21404"
    best_parts = [(train, 1.0), (hp, 0.3), (T, 0.6), (M, 0.3)]
    conditions = {
        # references only (already benchmarked), not in selection pool
        "base_best": (best_parts, [M, hp]),
        "ref_snowfull06": (best_parts + [(S, 0.6)], [M, hp]),
        "ref_cv1": (best_parts + [(CV, 1.0)], [M, hp]),
        # (e) Common Voice alone above w1.0
        "e_cv15": (best_parts + [(CV, 1.5)], [M, hp]),
        "e_cv2": (best_parts + [(CV, 2.0)], [M, hp]),
    }
    # (d) full SNOW x Common Voice grid
    label = {0.3: "03", 0.6: "06", 1.0: "1", 1.5: "15"}
    for sw in (0.3, 0.6, 1.0):
        for cw in (0.6, 1.0, 1.5):
            name = f"d_snow{label[sw]}_cv{label[cw]}"
            conditions[name] = (best_parts + [(S, sw), (CV, cw)], [M, hp])
    selection_pool = [n for n in conditions
                      if n.startswith(("d_", "e_"))]

    results = {"protocol": {
        "selection": "OOD calibration objective (improvement3 definition) "
                     "among new conditions only: (d) full SNOW "
                     "w0.3/0.6/1.0 x Common Voice w0.6/1.0/1.5 grid and "
                     "(e) Common Voice alone w1.5/2.0. base_best, "
                     "ref_snowfull06 (improvement8 best) and ref_cv1 "
                     "(improvement9 best) are references only, already "
                     "benchmarked; validation check; benchmark+real "
                     "slices ONCE at end with the single selected "
                     "configuration. Adoption judged vs reference "
                     "objectives.",
        "frozen_params": FROZEN,
        "licences": "SNOW T15/T23 CC BY 4.0 (Nagaoka University of "
                    "Technology NLP Lab, attribution required; full "
                    "simplified rows as in improvement8); Common Voice CC0 "
                    "(fsicoli/common_voice_22_0 mirror of validated "
                    "sentences; official v28.0 requires Mozilla Data "
                    "Collective API key); Tatoeba CC BY 2.0 FR; "
                    "mitsume per-src (web/casual ODC-BY 1.0, kokkai/gov "
                    "CC BY 4.0, wiki CC BY-SA 4.0 excluded); "
                    "Flick-Error-Dataset MIT",
    }, "data_stats": {"tatoeba_full": tatoeba_stats, "snow": snow_stats,
                      "common_voice": cv_stats,
                      "mitsume_big": mitsume_stats,
                      "flick_balance": balance_stats, "flick_hp": hp_stats},
        "conditions": {}}
    if (HERE / "results.json").exists():
        prev = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        results["conditions"] = prev.get("conditions", {})
        print("resuming, done:", list(results["conditions"]), flush=True)

    def save():
        (HERE / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8")

    def build(name):
        weighted, extra_dict_rows = conditions[name]
        lm = WeightedCharLM()
        lm.train_weighted(weighted)
        dictionary = set(base_dictionary)
        freq = Counter(base_freq)
        for rows in extra_dict_rows:
            dictionary |= {r["intended_reading"] for r in rows}
            freq.update(r["intended_reading"] for r in rows)
        return lm, dictionary, freq

    for name in conditions:
        if name in results["conditions"]:
            continue
        lm, dictionary, freq = build(name)
        res, _model = evaluate_condition(name, lm, dictionary, freq,
                                         calib, valid, hn_rows)
        res["lm_training"] = [{"rows": len(rows), "weight": w}
                              for rows, w in conditions[name][0]]
        results["conditions"][name] = res
        save()
        del lm, dictionary, freq

    final_name = max(selection_pool, key=lambda n: results["conditions"][n]
                     ["selection_objective_calibration"])
    th = results["conditions"][final_name]["threshold"]
    print(f"final selected: {final_name} obj="
          f"{results['conditions'][final_name]['selection_objective_calibration']:.4f} "
          f"th={th}", flush=True)
    results["final_config"] = {"condition": final_name, "threshold": th,
                               "pool": "v1", "feature_mode": "base"}
    lm, dictionary, freq = build(final_name)
    for r in calib + valid + hn_rows:
        lm.left_reading[r["left_context"]] = r["left_reading"]
    # retrain gate on calibration (deterministic)
    lists_cal = generate(lm, calib)
    X, y, _ = gate_features(calib, lists_cal, dictionary, freq)
    model = fit_logistic(X, y)

    corr = make_corrector("v1_baseline", None, lm)
    subset = calib[:300]
    t0 = time.perf_counter()
    sub_lists = [[[c, s] for c, s in corr.correct(
        r["left_context"], r["input_kana"], top_k=100)] for r in subset]
    _ = probs_for(subset, sub_lists, model, dictionary, freq, lm, "base", 1.0)
    latency_ms = (time.perf_counter() - t0) / len(subset) * 1000
    print(f"latency final pipeline: {latency_ms:.1f} ms/item", flush=True)
    results["latency_ms_per_item_single_thread"] = latency_ms

    bench_lists = generate(lm, bench)
    probs_bench = probs_for(bench, bench_lists, model, dictionary, freq,
                            lm, "base", 1.0)
    bench_ungated = metrics(bench, bench_lists)
    bench_gated = metrics(bench, bench_lists, probs_bench, th)
    per_type = {}
    for t in sorted({r["error_type"] for r in bench if not r["is_negative"]}):
        idx = [i for i, r in enumerate(bench) if r["error_type"] == t]
        rows_t = [bench[i] for i in idx]
        lists_t = [bench_lists[i] for i in idx]
        probs_t = [probs_bench[i] for i in idx]
        per_type[t] = {
            "n": len(rows_t),
            "ungated_r1": metrics(rows_t, lists_t)["error_r1"],
            "gated_r1": metrics(rows_t, lists_t, probs_t, th)["error_r1"],
            "recall50": metrics(rows_t, lists_t)["error_recall50"],
        }
    print(f"benchmark final ungated overall={bench_ungated['overall_r1']:.3f} "
          f"err={bench_ungated['error_r1']:.3f} cleanFalse="
          f"{bench_ungated['clean_false_correction']:.3f} R50="
          f"{bench_ungated['error_recall50']:.3f}; gated overall="
          f"{bench_gated['overall_r1']:.3f} err={bench_gated['error_r1']:.3f} "
          f"cleanFalse={bench_gated['clean_false_correction']:.3f} "
          f"prec={bench_gated['correction_precision']:.3f} "
          f"harmful={bench_gated['harmful_correction']:.3f}", flush=True)
    real = {}
    for label, rows in (("jwtd", jwtd), ("ghtc", ghtc)):
        rl = generate(lm, rows)
        probs = probs_for(rows, rl, model, dictionary, freq, lm, "base", 1.0)
        real[label] = {"ungated": metrics(rows, rl),
                       "gated": metrics(rows, rl, probs, th)}
        print(f"{label}: ungated R1={real[label]['ungated']['error_r1']:.3f} "
              f"R50={real[label]['ungated']['error_recall50']:.3f}; gated "
              f"R1={real[label]['gated']['error_r1']:.3f}", flush=True)
    results["benchmark_final"] = {"ungated": bench_ungated,
                                  "gated": bench_gated,
                                  "per_type": per_type}
    results["real_slices"] = real
    save()
    if RAW.exists():
        shutil.rmtree(RAW)
        print("deleted raw_tmp", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
