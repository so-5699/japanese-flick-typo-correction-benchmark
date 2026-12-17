#!/usr/bin/env python3
"""Improvement 11: candidate data 2-5 vs benchmark overall R@1 56%.

Base = improvement7 best combo (enhanced train w1.0 + Flick HP w0.3 +
Tatoeba full w0.6 + mitsume big w0.3), overall R@1 56.3%.

Candidates (model_data_candidates.md, task numbering):
  2 zenz-v2.5-dataset train_llm-jp-corpus-v3.jsonl only (Wikipedia file
    not touched). ODC-BY 1.0 + Common Crawl Terms. Streamed head sample,
    reading suffix-split like Tatoeba rows.
  3 mitsume casual increase (train_002 head, src=casual only,
    ODC-BY 1.0) + fresh kokkai only (CC BY 4.0; fresh wiki excluded).
  4 Technical docs Japanese: Kubernetes website content/ja (CC BY 4.0)
    + React ja.react.dev src/content (CC BY 4.0), plain markdown fetched
    via GitHub API tree + raw files, reading-converted + suffix-split.
    (HF docs Japanese not found in huggingface/transformers, hub-docs,
    datasets, accelerate repos checked 2026-12-17.)
  5 RealPersonaChat utterances via Miwa-Keita/azooKey-agentic-corpus
    real-persona-chat/data.jsonl (CC BY-SA 4.0, reading field used) and
    Wiktionary headword readings via kaikki.org Japanese extract of
    English Wiktionary (CC BY-SA 4.0). SA candidates are effect
    measurement only; a publishable combo excluding them is also run.

Protocol: single-candidate weight variants + base evaluated on OOD
calibration (selection objective, improvement3 definition) and
validation (check only). Combos of candidates whose best single
objective beats base (publishable-only and all) are then evaluated the
same way. Final = max calibration objective among all conditions.
Benchmark + real slices ONCE with the final configuration only.
Bootstrap CI for final benchmark overall R@1 vs 56%.

Raw downloads in raw_tmp/, deleted at the end; aggregates only kept.
"""
from __future__ import annotations

import bz2
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
HF_MITSUME = "https://huggingface.co/datasets/sizumita/mitsume-v1-dataset/resolve/main"
TATOEBA_URL = ("https://downloads.tatoeba.org/exports/per_language/jpn/"
               "jpn_sentences.tsv.bz2")
FLICK_HP_URL = ("https://raw.githubusercontent.com/enfance-prog/"
                "TypeCorrectionTrainingData-for-JapaneseIME/main/"
                "flick_errors_high_precision.txt")
ZENZ_URL = ("https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset/"
            "resolve/main/train_llm-jp-corpus-v3.jsonl")
RPC_URL = ("https://huggingface.co/datasets/Miwa-Keita/azooKey-agentic-corpus/"
           "resolve/main/real-persona-chat/data.jsonl")
WIKT_URL = "https://kaikki.org/dictionary/Japanese/kaikki.org-dictionary-Japanese.jsonl"
UA = {"User-Agent": "flick-error-benchmark-exp11"}


def fetch(name, url):
    RAW.mkdir(exist_ok=True)
    p = RAW / name
    if not p.exists():
        print(f"downloading {name}", flush=True)
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=120) as r, p.open("wb") as f:
            shutil.copyfileobj(r, f)
    return p


def save_rows(name, rows):
    RAW.mkdir(exist_ok=True)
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


def clean_reading(reading):
    # same punctuation removal as improvement7/9 sentences_to_rows
    return "".join(c for c in reading if c not in "、。！？・ ")


def readings_to_rows(readings, exclude, prefix, exclude_keys=None, cap=None):
    rows, stats, seen = [], Counter(), set()
    for reading in readings:
        reading = clean_reading(reading)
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
        if cap and len(rows) >= cap:
            stats["cap_reached"] = cap
            break
    stats["rows"] = len(rows)
    return rows, dict(stats)


def sentences_to_rows(sents, exclude, prefix, exclude_keys=None, cap=None):
    with Pool(3, initializer=_init_kakasi) as pool:
        readings = pool.map(_convert, sents, chunksize=500)
    return readings_to_rows(readings, exclude, prefix, exclude_keys, cap)


# ---------- base data (same as improvement7/9) ----------

def load_tatoeba_full(exclude):
    cached = load_cached("tatoeba_rows.jsonl")
    if cached is not None:
        return cached, {"cached": True, "rows": len(cached)}
    p = fetch("jpn_sentences.tsv.bz2", TATOEBA_URL)
    sents, total = [], 0
    with bz2.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            total += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) == 3 and 5 <= len(parts[2]) <= 40:
                sents.append(parts[2])
    rows, stats = sentences_to_rows(sents, exclude, "tatoeba")
    stats["input_sentences_total"] = total
    save_rows("tatoeba_rows.jsonl", rows)
    return rows, stats


def stream_head(url, n, dst):
    if dst.exists():
        return
    print(f"streaming {url} head {n}", flush=True)
    RAW.mkdir(exist_ok=True)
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


def stream_jsonl_zst(url, max_lines=None):
    curl = subprocess.Popen(["curl", "-sL", url], stdout=subprocess.PIPE)
    zstd = subprocess.Popen(["zstd", "-dc"], stdin=curl.stdout,
                            stdout=subprocess.PIPE, text=True,
                            stderr=subprocess.DEVNULL)
    n = 0
    for line in zstd.stdout:
        yield json.loads(line)
        n += 1
        if max_lines and n >= max_lines:
            break
    zstd.kill()
    curl.kill()


def mitsume_phrase_rows(records, exclude_readings, seen, stats, src_kept):
    kept = []
    for r in records:
        stats[f"raw_{r.get('src')}"] += 1
        reading = kata_to_hira(r["input"]).strip()
        if not (3 <= len(reading) <= 12) or not KANA_ONLY.match(reading):
            stats["excluded_not_kana_phrase"] += 1
            continue
        if reading in exclude_readings:
            stats["excluded_overlap"] += 1
            continue
        if reading in seen:
            stats["excluded_duplicate_reading"] += 1
            continue
        seen.add(reading)
        src_kept[r["src"]] += 1
        kept.append({"left_context": "", "left_reading": "",
                     "intended_reading": reading,
                     "intended_surface": r["output"], "src": r["src"]})
    return kept


def load_mitsume_big(train_rows, bench_rows):
    cached = load_cached("mitsume_rows.jsonl")
    if cached is not None:
        return cached, {"cached": True, "rows": len(cached)}
    RAW.mkdir(exist_ok=True)
    for name in ("dev", "test"):
        fetch(f"{name}.jsonl.zst", f"{HF_MITSUME}/eval/{name}.jsonl.zst")
    stream_head(f"{HF_MITSUME}/train/train_000.jsonl.zst", 400000,
                RAW / "train000_head400k.jsonl")
    stream_head(f"{HF_MITSUME}/train/train_001.jsonl.zst", 800000,
                RAW / "train001_head800k.jsonl")
    exclude_readings = ({r["intended_reading"] for r in bench_rows}
                        | {r["intended_reading"] for r in train_rows})
    bench_surfaces = {r["intended_surface"] for r in bench_rows}
    train_surfaces = {r["intended_surface"] for r in train_rows}
    stats, src_kept, seen, kept = Counter(), Counter(), set(), []
    sources = [iter_jsonl_zst(RAW / "dev.jsonl.zst"),
               iter_jsonl_zst(RAW / "test.jsonl.zst"),
               (json.loads(l) for l in
                (RAW / "train000_head400k.jsonl").open(encoding="utf-8")),
               (json.loads(l) for l in
                (RAW / "train001_head800k.jsonl").open(encoding="utf-8"))]
    for it in sources:
        recs = (r for r in it if r["src"] != "wiki"
                and r["output"] not in bench_surfaces
                and r["output"] not in train_surfaces)
        kept += mitsume_phrase_rows(recs, exclude_readings, seen, stats,
                                    src_kept)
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
    return rows, {"pairs": len(pairs), "lm_rows": len(rows)}


# ---------- candidate 2: zenz llm-jp part ----------

def load_zenz(exclude, existing_keys, cap=200000, max_lines=1500000):
    cached = load_cached("zenz_rows.jsonl")
    if cached is not None:
        return cached, {"cached": True, "rows": len(cached)}
    req = urllib.request.Request(ZENZ_URL, headers=UA)
    readings, stats = [], Counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        for line in resp:
            stats["lines_read"] += 1
            if stats["lines_read"] > max_lines:
                break
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                stats["bad_json"] += 1
                continue
            reading = kata_to_hira((r.get("input") or "").strip())
            readings.append(reading)
            # early stop once clearly enough raw material
            if len(readings) >= cap * 3:
                break
    rows, rstats = readings_to_rows(readings, exclude, "zenz",
                                    existing_keys, cap=cap)
    stats.update(rstats)
    stats["source"] = ("Miwa-Keita/zenz-v2.5-dataset "
                       "train_llm-jp-corpus-v3.jsonl head sample "
                       "(ODC-BY 1.0 + Common Crawl Terms; Wikipedia file "
                       "not used)")
    save_rows("zenz_rows.jsonl", rows)
    return rows, dict(stats)


# ---------- candidate 3: mitsume casual + fresh kokkai ----------

def load_mitsume_extra(train_rows, bench_rows, existing_readings, exclude,
                       existing_keys):
    cached = load_cached("mitsume_extra_rows.jsonl")
    if cached is not None:
        return cached, {"cached": True, "rows": len(cached)}
    exclude_readings = ({r["intended_reading"] for r in bench_rows}
                        | {r["intended_reading"] for r in train_rows}
                        | set(existing_readings))
    stats, src_kept, seen = Counter(), Counter(), set()
    # casual increase: train_002 head, src=casual only
    casual_recs = (r for r in stream_jsonl_zst(
        f"{HF_MITSUME}/train/train_002.jsonl.zst", max_lines=1200000)
        if r.get("src") == "casual")
    kept = mitsume_phrase_rows(casual_recs, exclude_readings, seen, stats,
                               src_kept)
    stats["casual_kept"] = len(kept)
    # fresh kokkai only (wiki excluded)
    fresh_readings = []
    for r in stream_jsonl_zst(f"{HF_MITSUME}/fresh/fresh_sentences.jsonl.zst"):
        stats[f"fresh_raw_{r.get('src')}"] += 1
        if r.get("src") != "kokkai":
            continue
        fresh_readings.append(r.get("reading") or "")
    fresh_rows, fstats = readings_to_rows(fresh_readings, exclude,
                                          "mitsumefresh", existing_keys)
    # drop fresh rows whose suffix duplicates a casual/existing reading
    fresh_rows = [r for r in fresh_rows
                  if r["intended_reading"] not in seen
                  and r["intended_reading"] not in exclude_readings]
    stats["fresh"] = fstats
    stats["fresh_kept"] = len(fresh_rows)
    rows = kept + fresh_rows
    stats["kept"] = len(rows)
    stats["src_kept_casual"] = dict(src_kept)
    stats["source"] = ("mitsume train_002 head src=casual (ODC-BY 1.0) + "
                       "fresh src=kokkai (CC BY 4.0); fresh wiki excluded")
    save_rows("mitsume_extra_rows.jsonl", rows)
    return rows, dict(stats)


# ---------- candidate 4: technical docs Japanese ----------

def github_md_files(repo, prefix):
    url = f"https://api.github.com/repos/{repo}/git/trees/main?recursive=1"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        tree = json.load(r)
    return [x["path"] for x in tree["tree"]
            if x["path"].startswith(prefix)
            and x["path"].endswith((".md", ".mdx"))]


def fetch_text(url):
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read().decode("utf-8", "replace")
    except Exception:
        return ""


def md_to_sentences(text):
    # drop front matter, code fences, html, links/images, tables, headings
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\{\{.*?\}\}", "", text, flags=re.S)
    sents = []
    for line in text.splitlines():
        line = line.strip().lstrip("#>-*0123456789. ").strip()
        if not line or line.startswith("|") or "http" in line:
            continue
        if not re.search(r"[ぁ-んァ-ヶ一-龠]", line):
            continue
        for s in re.split(r"(?<=。)", line):
            s = s.strip()
            if 8 <= len(s) <= 60 and re.search(r"[ぁ-ん]", s):
                sents.append(s)
    return sents


def load_tech(exclude, existing_keys):
    cached = load_cached("tech_rows.jsonl")
    if cached is not None:
        return cached, {"cached": True, "rows": len(cached)}
    stats = Counter()
    urls = []
    for repo, prefix in (("kubernetes/website", "content/ja/"),
                         ("reactjs/ja.react.dev", "src/content/")):
        files = github_md_files(repo, prefix)
        stats[f"files_{repo}"] = len(files)
        urls += [f"https://raw.githubusercontent.com/{repo}/main/{p}"
                 for p in files]
    with ThreadPoolExecutor(max_workers=8) as ex:
        texts = list(ex.map(fetch_text, urls))
    stats["files_fetched_nonempty"] = sum(1 for t in texts if t)
    sents = []
    for t in texts:
        sents += md_to_sentences(t)
    stats["sentences"] = len(sents)
    sents = sorted(set(sents))
    stats["unique_sentences"] = len(sents)
    rows, rstats = sentences_to_rows(sents, exclude, "tech", existing_keys)
    stats.update(rstats)
    stats["source"] = ("kubernetes/website content/ja (CC BY 4.0) + "
                       "reactjs/ja.react.dev src/content (CC BY 4.0); "
                       "HF docs ja not found in repos checked")
    save_rows("tech_rows.jsonl", rows)
    return rows, dict(stats)


# ---------- candidate 5: RealPersonaChat / Wiktionary (CC BY-SA) ----------

def load_rpc(exclude, existing_keys, cap=150000):
    cached = load_cached("rpc_rows.jsonl")
    if cached is not None:
        return cached, {"cached": True, "rows": len(cached)}
    req = urllib.request.Request(RPC_URL, headers=UA)
    readings, stats = [], Counter()
    with urllib.request.urlopen(req, timeout=120) as resp:
        for line in resp:
            stats["lines_read"] += 1
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            reading = kata_to_hira((r.get("reading") or "").strip())
            if reading:
                readings.append(reading)
    rows, rstats = readings_to_rows(readings, exclude, "rpc",
                                    existing_keys, cap=cap)
    stats.update(rstats)
    stats["source"] = ("RealPersonaChat via Miwa-Keita/azooKey-agentic-corpus "
                       "real-persona-chat/data.jsonl reading field "
                       "(CC BY-SA 4.0)")
    save_rows("rpc_rows.jsonl", rows)
    return rows, dict(stats)


def load_wiktionary(exclude_readings, cap=100000):
    cached = load_cached("wikt_rows.jsonl")
    if cached is not None:
        return cached, {"cached": True, "rows": len(cached)}
    req = urllib.request.Request(WIKT_URL, headers=UA)
    rows, stats, seen = [], Counter(), set()
    with urllib.request.urlopen(req, timeout=120) as resp:
        for line in resp:
            stats["lines_read"] += 1
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("pos") == "romanization":
                stats["skipped_romanization"] += 1
                continue
            reading = None
            for s in r.get("sounds") or []:
                other = s.get("other") or ""
                if other and re.fullmatch(r"[ァ-ヶー]+", other):
                    reading = kata_to_hira(other)
                    break
            if reading is None:
                for f in r.get("forms") or []:
                    ruby = f.get("ruby")
                    if ruby:
                        cand = "".join(p[1] for p in ruby if len(p) > 1)
                        if re.fullmatch(r"[ァ-ヶー]+", cand):
                            reading = kata_to_hira(cand)
                            break
            if reading is None and re.fullmatch(r"[ぁ-んー]+",
                                                r.get("word") or ""):
                reading = r["word"]
            if not reading or not (3 <= len(reading) <= 12):
                stats["no_kana_reading"] += 1
                continue
            if reading in exclude_readings or reading in seen:
                stats["excluded_overlap_or_dup"] += 1
                continue
            seen.add(reading)
            rows.append({"left_context": "", "left_reading": "",
                         "intended_reading": reading})
            if len(rows) >= cap:
                stats["cap_reached"] = cap
                break
    stats["rows"] = len(rows)
    stats["source"] = ("kaikki.org Japanese extract of English Wiktionary, "
                       "headword readings (CC BY-SA 4.0)")
    save_rows("wikt_rows.jsonl", rows)
    return rows, dict(stats)


# ---------- evaluation (same as improvement9) ----------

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
    with Pool(3, initializer=_init_worker, initargs=(lm,)) as p:
        lists = p.map(_gen, rows, chunksize=8)
    return [[[c, s] for c, s in lst] for lst in lists]


def evaluate_condition(name, lm, dictionary, freq, calib, valid):
    for r in calib + valid:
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
    print(f"{name}: obj={objective:.4f} th={th} calib errR1="
          f"{gated_cal['error_r1']:.3f} cleanFalse="
          f"{gated_cal['clean_false_correction']:.3f} R50="
          f"{ungated_cal['error_recall50']:.3f} | valid errR1="
          f"{valid_gated['error_r1']:.3f} cleanFalse="
          f"{valid_gated['clean_false_correction']:.3f}", flush=True)
    return {
        "threshold": th, "op_clean_le_20": op20,
        "selection_objective_calibration": objective,
        "calibration_ungated": ungated_cal,
        "calibration_gated": gated_cal, "calibration_curve": curve,
        "validation_ungated": valid_ungated,
        "validation_gated": valid_gated,
    }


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

    tatoeba, tatoeba_stats = load_tatoeba_full(exclude)
    print("tatoeba", tatoeba_stats, flush=True)
    mitsume, mitsume_stats = load_mitsume_big(train, bench)
    print("mitsume kept", len(mitsume), flush=True)
    balance, balance_stats = flick_rows(fetch("flick_balance.txt", FLICK_URL))
    hp, hp_stats = flick_rows(fetch("flick_hp.txt", FLICK_HP_URL))
    print("flick balance", balance_stats, "hp", hp_stats, flush=True)

    existing_keys = {(r["left_reading"], r["intended_reading"])
                     for r in tatoeba}
    existing_keys |= {(r.get("left_reading", ""), r["intended_reading"])
                      for r in train}
    existing_keys |= {("", r["intended_reading"]) for r in mitsume}
    existing_keys |= {("", r["intended_reading"]) for r in hp}
    existing_readings = {r["intended_reading"] for r in mitsume}

    zenz, zenz_stats = load_zenz(exclude, existing_keys)
    print("zenz", json.dumps(zenz_stats, ensure_ascii=False), flush=True)
    mitsume_extra, mextra_stats = load_mitsume_extra(
        train, bench, existing_readings, exclude, existing_keys)
    print("mitsume_extra", json.dumps(mextra_stats, ensure_ascii=False),
          flush=True)
    tech, tech_stats = load_tech(exclude, existing_keys)
    print("tech", json.dumps(tech_stats, ensure_ascii=False), flush=True)
    rpc, rpc_stats = load_rpc(exclude, existing_keys)
    print("rpc", json.dumps(rpc_stats, ensure_ascii=False), flush=True)
    wikt_exclude = exclude | existing_readings | \
        {r["intended_reading"] for r in train}
    wikt, wikt_stats = load_wiktionary(wikt_exclude)
    print("wikt", json.dumps(wikt_stats, ensure_ascii=False), flush=True)

    base_dictionary = {r["intended_reading"] for r in train} | \
        {r["intended_reading"] for r in balance}
    base_freq = Counter(r["intended_reading"] for r in train)
    dictionary = set(base_dictionary) | \
        {r["intended_reading"] for r in mitsume} | \
        {r["intended_reading"] for r in hp}
    freq = Counter(base_freq)
    freq.update(r["intended_reading"] for r in mitsume)
    freq.update(r["intended_reading"] for r in hp)

    base_parts = [(train, 1.0), (hp, 0.3), (tatoeba, 0.6), (mitsume, 0.3)]
    cand = {
        "c2_zenz": (zenz, [0.3, 0.6]),
        "c3_mitsume_extra": (mitsume_extra, [0.3, 0.6]),
        "c4_tech": (tech, [0.3, 0.6, 1.0]),
        "c5_rpc": (rpc, [0.3, 0.6]),
        "c5_wikt": (wikt, [0.3, 0.6]),
    }
    publishable = ["c2_zenz", "c3_mitsume_extra", "c4_tech"]

    results = {"protocol": {
        "selection": "OOD calibration objective (improvement3 definition); "
                     "singles first, combos of candidates beating base, "
                     "final=max objective; validation check only; "
                     "benchmark+real slices ONCE with final config.",
        "frozen_params": FROZEN,
        "base": "improvement7 combo (train w1.0 + Flick HP w0.3 + "
                "Tatoeba full w0.6 + mitsume big w0.3), bench 56.3%",
        "licences": "c2 zenz llm-jp part ODC-BY 1.0 + Common Crawl Terms "
                    "(Wikipedia excluded); c3 mitsume casual ODC-BY 1.0, "
                    "fresh kokkai CC BY 4.0 (wiki excluded); c4 K8s ja + "
                    "React ja CC BY 4.0; c5 RealPersonaChat CC BY-SA 4.0, "
                    "Wiktionary CC BY-SA 4.0 (effect measurement; "
                    "publishable combo excludes c5); Tatoeba CC BY 2.0 FR; "
                    "Flick MIT",
    }, "data_stats": {"tatoeba_full": tatoeba_stats,
                      "mitsume_big": mitsume_stats,
                      "flick_balance": balance_stats, "flick_hp": hp_stats,
                      "c2_zenz": zenz_stats,
                      "c3_mitsume_extra": mextra_stats,
                      "c4_tech": tech_stats, "c5_rpc": rpc_stats,
                      "c5_wikt": wikt_stats},
        "conditions": {}}
    if (HERE / "results.json").exists():
        prev = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        results["conditions"] = prev.get("conditions", {})
        print("resuming, done:", list(results["conditions"]), flush=True)

    def save():
        (HERE / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8")

    def run_condition(name, parts):
        if name in results["conditions"]:
            return results["conditions"][name]
        lm = WeightedCharLM()
        lm.train_weighted(parts)
        res = evaluate_condition(name, lm, dictionary, freq, calib, valid)
        res["lm_training"] = [{"rows": len(rows), "weight": w}
                              for rows, w in parts]
        results["conditions"][name] = res
        save()
        del lm
        return res

    run_condition("base", base_parts)
    best_single = {}
    for cname, (rows, weights) in cand.items():
        objs = {}
        for w in weights:
            name = f"{cname}_w{w}"
            res = run_condition(name, base_parts + [(rows, w)])
            objs[w] = res["selection_objective_calibration"]
        best_w = max(objs, key=objs.get)
        best_single[cname] = {"weight": best_w, "objective": objs[best_w]}
    results["best_single"] = best_single
    base_obj = results["conditions"]["base"]["selection_objective_calibration"]
    effective = [c for c in cand if best_single[c]["objective"] > base_obj]
    results["effective_candidates"] = effective
    print(f"base obj={base_obj:.4f} effective={effective} "
          f"best_single={best_single}", flush=True)
    save()

    combo_defs = {}
    pub_eff = [c for c in effective if c in publishable]
    if pub_eff:
        combo_defs["combo_publishable"] = base_parts + [
            (cand[c][0], best_single[c]["weight"]) for c in pub_eff]
    if effective and set(effective) != set(pub_eff):
        combo_defs["combo_all"] = base_parts + [
            (cand[c][0], best_single[c]["weight"]) for c in effective]
    if not combo_defs:
        # nothing beat base singly; still test all-publishable at w0.3
        combo_defs["combo_publishable_w03"] = base_parts + [
            (cand[c][0], 0.3) for c in publishable]
    for name, parts in combo_defs.items():
        run_condition(name, parts)
    results["combo_definitions"] = {
        k: [w for _rows, w in v[len(base_parts):]]
        for k, v in combo_defs.items()}
    save()

    final_name = max(results["conditions"],
                     key=lambda n: results["conditions"][n]
                     ["selection_objective_calibration"])
    th = results["conditions"][final_name]["threshold"]
    print(f"final selected: {final_name} obj="
          f"{results['conditions'][final_name]['selection_objective_calibration']:.4f} "
          f"th={th}", flush=True)
    results["final_config"] = {"condition": final_name, "threshold": th,
                               "pool": "v1", "feature_mode": "base"}

    # rebuild final LM
    if final_name == "base":
        final_parts = base_parts
    elif final_name in combo_defs:
        final_parts = combo_defs[final_name]
    else:
        cname = final_name.rsplit("_w", 1)[0]
        w = float(final_name.rsplit("_w", 1)[1])
        final_parts = base_parts + [(cand[cname][0], w)]
    lm = WeightedCharLM()
    lm.train_weighted(final_parts)
    for r in calib + valid:
        lm.left_reading[r["left_context"]] = r["left_reading"]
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
    # bootstrap CI for gated overall R@1 vs 56%
    correct = []
    for i, (r, cands) in enumerate(zip(bench, bench_lists)):
        top1 = cands[0][0]
        if top1 != r["input_kana"] and probs_bench[i] < th:
            top1 = r["input_kana"]
        correct.append(1 if top1 == r["intended_reading"] else 0)
    rng = random.Random(20261217)
    n = len(correct)
    boots = sorted(sum(correct[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(10000))
    boot = {"overall_r1": sum(correct) / n, "n": n,
            "ci95": [boots[250], boots[9750]],
            "p_gt_0.56": sum(1 for b in boots if b > 0.56) / len(boots),
            "p_gt_0.563": sum(1 for b in boots if b > 0.563) / len(boots)}
    print(f"benchmark final gated overall={bench_gated['overall_r1']:.3f} "
          f"err={bench_gated['error_r1']:.3f} cleanFalse="
          f"{bench_gated['clean_false_correction']:.3f} prec="
          f"{bench_gated['correction_precision']:.3f} harmful="
          f"{bench_gated['harmful_correction']:.3f} R50="
          f"{bench_ungated['error_recall50']:.3f} boot={boot}", flush=True)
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
                                  "per_type": per_type,
                                  "bootstrap_overall_r1": boot}
    results["real_slices"] = real
    save()
    if RAW.exists():
        shutil.rmtree(RAW)
        print("deleted raw_tmp", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
