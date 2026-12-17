#!/usr/bin/env python3
"""Reference baseline corrector for Japanese flick-input typos.

Channel model + character n-gram LM, beam search over edit operations.
Input: left context (surface) + observed kana.  Output: top-k corrected
readings (the original input is always included as a candidate).

This is deliberately small and dependency-free so IME developers can read,
copy and adapt it.  It corrects the kana reading only; kana-kanji conversion
is left to the IME's converter (candidate-merge style integration).

Scoring:  score = lm_weight * log P_LM(reading | left context)
                  - cost_scale * channel_cost
Channel costs are the prior costs from the benchmark design; the LM is a
character trigram trained on the intended readings in train.jsonl.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

KEYS = {
    "あ": (0, 0, {"center": "あ", "left": "い", "up": "う", "right": "え", "down": "お"}),
    "か": (1, 0, {"center": "か", "left": "き", "up": "く", "right": "け", "down": "こ"}),
    "さ": (2, 0, {"center": "さ", "left": "し", "up": "す", "right": "せ", "down": "そ"}),
    "た": (0, 1, {"center": "た", "left": "ち", "up": "つ", "right": "て", "down": "と"}),
    "な": (1, 1, {"center": "な", "left": "に", "up": "ぬ", "right": "ね", "down": "の"}),
    "は": (2, 1, {"center": "は", "left": "ひ", "up": "ふ", "right": "へ", "down": "ほ"}),
    "ま": (0, 2, {"center": "ま", "left": "み", "up": "む", "right": "め", "down": "も"}),
    "や": (1, 2, {"center": "や", "up": "ゆ", "down": "よ"}),
    "ら": (2, 2, {"center": "ら", "left": "り", "up": "る", "right": "れ", "down": "ろ"}),
    "わ": (1, 3, {"center": "わ", "left": "を", "up": "ん", "right": "ー"}),
}
KANA_INFO = {}
for key, (x, y, dirs) in KEYS.items():
    for direction, kana in dirs.items():
        KANA_INFO[kana] = {"key": key, "x": x, "y": y, "direction": direction}

DAKUTEN_OMISSION = {
    "が": "か", "ぎ": "き", "ぐ": "く", "げ": "け", "ご": "こ",
    "ざ": "さ", "じ": "し", "ず": "す", "ぜ": "せ", "ぞ": "そ",
    "だ": "た", "ぢ": "ち", "づ": "つ", "で": "て", "ど": "と",
    "ば": "は", "び": "ひ", "ぶ": "ふ", "べ": "へ", "ぼ": "ほ",
    "ぱ": "は", "ぴ": "ひ", "ぷ": "ふ", "ぺ": "へ", "ぽ": "ほ", "ゔ": "う",
}
SMALL_OMISSION = {
    "ぁ": "あ", "ぃ": "い", "ぅ": "う", "ぇ": "え", "ぉ": "お",
    "ゃ": "や", "ゅ": "ゆ", "ょ": "よ", "っ": "つ", "ゎ": "わ",
}
# observed plain -> candidate modified (omission correction, cheap)
ADD_MODIFIER = {}
for mod, plain in {**DAKUTEN_OMISSION, **SMALL_OMISSION}.items():
    ADD_MODIFIER.setdefault(plain, []).append(mod)

INSERTABLE = {"っ": 1.1, "ん": 2.0, "ー": 2.0, "ゃ": 0.7, "ゅ": 0.7, "ょ": 0.7}


def substitution_candidates(observed: str):
    """Yield (candidate_char, channel_cost) for one observed kana."""
    seen = {}
    def offer(ch, cost):
        if ch != observed and (ch not in seen or cost < seen[ch]):
            seen[ch] = cost
    # dakuten / small-kana omission: candidate adds the modifier
    for mod in ADD_MODIFIER.get(observed, []):
        offer(mod, 0.7)
    # extra modifier: candidate removes it
    if observed in DAKUTEN_OMISSION:
        offer(DAKUTEN_OMISSION[observed], 1.2)
    if observed in SMALL_OMISSION:
        offer(SMALL_OMISSION[observed], 1.2)
    info = KANA_INFO.get(observed)
    if info:
        key, direction = info["key"], info["direction"]
        # intended was a flick, observed is the centre tap (flick too short)
        if direction == "center":
            for d, ch in KEYS[key][2].items():
                if d != "center":
                    offer(ch, 1.0)
        else:
            # same key, wrong direction (incl. centre)
            for d, ch in KEYS[key][2].items():
                if ch != observed:
                    offer(ch, 1.6 if d != "center" else 1.0)
        # neighbouring keys: same direction, and centre tap
        for other_key, (x, y, dirs) in KEYS.items():
            if abs(x - info["x"]) + abs(y - info["y"]) != 1:
                continue
            if direction in dirs:
                offer(dirs[direction], 1.8)
            offer(dirs["center"], 2.2)
    return seen.items()


class CharLM:
    """Character trigram LM with add-k smoothing, trained on readings."""

    def __init__(self, order=3, k=0.1):
        self.order = order
        self.k = k
        self.counts = defaultdict(Counter)   # context -> Counter(char)
        self.context_totals = Counter()
        self.vocab = set()
        self.left_reading = {}               # left_context surface -> reading

    def train(self, rows):
        for r in rows:
            self.left_reading.setdefault(r["left_context"], r.get("left_reading", ""))
            # With-context and no-context versions, so unseen left contexts
            # at inference time still get a trained phrase-start distribution.
            for seq in ("\x02" * (self.order - 1) + r.get("left_reading", "")
                        + "\x04" + r["intended_reading"] + "\x03",
                        "\x02" * (self.order - 1) + r["intended_reading"] + "\x03"):
                for i in range(self.order - 1, len(seq)):
                    ctx = seq[i - self.order + 1:i]
                    self.counts[ctx][seq[i]] += 1
                    self.context_totals[ctx] += 1
                    self.vocab.add(seq[i])
        self.vocab_size = len(self.vocab) + 1

    def logprob(self, context: str, ch: str) -> float:
        ctx = context[-(self.order - 1):].rjust(self.order - 1, "\x02")
        c = self.counts.get(ctx, {}).get(ch, 0)
        total = self.context_totals.get(ctx, 0)
        return math.log((c + self.k) / (total + self.k * self.vocab_size))

    def score(self, left_reading: str, reading: str) -> float:
        ctx = "\x02" * (self.order - 1) + (left_reading + "\x04" if left_reading else "")
        total = 0.0
        for ch in reading + "\x03":
            total += self.logprob(ctx, ch)
            ctx += ch
        return total

    def save(self, path: Path):
        data = {
            "order": self.order, "k": self.k, "vocab_size": self.vocab_size,
            "counts": {ctx: dict(c) for ctx, c in self.counts.items()},
            "context_totals": dict(self.context_totals),
            "left_reading": self.left_reading,
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path):
        data = json.loads(path.read_text(encoding="utf-8"))
        lm = cls(order=data["order"], k=data["k"])
        lm.vocab_size = data["vocab_size"]
        lm.counts = defaultdict(Counter, {ctx: Counter(c) for ctx, c in data["counts"].items()})
        lm.context_totals = Counter(data["context_totals"])
        lm.left_reading = data["left_reading"]
        return lm


class Corrector:
    def __init__(self, lm: CharLM, lm_weight=1.0, cost_scale=1.0,
                 beam_width=200, max_edits=3, max_cost=7.0, length_bonus=0.0):
        self.lm = lm
        self.lm_weight = lm_weight
        self.cost_scale = cost_scale
        self.length_bonus = length_bonus
        self.beam_width = beam_width
        self.max_edits = max_edits
        self.max_cost = max_cost
        self._sub_cache = {}

    def _subs(self, ch):
        if ch not in self._sub_cache:
            self._sub_cache[ch] = list(substitution_candidates(ch))
        return self._sub_cache[ch]

    def correct(self, left_context: str, input_kana: str, top_k=10):
        """Return [(reading, score), ...] best first; original always included."""
        left_reading = self.lm.left_reading.get(left_context, "")
        n = len(input_kana)
        # state: (score, i, out, channel_cost, edits, inserts_used)
        init_ctx = "\x02" * (self.lm.order - 1) + (left_reading + "\x04" if left_reading else "")
        beam = [(0.0, 0, "", 0.0, 0, 0)]
        finished = []
        for _step in range(n + 4):
            nxt = {}
            for score, i, out, cost, edits, inserts in beam:
                ctx = init_ctx + out
                if i >= n:
                    finished.append((score + self.lm_weight * self.lm.logprob(ctx, "\x03"),
                                     out, cost))
                    # trailing insertion (e.g. dropped final っ/ん)
                    if edits < self.max_edits and inserts < 2:
                        for ch, icost in INSERTABLE.items():
                            ncost = cost + icost
                            if ncost <= self.max_cost:
                                finished.append((
                                    score + self.lm_weight * (
                                        self.lm.logprob(ctx, ch)
                                        + self.lm.logprob(ctx + ch, "\x03")),
                                    out + ch, ncost))
                    continue

                def push(ni, nout, add_cost, add_edits, n_inserts, emitted):
                    ncost = cost + add_cost
                    if ncost > self.max_cost or edits + add_edits > self.max_edits:
                        return
                    s, c = score, ctx
                    for ch in emitted:
                        s += self.lm_weight * self.lm.logprob(c, ch) + self.length_bonus
                        c += ch
                    s -= self.cost_scale * add_cost
                    key = (ni, nout)
                    if key not in nxt or s > nxt[key][0]:
                        nxt[key] = (s, ni, nout, ncost, edits + add_edits, n_inserts)

                obs = input_kana[i]
                push(i + 1, out + obs, 0.0, 0, inserts, obs)                     # copy
                if edits < self.max_edits:
                    for cand, scost in self._subs(obs):                          # substitute
                        push(i + 1, out + cand, scost, 1, inserts, cand)
                    # delete observed char (double input / extra)
                    dcost = 1.8 if (out and out[-1] == obs) else 3.5
                    push(i + 1, out, dcost, 1, inserts, "")
                    # insert a dropped char before obs
                    if inserts < 2:
                        for ch, icost in INSERTABLE.items():
                            if not out or out[-1] != ch:
                                push(i, out + ch, icost, 1, inserts + 1, ch)
                    # transpose with next char
                    if i + 1 < n and input_kana[i + 1] != obs:
                        pair = input_kana[i + 1] + obs
                        push(i + 2, out + pair, 1.7, 1, inserts, pair)
            if not nxt:
                break
            beam = sorted(nxt.values(), reverse=True)[:self.beam_width]
        # also consider unfinished beam states that consumed everything
        for score, i, out, cost, edits, inserts in beam:
            if i >= n:
                finished.append((score + self.lm_weight * self.lm.logprob(init_ctx + out, "\x03"),
                                 out, cost))
        best = {}
        for score, out, cost in finished:
            if out and (out not in best or score > best[out]):
                best[out] = score
        # original input is always a candidate, scored on the same scale
        orig_score = (self.lm_weight * self.lm.score(left_reading, input_kana)
                      + self.length_bonus * len(input_kana))
        if input_kana not in best or orig_score > best[input_kana]:
            best[input_kana] = orig_score
        return sorted(best.items(), key=lambda kv: -kv[1])[:top_k]


def load_rows(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


if __name__ == "__main__":
    rows = load_rows(HERE / "train.jsonl")
    lm = CharLM()
    lm.train(rows)
    lm.save(HERE / "lm.json")
    print(f"trained LM on {len(rows)} rows, vocab={lm.vocab_size}, contexts={len(lm.counts)}")
    corrector = Corrector(lm)
    for left, kana in [("明日は", "うんとうする"), ("新しい", "ぱそかんをかう"),
                       ("運動を", "はじめる"), ("誕生日に", "たんしようひ")]:
        print(left, kana, "->", [r for r, _ in corrector.correct(left, kana, top_k=5)])
