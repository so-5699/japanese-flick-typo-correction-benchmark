#!/usr/bin/env python3
"""Corrector v2: candidate-generation hole filling on top of training/corrector.py.

Added channel operations (costs are channel costs, before cost_scale):
  * observed centre tap -> direction chars of neighbouring keys
    (inverse of adjacent_key_tap; previously structurally ungenerable)
  * observed direction char -> other-direction chars of neighbouring keys
    (adjacent_key_other_direction, seen in JWTD slice; low-trust tier)
  * modifier composition: dakuten/small/plain variants of geometric
    substitution candidates at +compose_cost, and geometric substitutions
    of the plain base when the observed char itself carries a modifier
  * optional LM-guided general kana insertion (top-K by LM logprob at the
    beam state's context, at most one per candidate) for general deletion
  * configurable transposition / insertion costs and beam width

The original corrector is not modified; this module subclasses it.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
from corrector import (  # noqa: E402
    ADD_MODIFIER, DAKUTEN_OMISSION, INSERTABLE, KANA_INFO, KEYS,
    SMALL_OMISSION, Corrector, substitution_candidates,
)

ALL_KANA = (
    "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほ"
    "まみむめもやゆよらりるれろわをんー"
    "がぎぐげござじずぜぞだぢづでどばびぶべぼぱぴぷぺぽ"
    "ぁぃぅぇぉゃゅょっゎ"
)


def _neighbours(info):
    for key, (x, y, dirs) in KEYS.items():
        if abs(x - info["x"]) + abs(y - info["y"]) == 1:
            yield key, dirs


def substitution_candidates_v2(observed: str, adj_tap_cost=2.4,
                               adj_other_cost=2.9, compose_cost=0.7,
                               compose=True):
    """Yield (candidate_char, channel_cost); superset of v1 candidates."""
    seen = {}

    def offer(ch, cost):
        if ch != observed and (ch not in seen or cost < seen[ch]):
            seen[ch] = cost

    for ch, cost in substitution_candidates(observed):
        offer(ch, cost)

    base = DAKUTEN_OMISSION.get(observed) or SMALL_OMISSION.get(observed) \
        or observed
    info = KANA_INFO.get(base)
    if info:
        direction = info["direction"]
        for _key, dirs in _neighbours(info):
            for d, ch in dirs.items():
                if direction == "center" and d != "center":
                    offer(ch, adj_tap_cost)
                elif direction != "center" and d not in ("center", direction):
                    offer(ch, adj_other_cost)
        if base != observed:
            for ch, cost in substitution_candidates(base):
                offer(ch, cost + 0.5)

    if compose:
        for ch, cost in list(seen.items()):
            for mod in ADD_MODIFIER.get(ch, []):
                offer(mod, cost + compose_cost)
            plain = DAKUTEN_OMISSION.get(ch) or SMALL_OMISSION.get(ch)
            if plain:
                offer(plain, cost + compose_cost)
    return seen.items()


class CorrectorV2(Corrector):
    def __init__(self, lm, adj_tap_cost=2.4, adj_other_cost=2.9,
                 compose_cost=0.7, compose=True,
                 transposition_cost=1.7, insert_costs=None,
                 general_insert_topk=0, general_insert_cost=2.6,
                 beam_group_cap=1.0, pool_diversity_lambda=0.0,
                 **kwargs):
        super().__init__(lm, **kwargs)
        self.adj_tap_cost = adj_tap_cost
        self.adj_other_cost = adj_other_cost
        self.compose_cost = compose_cost
        self.compose = compose
        self.transposition_cost = transposition_cost
        self.insert_costs = dict(INSERTABLE if insert_costs is None
                                 else insert_costs)
        self.general_insert_topk = general_insert_topk
        self.general_insert_cost = general_insert_cost
        self.beam_group_cap = beam_group_cap
        self.pool_diversity_lambda = pool_diversity_lambda
        self._insert_cache = {}
        self._lp_cache = {}

    def _subs(self, ch):
        if ch not in self._sub_cache:
            self._sub_cache[ch] = list(substitution_candidates_v2(
                ch, self.adj_tap_cost, self.adj_other_cost,
                self.compose_cost, self.compose))
        return self._sub_cache[ch]

    def _lp(self, ctx, ch):
        key = (ctx[-(self.lm.order - 1):], ch)
        v = self._lp_cache.get(key)
        if v is None:
            v = self.lm.logprob(ctx, ch)
            self._lp_cache[key] = v
        return v

    def _general_inserts(self, ctx):
        suffix = ctx[-(self.lm.order - 1):]
        if suffix not in self._insert_cache:
            scored = sorted(
                ((self._lp(ctx, ch), ch) for ch in ALL_KANA
                 if ch not in self.insert_costs),
                reverse=True)
            self._insert_cache[suffix] = [
                ch for _, ch in scored[:self.general_insert_topk]]
        return self._insert_cache[suffix]

    def correct(self, left_context: str, input_kana: str, top_k=10):
        left_reading = self.lm.left_reading.get(left_context, "")
        n = len(input_kana)
        init_ctx = ("\x02" * (self.lm.order - 1)
                    + (left_reading + "\x04" if left_reading else ""))
        beam = [(0.0, 0, "", 0.0, 0, 0, 0)]
        finished = []
        for _step in range(n + 4):
            nxt = {}
            for score, i, out, cost, edits, inserts, gen_ins in beam:
                ctx = init_ctx + out
                if i >= n:
                    finished.append((
                        score + self.lm_weight * self._lp(ctx, "\x03"),
                        out, cost))
                    if edits < self.max_edits and inserts < 2:
                        for ch, icost in self.insert_costs.items():
                            ncost = cost + icost
                            if ncost <= self.max_cost:
                                finished.append((
                                    score + self.lm_weight * (
                                        self._lp(ctx, ch)
                                        + self._lp(ctx + ch, "\x03")),
                                    out + ch, ncost))
                    if (self.general_insert_topk and gen_ins < 1
                            and edits < self.max_edits):
                        for ch in self._general_inserts(ctx):
                            ncost = cost + self.general_insert_cost
                            if ncost <= self.max_cost:
                                finished.append((
                                    score + self.lm_weight * (
                                        self._lp(ctx, ch)
                                        + self._lp(ctx + ch, "\x03"))
                                    - self.cost_scale
                                    * self.general_insert_cost
                                    + self.length_bonus,
                                    out + ch, ncost))
                    continue

                def push(ni, nout, add_cost, add_edits, n_inserts, n_gen,
                         emitted):
                    ncost = cost + add_cost
                    if ncost > self.max_cost \
                            or edits + add_edits > self.max_edits:
                        return
                    s, c = score, ctx
                    for ch in emitted:
                        s += (self.lm_weight * self._lp(c, ch)
                              + self.length_bonus)
                        c += ch
                    s -= self.cost_scale * add_cost
                    key = (ni, nout)
                    if key not in nxt or s > nxt[key][0]:
                        nxt[key] = (s, ni, nout, ncost, edits + add_edits,
                                    n_inserts, n_gen)

                obs = input_kana[i]
                push(i + 1, out + obs, 0.0, 0, inserts, gen_ins, obs)
                if edits < self.max_edits:
                    for cand, scost in self._subs(obs):
                        push(i + 1, out + cand, scost, 1, inserts, gen_ins,
                             cand)
                    dcost = 1.8 if (out and out[-1] == obs) else 3.5
                    push(i + 1, out, dcost, 1, inserts, gen_ins, "")
                    if inserts < 2:
                        for ch, icost in self.insert_costs.items():
                            if not out or out[-1] != ch:
                                push(i, out + ch, icost, 1, inserts + 1,
                                     gen_ins, ch)
                    if self.general_insert_topk and gen_ins < 1:
                        for ch in self._general_inserts(ctx):
                            if not out or out[-1] != ch:
                                push(i, out + ch, self.general_insert_cost,
                                     1, inserts, gen_ins + 1, ch)
                    if i + 1 < n and input_kana[i + 1] != obs:
                        pair = input_kana[i + 1] + obs
                        push(i + 2, out + pair, self.transposition_cost,
                             1, inserts, gen_ins, pair)
            if not nxt:
                break
            ordered = sorted(nxt.values(), reverse=True)
            if self.beam_group_cap < 1.0:
                cap = max(4, int(self.beam_width * self.beam_group_cap))
                counts, beam, rest = {}, [], []
                for st in ordered:
                    group = (st[1], st[4])  # (consumed, edits)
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
        for score, i, out, cost, edits, inserts, gen_ins in beam:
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

    def _diversify(self, ranked, top_k):
        # Greedy MMR-style pool selection with incremental max-similarity.
        # Top-1 is unchanged.
        def bigrams(s):
            return {s[i:i + 2] for i in range(len(s) - 1)} or {s}
        grams = [bigrams(c) for c, _ in ranked]
        n = len(ranked)
        max_sim = [0.0] * n
        selected = [0]
        alive = [True] * n
        alive[0] = False
        while len(selected) < top_k:
            j = selected[-1]
            gj = grams[j]
            for i in range(n):
                if alive[i]:
                    sim = len(grams[i] & gj) / max(1, len(grams[i] | gj))
                    if sim > max_sim[i]:
                        max_sim[i] = sim
            best_i, best_v = None, None
            for i in range(n):
                if alive[i]:
                    v = ranked[i][1] - self.pool_diversity_lambda * max_sim[i]
                    if best_v is None or v > best_v:
                        best_i, best_v = i, v
            if best_i is None:
                break
            selected.append(best_i)
            alive[best_i] = False
        return [ranked[i] for i in selected]
