#!/usr/bin/env python3
"""Generate context-aware flick-error training data (synthetic, template-based).

Design goals, to avoid duplicating Flick-Error-Dataset (word-level, same-length
single substitution, no labels / negatives / context):
  * phrase-level records with a left context and an intended surface form
  * error types beyond single substitution: deletion, insertion, transposition,
    two errors, dakuten / small-kana omission, no-error negatives (~20%)
  * per-record labels: error type, position, intended/observed char, key, direction
  * mixture ratios skewed by the JWTD-based estimate in ../jwtd_flick_estimate.md
    (same-key family largest, then dakuten/small, then neighbouring keys),
    not uniform
  * seed phrases are combinatorial templates, disjoint from the evaluation
    benchmark (../data.jsonl): any intended reading that appears in the
    benchmark, and any (left_context, input_kana) pair that appears there,
    is excluded.  The benchmark stays evaluation-only.

All seed vocabulary below is hand-written for this dataset; no external corpus
is used, so there are no third-party licence obligations on the generated data.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "data.jsonl"
RNG = random.Random(20261217)
TARGET = 100_000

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
# NOTE (2026-12-18 spec fix): the former "modifier_extra" type
# (seion -> dakuten, full-size -> small kana) was removed entirely: on a
# 12-key flick keyboard the "゛゜小" key is never pressed for the intended
# character, so adding that tap is physically implausible.  The only
# modifier error kept besides omissions is a tap-count shortfall on the
# modifier key itself: intending a handakuten (2 taps) but stopping at
# dakuten (1 tap).
HANDTAKU_MISMATCH = {
    "ぱ": "ば", "ぴ": "び", "ぷ": "ぶ", "ぺ": "べ", "ぽ": "ぼ",
}

# ---------------------------------------------------------------- vocabulary
# (reading, surface, domain)
NOUNS = [
    ("てがみ", "手紙", "daily"), ("にっき", "日記", "daily"), ("しんぶん", "新聞", "daily"),
    ("ざっし", "雑誌", "daily"), ("まんが", "漫画", "entertainment"), ("しょうせつ", "小説", "entertainment"),
    ("えほん", "絵本", "school"), ("きょうかしょ", "教科書", "school"), ("じしょ", "辞書", "school"),
    ("でんしゃ", "電車", "travel"), ("ひこうき", "飛行機", "travel"), ("ふね", "船", "travel"),
    ("くるま", "車", "travel"), ("じてんしゃ", "自転車", "travel"), ("ばいく", "バイク", "travel"),
    ("かばん", "鞄", "daily"), ("くつ", "靴", "daily"), ("ぼうし", "帽子", "daily"),
    ("めがね", "眼鏡", "daily"), ("とけい", "時計", "daily"), ("かさ", "傘", "daily"),
    ("てぶくろ", "手袋", "daily"), ("まふらー", "マフラー", "daily"), ("こーと", "コート", "daily"),
    ("しゃつ", "シャツ", "daily"), ("ずぼん", "ズボン", "daily"), ("すかーと", "スカート", "daily"),
    ("りんご", "りんご", "food"), ("みかん", "みかん", "food"), ("ばなな", "バナナ", "food"),
    ("いちご", "いちご", "food"), ("ぶどう", "ぶどう", "food"), ("もも", "桃", "food"),
    ("すいか", "西瓜", "food"), ("めろん", "メロン", "food"), ("れもん", "レモン", "food"),
    ("とまと", "トマト", "food"), ("きゅうり", "きゅうり", "food"), ("にんじん", "にんじん", "food"),
    ("たまねぎ", "玉ねぎ", "food"), ("じゃがいも", "じゃがいも", "food"), ("きゃべつ", "キャベツ", "food"),
    ("ほうれんそう", "ほうれん草", "food"), ("さかな", "魚", "food"), ("にく", "肉", "food"),
    ("たまご", "卵", "food"), ("ちーず", "チーズ", "food"), ("ばたー", "バター", "food"),
    ("さとう", "砂糖", "food"), ("しお", "塩", "food"), ("しょうゆ", "醤油", "food"),
    ("みそ", "味噌", "food"), ("こめ", "米", "food"), ("むぎ", "麦", "food"),
    ("ぎゅうにゅう", "牛乳", "food"), ("じゅーす", "ジュース", "food"), ("びーる", "ビール", "food"),
    ("わいん", "ワイン", "food"), ("さけ", "酒", "food"), ("ちゃ", "茶", "food"),
    ("でんわ", "電話", "tech"), ("てれび", "テレビ", "tech"), ("らじお", "ラジオ", "tech"),
    ("かめら", "カメラ", "tech"), ("ぱそこん", "パソコン", "tech"), ("すまほ", "スマホ", "tech"),
    ("たぶれっと", "タブレット", "tech"), ("きーぼーど", "キーボード", "tech"), ("まうす", "マウス", "tech"),
    ("もにたー", "モニター", "tech"), ("ぷりんたー", "プリンター", "tech"), ("いやほん", "イヤホン", "tech"),
    ("すぴーかー", "スピーカー", "tech"), ("でんち", "電池", "tech"), ("けーぶる", "ケーブル", "tech"),
    ("しりょう", "資料", "work"), ("かいぎ", "会議", "work"), ("よてい", "予定", "work"),
    ("けいかく", "計画", "work"), ("ほうこく", "報告", "work"), ("れんらく", "連絡", "work"),
    ("しごと", "仕事", "work"), ("ざんぎょう", "残業", "work"), ("きゅうか", "休暇", "work"),
    ("しゅっちょう", "出張", "work"), ("けんしゅう", "研修", "work"), ("めんせつ", "面接", "work"),
    ("しけん", "試験", "school"), ("しゅくだい", "宿題", "school"), ("じゅぎょう", "授業", "school"),
    ("れぽーと", "レポート", "school"), ("ろんぶん", "論文", "school"), ("はっぴょう", "発表", "school"),
    ("じっけん", "実験", "school"), ("かんさつ", "観察", "school"), ("けいさん", "計算", "school"),
    ("かんじ", "漢字", "school"), ("たんご", "単語", "school"), ("ぶんぽう", "文法", "school"),
    ("くすり", "薬", "health"), ("びょういん", "病院", "health"), ("いしゃ", "医者", "health"),
    ("かんごし", "看護師", "health"), ("けんさ", "検査", "health"), ("ちゅうしゃ", "注射", "health"),
    ("ねつ", "熱", "health"), ("せき", "咳", "health"), ("いたみ", "痛み", "health"),
    ("おかね", "お金", "money"), ("ぎんこう", "銀行", "money"), ("よきん", "預金", "money"),
    ("ろーん", "ローン", "money"), ("ぜいきん", "税金", "money"), ("ほけん", "保険", "money"),
    ("きゅうりょう", "給料", "money"), ("やちん", "家賃", "money"), ("でんきだい", "電気代", "money"),
    ("えいが", "映画", "entertainment"), ("おんがく", "音楽", "entertainment"), ("うた", "歌", "entertainment"),
    ("げーむ", "ゲーム", "entertainment"), ("どらま", "ドラマ", "entertainment"), ("あにめ", "アニメ", "entertainment"),
    ("こんさーと", "コンサート", "entertainment"), ("てんらんかい", "展覧会", "entertainment"),
    ("やきゅう", "野球", "sports"), ("さっかー", "サッカー", "sports"), ("てにす", "テニス", "sports"),
    ("ごるふ", "ゴルフ", "sports"), ("すいえい", "水泳", "sports"), ("まらそん", "マラソン", "sports"),
    ("きんとれ", "筋トレ", "sports"), ("よが", "ヨガ", "sports"), ("じょぎんぐ", "ジョギング", "sports"),
    ("てんき", "天気", "weather"), ("あめ", "雨", "weather"), ("ゆき", "雪", "weather"),
    ("かぜ", "風", "weather"), ("くも", "雲", "weather"), ("たいふう", "台風", "weather"),
    ("じしん", "地震", "weather"), ("かみなり", "雷", "weather"), ("にじ", "虹", "weather"),
    ("はな", "花", "daily"), ("き", "木", "daily"), ("もり", "森", "daily"),
    ("やま", "山", "travel"), ("かわ", "川", "travel"), ("うみ", "海", "travel"),
    ("しま", "島", "travel"), ("みずうみ", "湖", "travel"), ("たき", "滝", "travel"),
    ("いぬ", "犬", "daily"), ("ねこ", "猫", "daily"), ("とり", "鳥", "daily"),
    ("うま", "馬", "daily"), ("うし", "牛", "daily"), ("ぶた", "豚", "daily"),
    ("ひつじ", "羊", "daily"), ("やぎ", "山羊", "daily"), ("うさぎ", "兎", "daily"),
    ("さくら", "桜", "daily"), ("もみじ", "紅葉", "daily"), ("ひまわり", "向日葵", "daily"),
    ("つき", "月", "daily"), ("ほし", "星", "daily"), ("たいよう", "太陽", "daily"),
    ("そら", "空", "daily"), ("じめん", "地面", "daily"), ("いし", "石", "daily"),
    ("すな", "砂", "daily"), ("みず", "水", "daily"), ("こおり", "氷", "daily"),
]
# verbs usable after を (transitive-ish, dictionary + polite/past/desire forms)
VERBS = [
    ("かう", "買う"), ("うる", "売る"), ("つくる", "作る"), ("なおす", "直す"),
    ("こわす", "壊す"), ("あける", "開ける"), ("しめる", "閉める"), ("もつ", "持つ"),
    ("おく", "置く"), ("とる", "取る"), ("わたす", "渡す"), ("うけとる", "受け取る"),
    ("おくる", "送る"), ("もらう", "もらう"), ("あげる", "あげる"), ("かりる", "借りる"),
    ("かえす", "返す"), ("さがす", "探す"), ("みつける", "見つける"), ("なくす", "なくす"),
    ("わすれる", "忘れる"), ("おぼえる", "覚える"), ("しらべる", "調べる"), ("かんがえる", "考える"),
    ("きめる", "決める"), ("えらぶ", "選ぶ"), ("くらべる", "比べる"), ("かぞえる", "数える"),
    ("はかる", "測る"), ("ためす", "試す"), ("つかう", "使う"), ("やめる", "やめる"),
    ("はじめる", "始める"), ("おえる", "終える"), ("つづける", "続ける"), ("とめる", "止める"),
    ("うごかす", "動かす"), ("まわす", "回す"), ("おす", "押す"), ("ひく", "引く"),
    ("もちあげる", "持ち上げる"), ("おろす", "下ろす"), ("いれる", "入れる"), ("だす", "出す"),
    ("ならべる", "並べる"), ("かたづける", "片付ける"), ("あらう", "洗う"), ("みがく", "磨く"),
    ("きる", "切る"), ("やく", "焼く"), ("にる", "煮る"), ("あげる", "揚げる"),
    ("たべる", "食べる"), ("のむ", "飲む"), ("かむ", "噛む"), ("なめる", "舐める"),
    ("よむ", "読む"), ("かく", "書く"), ("きく", "聞く"), ("みる", "見る"),
    ("はなす", "話す"), ("おしえる", "教える"), ("ならう", "習う"), ("れんしゅうする", "練習する"),
    ("べんきょうする", "勉強する"), ("ふくしゅうする", "復習する"), ("あんきする", "暗記する"),
    ("ほんやくする", "翻訳する"), ("つうやくする", "通訳する"), ("せつめいする", "説明する"),
    ("しょうかいする", "紹介する"), ("あんないする", "案内する"), ("よやくする", "予約する"),
    ("ちゅうもんする", "注文する"), ("しはらう", "支払う"), ("けいさんする", "計算する"),
    ("きろくする", "記録する"), ("ほぞんする", "保存する"), ("さくじょする", "削除する"),
    ("こうしんする", "更新する"), ("へんこうする", "変更する"), ("かくにんする", "確認する"),
    ("れんらくする", "連絡する"), ("そうだんする", "相談する"), ("しつもんする", "質問する"),
    ("へんじする", "返事する"), ("あいさつする", "挨拶する"), ("しょうかいする", "紹介する"),
    ("うんどうする", "運動する"), ("さんぽする", "散歩する"), ("りょこうする", "旅行する"),
    ("ひっこしする", "引っ越しする"), ("けっこんする", "結婚する"), ("そつぎょうする", "卒業する"),
    ("にゅうがくする", "入学する"), ("しゅうしょくする", "就職する"), ("たいしょくする", "退職する"),
]
PLACES = [
    ("えき", "駅", "travel"), ("くうこう", "空港", "travel"), ("みなと", "港", "travel"),
    ("がっこう", "学校", "school"), ("だいがく", "大学", "school"), ("としょかん", "図書館", "school"),
    ("びょういん", "病院", "health"), ("やっきょく", "薬局", "health"), ("ぎんこう", "銀行", "money"),
    ("ゆうびんきょく", "郵便局", "daily"), ("こうえん", "公園", "daily"), ("いちば", "市場", "shopping"),
    ("すーぱー", "スーパー", "shopping"), ("こんびに", "コンビニ", "shopping"), ("でぱーと", "デパート", "shopping"),
    ("れすとらん", "レストラン", "food"), ("かふぇ", "カフェ", "food"), ("いざかや", "居酒屋", "food"),
    ("ほてる", "ホテル", "travel"), ("りょかん", "旅館", "travel"), ("おんせん", "温泉", "travel"),
    ("びじゅつかん", "美術館", "entertainment"), ("はくぶつかん", "博物館", "entertainment"),
    ("すいぞくかん", "水族館", "entertainment"), ("どうぶつえん", "動物園", "entertainment"),
    ("ゆうえんち", "遊園地", "entertainment"), ("えいがかん", "映画館", "entertainment"),
    ("たいいくかん", "体育館", "sports"), ("ぷーる", "プール", "sports"), ("うんどうじょう", "運動場", "sports"),
    ("かいしゃ", "会社", "work"), ("じむしょ", "事務所", "work"), ("こうじょう", "工場", "work"),
    ("のうじょう", "農場", "work"), ("ぼくじょう", "牧場", "work"), ("ぎょこう", "漁港", "travel"),
    ("じんじゃ", "神社", "travel"), ("おてら", "お寺", "travel"), ("きょうかい", "教会", "travel"),
    ("しろ", "城", "travel"), ("とう", "塔", "travel"), ("はし", "橋", "travel"),
]
ADJECTIVES = [
    ("たかい", "高い"), ("やすい", "安い"), ("おおきい", "大きい"), ("ちいさい", "小さい"),
    ("あたらしい", "新しい"), ("ふるい", "古い"), ("あかるい", "明るい"), ("くらい", "暗い"),
    ("つよい", "強い"), ("よわい", "弱い"), ("はやい", "速い"), ("おそい", "遅い"),
    ("おもい", "重い"), ("かるい", "軽い"), ("あつい", "暑い"), ("さむい", "寒い"),
    ("つめたい", "冷たい"), ("あたたかい", "暖かい"), ("すずしい", "涼しい"), ("むしあつい", "蒸し暑い"),
    ("おいしい", "美味しい"), ("まずい", "まずい"), ("あまい", "甘い"), ("からい", "辛い"),
    ("すっぱい", "酸っぱい"), ("にがい", "苦い"), ("しょっぱい", "しょっぱい"),
    ("うれしい", "嬉しい"), ("かなしい", "悲しい"), ("たのしい", "楽しい"), ("つまらない", "つまらない"),
    ("いそがしい", "忙しい"), ("ひま", "暇"), ("ねむい", "眠い"), ("つかれた", "疲れた"),
    ("いたい", "痛い"), ("かゆい", "痒い"), ("きつい", "きつい"), ("らく", "楽"),
    ("べんり", "便利"), ("ふべん", "不便"), ("かんたん", "簡単"), ("むずかしい", "難しい"),
    ("たいせつ", "大切"), ("ゆうめい", "有名"), ("にんき", "人気"), ("しずか", "静か"),
    ("にぎやか", "賑やか"), ("きれい", "綺麗"), ("きたない", "汚い"), ("あぶない", "危ない"),
    ("あんぜん", "安全"), ("ふしぎ", "不思議"), ("へん", "変"), ("りっぱ", "立派"),
]
TIMES = [
    ("あした", "明日"), ("きょう", "今日"), ("きのう", "昨日"), ("あさ", "朝"),
    ("ひる", "昼"), ("よる", "夜"), ("ゆうがた", "夕方"), ("しゅうまつ", "週末"),
    ("らいしゅう", "来週"), ("せんしゅう", "先週"), ("らいげつ", "来月"), ("せんげつ", "先月"),
    ("ことし", "今年"), ("らいねん", "来年"), ("きょねん", "去年"), ("まいあさ", "毎朝"),
    ("まいばん", "毎晩"), ("ときどき", "時々"), ("たまに", "たまに"), ("すぐに", "すぐに"),
]
LEFT_TEMPLATES = [
    ("{t}は", "{t}は"), ("{t}に", "{t}に"), ("{t}から", "{t}から"),
    ("{p}で", "{p}で"), ("{p}へ", "{p}へ"), ("{p}に", "{p}に"),
    ("{n}を", "{n}を"), ("{n}が", "{n}が"), ("{n}の", "{n}の"),
    ("ちょっと", "ちょっと"), ("まず", "まず"), ("それから", "それから"),
    ("あとで", "あとで"), ("いまから", "今から"), ("これから", "これから"),
]

# Mixture over all records (negatives ~20%).  Error shares follow the JWTD
# estimate: same-key family largest, dakuten/small next, neighbouring keys,
# then length-changing errors (JWTD cannot measure those well, so they are
# given a deliberate floor rather than a JWTD-derived share).
# 2026-12-18 spec fix: modifier_extra (0.04) removed; its share was
# redistributed to same-key / dakuten-omission / adjacent types, and a
# small share (0.005) given to the new modifier_mismatch type.
MIXTURE = {
    "none": 0.20,
    "same_key_direction": 0.17,
    "direction_to_center": 0.10,
    "modifier_omission_dakuten": 0.15,
    "modifier_omission_small": 0.05,
    "modifier_mismatch": 0.005,
    "adjacent_key_same_direction": 0.065,
    "adjacent_key_tap": 0.065,
    "deletion_sokuon": 0.03,
    "deletion": 0.04,
    "insertion_double": 0.05,
    "transposition": 0.04,
    "two_errors": 0.035,
}
assert abs(sum(MIXTURE.values()) - 1.0) < 1e-9

PRIOR_COST = {
    "none": 0.0, "modifier_omission_dakuten": 0.7, "modifier_omission_small": 0.7,
    "modifier_mismatch": 1.0, "direction_to_center": 1.0, "same_key_direction": 1.6,
    "adjacent_key_same_direction": 1.8, "adjacent_key_tap": 2.2,
    "deletion_sokuon": 1.1, "deletion": 2.0, "insertion_double": 1.8,
    "transposition": 1.7, "two_errors": 3.2,
}


def verb_forms(reading: str, surface: str):
    """A few common inflections, only where the transformation is regular."""
    forms = [(reading, surface)]
    if reading.endswith("する"):
        stem_r, stem_s = reading[:-2], surface[:-2]
        forms += [(stem_r + "した", stem_s + "した"),
                  (stem_r + "したい", stem_s + "したい"),
                  (stem_r + "している", stem_s + "している"),
                  (stem_r + "しよう", stem_s + "しよう")]
    elif reading.endswith("る") and len(reading) >= 2:
        forms += [(reading[:-1] + "た", surface[:-1] + "た"),
                  (reading[:-1] + "たい", surface[:-1] + "たい"),
                  (reading[:-1] + "ている", surface[:-1] + "ている")]
    elif reading.endswith("う"):
        forms += [(reading[:-1] + "った", surface[:-1] + "った"),
                  (reading[:-1] + "いたい", surface[:-1] + "いたい")]
    elif reading.endswith("く"):
        forms += [(reading[:-1] + "いた", surface[:-1] + "いた"),
                  (reading[:-1] + "きたい", surface[:-1] + "きたい")]
    elif reading.endswith("す"):
        forms += [(reading[:-1] + "した", surface[:-1] + "した"),
                  (reading[:-1] + "したい", surface[:-1] + "したい")]
    return forms


def sample_phrase(rng: random.Random):
    """Return (left_context, left_reading, intended_reading, intended_surface, domain)."""
    pattern = rng.random()
    if pattern < 0.45:
        # left: time/place context, intended: noun + を + verb
        noun = rng.choice(NOUNS)
        verb = rng.choice(VERBS)
        vr, vs = rng.choice(verb_forms(*verb))
        left_r, left_s = sample_left(rng, kinds="tp")
        return left_s, left_r, f"{noun[0]}を{vr}", f"{noun[1]}を{vs}", noun[2]
    if pattern < 0.70:
        # left: noun + を, intended: verb phrase
        noun = rng.choice(NOUNS)
        verb = rng.choice(VERBS)
        vr, vs = rng.choice(verb_forms(*verb))
        return f"{noun[1]}を", f"{noun[0]}を", vr, vs, noun[2]
    if pattern < 0.85:
        # left: place + へ/に, intended: motion / activity phrase
        place = rng.choice(PLACES)
        verb = rng.choice(VERBS)
        vr, vs = rng.choice(verb_forms(*verb))
        noun = rng.choice(NOUNS)
        return (f"{place[1]}で", f"{place[0]}で",
                f"{noun[0]}を{vr}", f"{noun[1]}を{vs}", place[2])
    # left: noun + が/は, intended: adjective / state
    noun = rng.choice(NOUNS)
    adj = rng.choice(ADJECTIVES)
    suffix_r, suffix_s = rng.choice([("", ""), ("です", "です"), ("だった", "だった"),
                                     ("くない", "くない") if adj[0].endswith("い") else ("です", "です")])
    if suffix_r == "くない":
        adj_r, adj_s = adj[0][:-1], adj[1][:-1]
    else:
        adj_r, adj_s = adj
    particle = rng.choice(["が", "は"])
    return (f"{noun[1]}{particle}", f"{noun[0]}{particle}",
            f"{adj_r}{suffix_r}", f"{adj_s}{suffix_s}", noun[2])


def sample_left(rng: random.Random, kinds: str):
    kind = rng.choice(kinds)
    if kind == "t":
        t = rng.choice(TIMES)
        particle = rng.choice(["は", "に", "から", "も"])
        return f"{t[0]}{particle}", f"{t[1]}{particle}"
    p = rng.choice(PLACES)
    particle = rng.choice(["で", "へ", "に", "から"])
    return f"{p[0]}{particle}", f"{p[1]}{particle}"


def replace_at(text, pos, kana):
    return text[:pos] + kana + text[pos + 1:]


def variants_of_type(reading: str, error_type: str):
    """All (observed, pos, intended_char, observed_char) for one error type."""
    out = []
    for pos, ch in enumerate(reading):
        if error_type == "modifier_omission_dakuten" and ch in DAKUTEN_OMISSION:
            out.append((replace_at(reading, pos, DAKUTEN_OMISSION[ch]), pos, ch, DAKUTEN_OMISSION[ch]))
        elif error_type == "modifier_omission_small" and ch in SMALL_OMISSION:
            out.append((replace_at(reading, pos, SMALL_OMISSION[ch]), pos, ch, SMALL_OMISSION[ch]))
        elif error_type == "modifier_mismatch" and ch in HANDTAKU_MISMATCH:
            out.append((replace_at(reading, pos, HANDTAKU_MISMATCH[ch]), pos, ch, HANDTAKU_MISMATCH[ch]))
        elif error_type == "deletion_sokuon" and ch == "っ":
            out.append((reading[:pos] + reading[pos + 1:], pos, ch, ""))
        elif error_type == "deletion" and ch in "んー" and 0 < pos < len(reading) - 1:
            out.append((reading[:pos] + reading[pos + 1:], pos, ch, ""))
        elif error_type == "insertion_double" and ch not in "っゃゅょぁぃぅぇぉー" \
                and KANA_INFO.get(ch, {}).get("direction") == "center":
            # 2026-12-21 spec fix 2: only center (tap) characters are
            # doubled (see benchmark generate.py for the rationale).
            out.append((reading[:pos + 1] + ch + reading[pos + 1:], pos, "", ch))
        info = KANA_INFO.get(ch)
        if info:
            key, direction = info["key"], info["direction"]
            if error_type == "direction_to_center" and direction != "center":
                center = KEYS[key][2]["center"]
                out.append((replace_at(reading, pos, center), pos, ch, center))
            elif error_type == "same_key_direction":
                # 2026-12-21 spec fix 2: 180-degree reversals excluded
                # (physically implausible; see benchmark generate.py).
                _OPPOSITE = {("up", "down"), ("down", "up"),
                             ("left", "right"), ("right", "left")}
                for other_dir, other in KEYS[key][2].items():
                    if other != ch and other_dir != "center" \
                            and (direction, other_dir) not in _OPPOSITE:
                        out.append((replace_at(reading, pos, other), pos, ch, other))
            elif error_type in ("adjacent_key_same_direction", "adjacent_key_tap"):
                for other_key, (x, y, dirs) in KEYS.items():
                    if abs(x - info["x"]) + abs(y - info["y"]) != 1:
                        continue
                    if error_type == "adjacent_key_same_direction" and direction in dirs:
                        other = dirs[direction]
                        out.append((replace_at(reading, pos, other), pos, ch, other))
                    # 2026-12-21 spec fix 2: adjacent_key_tap only for
                    # center (tap) characters; a flicked character cannot
                    # degrade into a neighbouring key's plain tap.
                    if error_type == "adjacent_key_tap" and direction == "center":
                        center = dirs["center"]
                        if center != ch:
                            out.append((replace_at(reading, pos, center), pos, ch, center))
    if error_type == "transposition":
        for pos in range(len(reading) - 1):
            if reading[pos] != reading[pos + 1]:
                observed = reading[:pos] + reading[pos + 1] + reading[pos] + reading[pos + 2:]
                out.append((observed, pos, reading[pos:pos + 2], observed[pos:pos + 2]))
    return [v for v in out if v[0] != reading]


FIRST_TYPES = ("modifier_omission_dakuten", "modifier_omission_small",
               "direction_to_center", "same_key_direction",
               "adjacent_key_same_direction", "adjacent_key_tap")


def two_error_variant(reading: str, rng: random.Random):
    if len(reading) < 7:
        return None
    first = [v for t in FIRST_TYPES for v in variants_of_type(reading, t)]
    if not first:
        return None
    rng.shuffle(first)
    for mid, pos1, intended1, observed1 in first[:12]:
        second = [v for t in FIRST_TYPES for v in variants_of_type(mid, t)
                  if abs(v[1] - pos1) > 1]
        if not second:
            continue
        observed, pos2, intended2, observed2 = rng.choice(second)
        if observed != reading:
            return observed, pos1, intended1 + intended2, observed1 + observed2
    return None


def split_for(reading: str) -> str:
    digest = hashlib.sha256(("train-v1:" + reading).encode()).digest()[0] % 100
    return "train" if digest < 90 else "dev"


def main():
    bench_readings, bench_inputs = set(), set()
    if BENCH.exists():
        for line in BENCH.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            bench_readings.add(r["intended_reading"])
            bench_inputs.add((r["left_context"], r["input_kana"]))

    quotas = {t: int(round(TARGET * w)) for t, w in MIXTURE.items()}
    quotas["none"] += TARGET - sum(quotas.values())

    records, seen = [], set()
    for error_type, quota in quotas.items():
        made, attempts = 0, 0
        while made < quota:
            attempts += 1
            if attempts > quota * 60 + 1000:
                raise RuntimeError(f"could not fill quota for {error_type}: {made}/{quota}")
            left_s, left_r, reading, surface, domain = sample_phrase(RNG)
            if reading in bench_readings or len(reading) < 3:
                continue
            if error_type == "none":
                observed, pos, ich, och = reading, -1, "", ""
            elif error_type == "two_errors":
                got = two_error_variant(reading, RNG)
                if not got:
                    continue
                observed, pos, ich, och = got
            else:
                cands = variants_of_type(reading, error_type)
                if not cands:
                    continue
                observed, pos, ich, och = RNG.choice(cands)
            key = (left_s, observed, reading, error_type)
            if key in seen or (left_s, observed) in bench_inputs:
                continue
            seen.add(key)
            i_info = KANA_INFO.get(ich) if len(ich) == 1 else None
            o_info = KANA_INFO.get(och) if len(och) == 1 else None
            records.append({
                "id": "",  # filled after shuffle
                "split": split_for(reading),
                "left_context": left_s,
                "left_reading": left_r,
                "input_kana": observed,
                "intended_reading": reading,
                "intended_surface": surface,
                "error_type": error_type,
                "error_position": pos,
                "intended_char": ich,
                "observed_char": och,
                "intended_key": i_info["key"] if i_info else None,
                "observed_key": o_info["key"] if o_info else None,
                "intended_direction": i_info["direction"] if i_info else None,
                "observed_direction": o_info["direction"] if o_info else None,
                "prior_cost": PRIOR_COST[error_type],
                "is_negative": error_type == "none",
                "domain": domain,
                "source": "synthetic_template_v1",
            })
            made += 1

    RNG.shuffle(records)
    for i, r in enumerate(records, 1):
        r["id"] = f"flick-train-{i:06d}"

    # ---- validation / leakage checks
    assert len({r["id"] for r in records}) == len(records)
    assert not ({r["intended_reading"] for r in records} & bench_readings), "benchmark leakage"
    assert not ({(r["left_context"], r["input_kana"]) for r in records} & bench_inputs)
    kana_ok = set("ぁあぃいぅうぇえぉおかがきぎくぐけげこごさざしじすずせぜそぞただちぢっつづてでとど"
                  "なにぬねのはばぱひびぴふぶぷへべぺほぼぽまみむめもゃやゅゆょよらりるれろゎわゐゑをんー")
    for r in records:
        assert set(r["input_kana"]) <= kana_ok and set(r["intended_reading"]) <= kana_ok
        if r["is_negative"]:
            assert r["input_kana"] == r["intended_reading"]
        else:
            assert r["input_kana"] != r["intended_reading"]
    by_reading_split = {}
    for r in records:
        prev = by_reading_split.setdefault(r["intended_reading"], r["split"])
        assert prev == r["split"], "same reading crosses splits"

    for split in ("train", "dev"):
        rows = [r for r in records if r["split"] == split]
        with (HERE / f"{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "records": len(records),
        "by_error_type": dict(sorted(Counter(r["error_type"] for r in records).items())),
        "by_split": dict(sorted(Counter(r["split"] for r in records).items())),
        "by_domain": dict(sorted(Counter(r["domain"] for r in records).items())),
        "distinct_intended_readings": len({r["intended_reading"] for r in records}),
        "distinct_left_contexts": len({r["left_context"] for r in records}),
        "mixture_target": MIXTURE,
        "benchmark_leakage_readings": 0,
        "benchmark_leakage_inputs": 0,
    }
    (HERE / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
