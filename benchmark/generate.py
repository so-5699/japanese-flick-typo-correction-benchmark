#!/usr/bin/env python3
"""Generate a small, context-aware flick-error benchmark for Japanese IMEs.

The seed phrases are hand-written for this prototype.  Errors are applied
programmatically so that every record carries the operation, position and
physical-key relationship needed for cost tuning and error analysis.
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
RNG = random.Random(20261216)

# key -> (x, y, {direction: kana})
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
    "ぱ": "は", "ぴ": "ひ", "ぷ": "ふ", "ぺ": "へ", "ぽ": "ほ",
    "ゔ": "う",
}
SMALL_OMISSION = {
    "ぁ": "あ", "ぃ": "い", "ぅ": "う", "ぇ": "え", "ぉ": "お",
    "ゃ": "や", "ゅ": "ゆ", "ょ": "よ", "っ": "つ", "ゎ": "わ",
}
# NOTE (2026-12-18 spec fix): the former "modifier_extra" type
# (seion -> dakuten, full-size -> small kana, i.e. adding a "゛゜小" tap
# that the intended input never performs) was removed entirely: on a
# 12-key flick keyboard those keys are never pressed for the intended
# character, so the error is physically implausible.  The only modifier
# error kept besides omissions is a tap-count shortfall on the modifier
# key itself: intending a handakuten (2 taps) but stopping at dakuten
# (1 tap).
HANDTAKU_MISMATCH = {
    "ぱ": "ば", "ぴ": "び", "ぷ": "ぶ", "ぺ": "べ", "ぽ": "ぼ",
}

# (left_context, intended_reading, intended_surface, domain)
SEEDS = [
    ("明日は", "うんどうする", "運動する", "daily"),
    ("今日は", "かいぎがある", "会議がある", "work"),
    ("駅まで", "あるいていく", "歩いて行く", "daily"),
    ("新しい", "ぱそこんをかう", "パソコンを買う", "tech"),
    ("この", "ふりっくにゅうりょく", "フリック入力", "tech"),
    ("あしたの", "よていをおしえて", "予定を教えて", "daily"),
    ("電車が", "おくれている", "遅れている", "travel"),
    ("会議の", "しりょうをみる", "資料を見る", "work"),
    ("週末に", "えいがをみにいく", "映画を見に行く", "daily"),
    ("ごはんを", "たべにいこう", "食べに行こう", "food"),
    ("ちょっと", "まってください", "待ってください", "daily"),
    ("ありがとう", "ございました", "ございました", "daily"),
    ("すみません", "おくれます", "遅れます", "daily"),
    ("今日の", "てんきはどう", "天気はどう", "daily"),
    ("あめが", "ふっている", "降っている", "daily"),
    ("でんしゃで", "かえる", "帰る", "travel"),
    ("しごとが", "おわったら", "終わったら", "work"),
    ("めーるを", "おくっておく", "送っておく", "work"),
    ("しゃしんを", "とっておく", "撮っておく", "daily"),
    ("りょこうの", "よやくをした", "予約をした", "travel"),
    ("ほてるに", "とまる", "泊まる", "travel"),
    ("くうこうまで", "ばすでいく", "バスで行く", "travel"),
    ("きっぷを", "かっておく", "買っておく", "travel"),
    ("びょういんへ", "いってくる", "行ってくる", "health"),
    ("くすりを", "のんでおく", "飲んでおく", "health"),
    ("あたまが", "いたい", "痛い", "health"),
    ("きょうは", "はやくねる", "早く寝る", "daily"),
    ("あさごはんに", "ぱんをたべる", "パンを食べる", "food"),
    ("こーひーを", "のみたい", "飲みたい", "food"),
    ("らーめんを", "たべたい", "食べたい", "food"),
    ("すしを", "たべにいく", "寿司を食べに行く", "food"),
    ("かいものを", "してくる", "買い物をしてくる", "daily"),
    ("ぎんこうへ", "いく", "銀行へ行く", "daily"),
    ("ゆうびんきょくで", "おくる", "郵便局で送る", "daily"),
    ("でんわを", "かけておく", "電話をかけておく", "daily"),
    ("めっせーじを", "おくる", "メッセージを送る", "tech"),
    ("あぷりを", "こうしんする", "アプリを更新する", "tech"),
    ("ぱすわーどを", "わすれた", "パスワードを忘れた", "tech"),
    ("ふぁいるを", "ほぞんする", "ファイルを保存する", "tech"),
    ("でーたを", "きょうゆうする", "データを共有する", "tech"),
    ("しすてむが", "とまっている", "システムが止まっている", "tech"),
    ("ぷろぐらむを", "なおす", "プログラムを直す", "tech"),
    ("てすとを", "じっこうする", "テストを実行する", "tech"),
    ("もんだいを", "かいけつする", "問題を解決する", "work"),
    ("けいかくを", "たてる", "計画を立てる", "work"),
    ("ほうこくしょを", "つくる", "報告書を作る", "work"),
    ("しめきりは", "あしたまで", "締め切りは明日まで", "work"),
    ("じゅんびが", "できている", "準備ができている", "work"),
    ("かくにんして", "れんらくする", "確認して連絡する", "work"),
    ("しょうしょう", "おまちください", "少々お待ちください", "work"),
    ("おつかれさま", "でした", "お疲れ様でした", "work"),
    ("よろしく", "おねがいします", "よろしくお願いします", "work"),
    ("がっこうへ", "いく", "学校へ行く", "daily"),
    ("べんきょうを", "はじめる", "勉強を始める", "daily"),
    ("ほんを", "よんでいる", "本を読んでいる", "daily"),
    ("おんがくを", "きいている", "音楽を聴いている", "daily"),
    ("うたを", "うたう", "歌を歌う", "daily"),
    ("しゃしんを", "みせて", "写真を見せて", "daily"),
    ("こどもが", "あそんでいる", "子どもが遊んでいる", "daily"),
    ("いぬを", "さんぽさせる", "犬を散歩させる", "daily"),
    ("ねこが", "ねている", "猫が寝ている", "daily"),
    ("へやを", "かたづける", "部屋を片付ける", "daily"),
    ("せんたくを", "する", "洗濯をする", "daily"),
    ("りょうりを", "つくる", "料理を作る", "food"),
    ("やさいを", "かってくる", "野菜を買ってくる", "food"),
    ("ぎゅうにゅうを", "のむ", "牛乳を飲む", "food"),
    ("おちゃを", "いれる", "お茶を入れる", "food"),
    ("あしたは", "やすみです", "明日は休みです", "daily"),
    ("きょうは", "いそがしい", "今日は忙しい", "work"),
    ("じかんが", "ない", "時間がない", "daily"),
    ("ばしょを", "おしえて", "場所を教えて", "daily"),
    ("みちを", "まちがえた", "道を間違えた", "travel"),
    ("つぎの", "えきでおりる", "次の駅で降りる", "travel"),
    ("でんしゃに", "のりおくれた", "電車に乗り遅れた", "travel"),
    ("ひこうきが", "おくれている", "飛行機が遅れている", "travel"),
    ("にもつを", "あずける", "荷物を預ける", "travel"),
    ("かぎを", "わすれた", "鍵を忘れた", "daily"),
    ("さいふを", "なくした", "財布をなくした", "daily"),
    ("けいたいを", "じゅうでんする", "携帯を充電する", "tech"),
    ("いんたーねっとに", "つながらない", "インターネットにつながらない", "tech"),
    ("がめんが", "くらくなった", "画面が暗くなった", "tech"),
    ("おとが", "きこえない", "音が聞こえない", "tech"),
    ("へんかんが", "うまくいかない", "変換がうまくいかない", "tech"),
    ("にゅうりょくが", "おそい", "入力が遅い", "tech"),
    ("こーどを", "かくにんする", "コードを確認する", "tech"),
    ("ばぐを", "なおした", "バグを直した", "tech"),
    ("さーばーが", "おちている", "サーバーが落ちている", "tech"),
    ("あかうんとに", "ろぐいんする", "アカウントにログインする", "tech"),
]

SEEDS += [
    # daily / home
    ("朝起きて", "かおをあらう", "顔を洗う", "daily"),
    ("歯を磨いて", "ねる", "寝る", "daily"),
    ("窓を", "あける", "開ける", "daily"),
    ("ドアを", "しめる", "閉める", "daily"),
    ("電気を", "けす", "消す", "daily"),
    ("エアコンを", "つける", "つける", "daily"),
    ("洗濯物を", "ほす", "干す", "daily"),
    ("ゴミを", "だす", "出す", "daily"),
    ("部屋を", "そうじする", "掃除する", "daily"),
    ("シャワーを", "あびる", "浴びる", "daily"),
    ("お風呂に", "はいる", "入る", "daily"),
    ("髪を", "きる", "切る", "daily"),
    ("服を", "きがえる", "着替える", "daily"),
    ("靴を", "はく", "履く", "daily"),
    ("傘を", "もっていく", "持っていく", "daily"),
    ("鍵を", "かける", "かける", "daily"),
    ("時計を", "みる", "見る", "daily"),
    ("カレンダーを", "かくにんする", "確認する", "daily"),
    ("予定を", "いれる", "入れる", "daily"),
    ("メモを", "とる", "取る", "daily"),
    ("写真を", "せいりする", "整理する", "daily"),
    ("荷物を", "うけとる", "受け取る", "daily"),
    ("宅配便が", "とどいた", "届いた", "daily"),
    ("郵便が", "きている", "来ている", "daily"),
    ("電話が", "なっている", "鳴っている", "daily"),
    ("誰かが", "きた", "来た", "daily"),
    ("子供を", "むかえにいく", "迎えに行く", "daily"),
    ("犬の", "さんぽにいく", "散歩に行く", "daily"),
    ("猫に", "えさをあげる", "餌をあげる", "daily"),
    ("花に", "みずをやる", "水をやる", "daily"),
    ("庭の", "くさをぬく", "草を抜く", "daily"),
    ("自転車で", "でかける", "出かける", "daily"),
    ("歩いて", "えきまでいく", "駅まで行く", "daily"),
    ("雨が", "やんだ", "止んだ", "weather"),
    ("風が", "つよい", "強い", "weather"),
    ("空が", "はれている", "晴れている", "weather"),
    ("星が", "みえる", "見える", "weather"),
    ("月が", "きれいだ", "綺麗だ", "weather"),
    ("雪が", "つもっている", "積もっている", "weather"),
    ("暑くて", "ねむれない", "眠れない", "daily"),
    ("寒くて", "おきられない", "起きられない", "daily"),
    # work / school
    ("会議を", "はじめる", "始める", "work"),
    ("資料を", "くばる", "配る", "work"),
    ("議事録を", "かく", "書く", "work"),
    ("メールに", "へんしんする", "返信する", "work"),
    ("見積もりを", "だす", "出す", "work"),
    ("請求書を", "おくる", "送る", "work"),
    ("契約書に", "しょめいする", "署名する", "work"),
    ("予算を", "みなおす", "見直す", "work"),
    ("売上を", "しゅうけいする", "集計する", "work"),
    ("在庫を", "かぞえる", "数える", "work"),
    ("商品を", "はっそうする", "発送する", "work"),
    ("注文を", "うけつける", "受け付ける", "work"),
    ("顧客に", "せつめいする", "説明する", "work"),
    ("上司に", "そうだんする", "相談する", "work"),
    ("同僚に", "たのむ", "頼む", "work"),
    ("締め切りに", "まにあう", "間に合う", "work"),
    ("残業が", "つづいている", "続いている", "work"),
    ("休暇を", "しんせいする", "申請する", "work"),
    ("出張の", "じゅんびをする", "準備をする", "work"),
    ("研修を", "うける", "受ける", "work"),
    ("試験に", "ごうかくする", "合格する", "school"),
    ("宿題を", "おわらせる", "終わらせる", "school"),
    ("授業が", "はじまる", "始まる", "school"),
    ("先生に", "しつもんする", "質問する", "school"),
    ("友達と", "はなす", "話す", "school"),
    ("図書館で", "べんきょうする", "勉強する", "school"),
    ("ノートに", "まとめる", "まとめる", "school"),
    ("単語を", "おぼえる", "覚える", "school"),
    ("漢字を", "れんしゅうする", "練習する", "school"),
    ("英語を", "ほんやくする", "翻訳する", "school"),
    ("数学の", "もんだいをとく", "問題を解く", "school"),
    ("歴史を", "しらべる", "調べる", "school"),
    ("実験の", "けっかをかく", "結果を書く", "school"),
    ("レポートを", "ていしゅつする", "提出する", "school"),
    # travel / transport
    ("駅で", "のりかえる", "乗り換える", "travel"),
    ("切符を", "かう", "買う", "travel"),
    ("定期券を", "こうしんする", "更新する", "travel"),
    ("バスに", "のる", "乗る", "travel"),
    ("タクシーを", "よぶ", "呼ぶ", "travel"),
    ("船で", "しまへいく", "島へ行く", "travel"),
    ("ホテルを", "よやくする", "予約する", "travel"),
    ("部屋に", "ちぇっくいんする", "チェックインする", "travel"),
    ("地図を", "ひらく", "開く", "travel"),
    ("道に", "まよう", "迷う", "travel"),
    ("信号を", "わたる", "渡る", "travel"),
    ("交差点を", "まがる", "曲がる", "travel"),
    ("山に", "のぼる", "登る", "travel"),
    ("海で", "およぐ", "泳ぐ", "travel"),
    ("川で", "つりをする", "釣りをする", "travel"),
    ("観光地を", "まわる", "回る", "travel"),
    ("お土産を", "かう", "買う", "travel"),
    ("写真を", "とる", "撮る", "travel"),
    ("景色が", "うつくしい", "美しい", "travel"),
    ("夕日が", "しずむ", "沈む", "travel"),
    ("朝日が", "のぼる", "昇る", "travel"),
    ("飛行機が", "とぶ", "飛ぶ", "travel"),
    ("電車が", "とまる", "止まる", "travel"),
    ("事故で", "じゅうたいしている", "渋滞している", "travel"),
    ("工事で", "つうこうどめだ", "通行止めだ", "travel"),
    ("駐車場が", "まんしゃだ", "満車だ", "travel"),
    ("ガソリンを", "いれる", "入れる", "travel"),
    ("車を", "うんてんする", "運転する", "travel"),
    # food / shopping / money
    ("朝食を", "たべる", "食べる", "food"),
    ("昼食を", "かう", "買う", "food"),
    ("夕食を", "つくる", "作る", "food"),
    ("味噌汁を", "あたためる", "温める", "food"),
    ("ご飯を", "たく", "炊く", "food"),
    ("野菜を", "きる", "切る", "food"),
    ("肉を", "やく", "焼く", "food"),
    ("魚を", "にる", "煮る", "food"),
    ("卵を", "わる", "割る", "food"),
    ("お茶を", "いれる", "淹れる", "food"),
    ("果物を", "かう", "買う", "food"),
    ("店で", "しはらう", "支払う", "shopping"),
    ("カードで", "はらう", "払う", "shopping"),
    ("割引が", "ある", "ある", "shopping"),
    ("セールが", "はじまる", "始まる", "shopping"),
    ("値段を", "くらべる", "比べる", "shopping"),
    ("サイズを", "えらぶ", "選ぶ", "shopping"),
    ("色を", "きめる", "決める", "shopping"),
    ("試着を", "する", "する", "shopping"),
    ("領収書を", "もらう", "もらう", "shopping"),
    ("ポイントを", "ためる", "貯める", "shopping"),
    ("給料が", "はいる", "入る", "money"),
    ("家賃を", "はらう", "払う", "money"),
    ("電気代が", "たかい", "高い", "money"),
    ("税金を", "おさめる", "納める", "money"),
    ("保険に", "はいる", "入る", "money"),
    ("ローンを", "へんさいする", "返済する", "money"),
    # health / sports
    ("熱が", "ある", "ある", "health"),
    ("咳が", "でる", "出る", "health"),
    ("喉が", "いたい", "痛い", "health"),
    ("腰が", "いたい", "痛い", "health"),
    ("肩が", "こる", "こる", "health"),
    ("目が", "つかれる", "疲れる", "health"),
    ("耳が", "きこえない", "聞こえない", "health"),
    ("歯が", "いたい", "痛い", "health"),
    ("薬を", "もらう", "もらう", "health"),
    ("注射を", "うつ", "打つ", "health"),
    ("検査を", "うける", "受ける", "health"),
    ("手術が", "おわった", "終わった", "health"),
    ("リハビリを", "つづける", "続ける", "health"),
    ("運動を", "はじめる", "始める", "sports"),
    ("走って", "あせをかく", "汗をかく", "sports"),
    ("筋トレを", "する", "する", "sports"),
    ("ヨガを", "ならう", "習う", "sports"),
    ("水泳を", "ならう", "習う", "sports"),
    ("野球を", "みる", "見る", "sports"),
    ("サッカーを", "する", "する", "sports"),
    ("テニスを", "する", "する", "sports"),
    ("ゴルフに", "いく", "行く", "sports"),
    ("試合に", "かつ", "勝つ", "sports"),
    ("試合に", "まける", "負ける", "sports"),
    ("優勝を", "めざす", "目指す", "sports"),
    # tech / entertainment
    ("スマホを", "じゅうでんする", "充電する", "tech"),
    ("画面を", "あかるくする", "明るくする", "tech"),
    ("音量を", "さげる", "下げる", "tech"),
    ("アプリを", "ひらく", "開く", "tech"),
    ("設定を", "かえる", "変える", "tech"),
    ("通知を", "けす", "消す", "tech"),
    ("写真を", "きょうゆうする", "共有する", "tech"),
    ("動画を", "みる", "見る", "entertainment"),
    ("音楽を", "だうんろーどする", "ダウンロードする", "tech"),
    ("ゲームを", "はじめる", "始める", "entertainment"),
    ("本を", "でんししょせきでよむ", "電子書籍で読む", "entertainment"),
    ("コンサートに", "いく", "行く", "entertainment"),
    ("チケットを", "とる", "取る", "entertainment"),
    ("席を", "えらぶ", "選ぶ", "entertainment"),
    ("字幕を", "つける", "つける", "entertainment"),
    ("音声を", "ろくおんする", "録音する", "tech"),
    ("会議を", "ろくがする", "録画する", "tech"),
    ("コードを", "かく", "書く", "tech"),
    ("バグを", "しゅうせいする", "修正する", "tech"),
    ("テストが", "とおる", "通る", "tech"),
    ("デプロイを", "する", "する", "tech"),
    ("サーバーを", "さいきどうする", "再起動する", "tech"),
    ("バックアップを", "とる", "取る", "tech"),
    ("パスワードを", "へんこうする", "変更する", "tech"),
    ("二段階認証を", "せっていする", "設定する", "tech"),
    ("アカウントを", "さくせいする", "作成する", "tech"),
    ("ログインが", "できない", "できない", "tech"),
    ("エラーが", "でている", "出ている", "tech"),
    ("通信が", "きれた", "切れた", "tech"),
    ("電池が", "きれた", "切れた", "tech"),
    ("容量が", "たりない", "足りない", "tech"),
    ("速度が", "おそい", "遅い", "tech"),
    ("検索を", "する", "する", "tech"),
    ("要約を", "つくる", "作る", "tech"),
    ("文章を", "こうせいする", "校正する", "tech"),
    ("辞書で", "しらべる", "調べる", "tech"),
    # short / ambiguous
    ("時間が", "ない", "ない", "daily"),
    ("これは", "かいぎだ", "会議だ", "work"),
    ("明日は", "やすみだ", "休みだ", "daily"),
    ("今日は", "あつい", "暑い", "weather"),
    ("それは", "ほんとうだ", "本当だ", "daily"),
    ("彼は", "せんせいだ", "先生だ", "school"),
    ("彼女は", "がくせいだ", "学生だ", "school"),
    ("ここは", "えきだ", "駅だ", "travel"),
    ("あれは", "やまだ", "山だ", "travel"),
    ("これは", "かわだ", "川だ", "travel"),
    ("答えは", "これだ", "これだ", "school"),
    ("問題は", "ここだ", "ここだ", "daily"),
    ("大事なのは", "じかんだ", "時間だ", "daily"),
    ("必要なのは", "ゆうきだ", "勇気だ", "daily"),
    ("好きなのは", "おんがくだ", "音楽だ", "entertainment"),
    ("行きたいのは", "うみだ", "海だ", "travel"),
    ("買いたいのは", "ほんだ", "本だ", "shopping"),
    ("読みたいのは", "しんぶんだ", "新聞だ", "daily"),
    ("見たいのは", "えいがだ", "映画だ", "entertainment"),
    ("聞きたいのは", "うただ", "歌だ", "entertainment"),
    # katakana / seasonal / emergency
    ("新しい", "すまーとふぉんをかう", "スマートフォンを買う", "tech"),
    ("駅前の", "こんびにでかう", "コンビニで買う", "shopping"),
    ("近くの", "すーぱーへいく", "スーパーへ行く", "shopping"),
    ("週末に", "きゃんぷへいく", "キャンプへ行く", "travel"),
    ("友達と", "ばーべきゅーをする", "バーベキューをする", "food"),
    ("誕生日に", "ぷれぜんとをわたす", "プレゼントを渡す", "daily"),
    ("クリスマスに", "けーきをたべる", "ケーキを食べる", "food"),
    ("正月に", "おせちをたべる", "おせちを食べる", "food"),
    ("夏休みに", "ぷーるへいく", "プールへ行く", "travel"),
    ("冬休みに", "すきーへいく", "スキーへ行く", "travel"),
    ("春に", "さくらをみる", "桜を見る", "daily"),
    ("秋に", "こうようをみる", "紅葉を見る", "daily"),
    ("梅雨に", "あめがつづく", "雨が続く", "weather"),
    ("台風が", "ちかづいている", "近づいている", "weather"),
    ("地震が", "おきた", "起きた", "daily"),
    ("津波の", "しんぱいはない", "心配はない", "daily"),
    ("火事の", "れんらくがあった", "連絡があった", "daily"),
    ("救急車を", "よんだ", "呼んだ", "health"),
    ("警察に", "そうだんした", "相談した", "daily"),
    ("消防車が", "きた", "来た", "daily"),
]

SEEDS += [
    # Added 2026-12-19: 14 hand-written seeds to bring the benchmark to
    # exactly 1,800 records after the 2026-12-18 spec fix (1,726).
    # Readings were checked to not overlap the existing seeds or the
    # training data.
    ("今夜は", "ぎゅうどんをつくる", "牛丼を作る", "food"),
    ("帰りに", "こんびにへよる", "コンビニへ寄る", "daily"),
    ("来週は", "しんかんせんでいく", "新幹線で行く", "travel"),
    ("午後の", "かいぎはさんじからだ", "会議は三時からだ", "work"),
    ("新しい", "でざいんをかえる", "デザインを変える", "tech"),
    ("台風で", "でんしゃがとまる", "電車が止まる", "weather"),
    ("駅前の", "でぱーとでかう", "デパートで買う", "shopping"),
    ("毎朝", "じょぎんぐをする", "ジョギングをする", "sports"),
    ("今度の", "こんさーとはどーむだ", "コンサートはドームだ", "entertainment"),
    ("今月は", "でんきだいがたかい", "電気代が高い", "money"),
    ("空港で", "ぱすぽーとをみせる", "パスポートを見せる", "travel"),
    ("昨日から", "せきがとまらない", "咳が止まらない", "health"),
    ("国語の", "さくぶんをかく", "作文を書く", "school"),
    ("週末に", "どうぶつえんへいく", "動物園へ行く", "daily"),
]

LEFT_SURFACE = {
    "でんしゃで": "電車で", "めーるを": "メールを", "しゃしんを": "写真を",
    "ほてるに": "ホテルに", "くうこうまで": "空港まで", "きっぷを": "切符を",
    "びょういんへ": "病院へ", "くすりを": "薬を", "あたまが": "頭が",
    "あさごはんに": "朝ごはんに", "こーひーを": "コーヒーを",
    "らーめんを": "ラーメンを", "すしを": "寿司を", "かいものを": "買い物を",
    "ぎんこうへ": "銀行へ", "ゆうびんきょくで": "郵便局で", "でんわを": "電話を",
    "めっせーじを": "メッセージを", "あぷりを": "アプリを",
    "ぱすわーどを": "パスワードを", "ふぁいるを": "ファイルを",
    "でーたを": "データを", "しすてむが": "システムが",
    "ぷろぐらむを": "プログラムを", "てすとを": "テストを",
    "もんだいを": "問題を", "けいかくを": "計画を", "ほうこくしょを": "報告書を",
    "しめきりは": "締め切りは", "じゅんびが": "準備が", "かくにんして": "確認して",
    "しょうしょう": "少々", "おつかれさま": "お疲れ様", "がっこうへ": "学校へ",
    "べんきょうを": "勉強を", "ほんを": "本を", "おんがくを": "音楽を",
    "うたを": "歌を", "こどもが": "子どもが", "いぬを": "犬を", "ねこが": "猫が",
    "へやを": "部屋を", "せんたくを": "洗濯を", "りょうりを": "料理を",
    "やさいを": "野菜を", "ぎゅうにゅうを": "牛乳を", "おちゃを": "お茶を",
    "あしたは": "明日は", "きょうは": "今日は", "じかんが": "時間が",
    "ばしょを": "場所を", "みちを": "道を", "つぎの": "次の",
    "でんしゃに": "電車に", "ひこうきが": "飛行機が", "にもつを": "荷物を",
    "かぎを": "鍵を", "さいふを": "財布を", "けいたいを": "携帯を",
    "いんたーねっとに": "インターネットに", "がめんが": "画面が",
    "おとが": "音が", "へんかんが": "変換が", "にゅうりょくが": "入力が",
    "こーどを": "コードを", "ばぐを": "バグを", "さーばーが": "サーバーが",
    "あかうんとに": "アカウントに",
}


def normalize_seed(seed):
    left, reading, surface, domain = seed
    left = LEFT_SURFACE.get(left, left)
    if surface.startswith(left) and len(surface) > len(left):
        surface = surface[len(left):]
    return (left, reading, surface, domain)


SEEDS = [normalize_seed(seed) for seed in SEEDS]
# Drop duplicate (context, reading) seeds so one input never carries two
# different single acceptable surfaces.
_seen_seed_keys = set()
_deduped_seeds = []
for _seed in SEEDS:
    _key = (_seed[0], _seed[1])
    if _key in _seen_seed_keys:
        continue
    _seen_seed_keys.add(_key)
    _deduped_seeds.append(_seed)
SEEDS = _deduped_seeds

COMMON_READINGS = {seed[1] for seed in SEEDS} | {
    "ない", "から", "です", "する", "ます", "こと", "いる", "ある", "いい",
    "この", "その", "そう", "たい", "だけ", "まで", "なる", "これ", "よう",
    "らい", "かい", "はい", "さい", "やい", "なえ", "にい", "のい", "まい",
    "かう", "かく", "かす", "たう", "さう", "はう", "みる", "きる", "にる",
    "とる", "のる", "はる", "まる", "やる", "らる", "あう", "いう", "おう",
}

COST_PRIORS = {
    "none": 0.0,
    "modifier_omission_dakuten": 0.7,
    "modifier_omission_small": 0.7,
    "modifier_mismatch": 1.0,
    "direction_to_center": 1.0,
    "same_key_direction": 1.6,
    "adjacent_key_same_direction": 1.8,
    "adjacent_key_tap": 2.2,
    "deletion_sokuon": 1.1,
    "deletion": 2.0,
    "insertion_double": 1.8,
    "transposition": 1.7,
    "two_errors": 3.2,
}


def split_for(seed) -> str:
    # Split by intended reading so the same target phrase never crosses splits,
    # even when it appears with several left contexts.
    digest = hashlib.sha256(seed[1].encode()).digest()[0] % 100
    return "train" if digest < 60 else "dev" if digest < 80 else "test"


def replace_at(text: str, pos: int, kana: str) -> str:
    return text[:pos] + kana + text[pos + 1:]


def variants(reading: str):
    """Yield (error_type, observed, position, intended_char, observed_char)."""
    for pos, ch in enumerate(reading):
        if ch in DAKUTEN_OMISSION:
            yield ("modifier_omission_dakuten", replace_at(reading, pos, DAKUTEN_OMISSION[ch]),
                   pos, ch, DAKUTEN_OMISSION[ch])
        if ch in SMALL_OMISSION:
            yield ("modifier_omission_small", replace_at(reading, pos, SMALL_OMISSION[ch]),
                   pos, ch, SMALL_OMISSION[ch])
        if ch in HANDTAKU_MISMATCH:
            yield ("modifier_mismatch", replace_at(reading, pos, HANDTAKU_MISMATCH[ch]),
                   pos, ch, HANDTAKU_MISMATCH[ch])

        info = KANA_INFO.get(ch)
        if info:
            key, direction = info["key"], info["direction"]
            # Flick too short: intended non-center kana becomes the center tap.
            if direction != "center":
                center = KEYS[key][2]["center"]
                yield ("direction_to_center", replace_at(reading, pos, center), pos, ch, center)
            # Wrong direction on the same key.
            # 2026-12-21 spec fix 2: 180-degree reversals (up<->down,
            # left<->right) are excluded: flicking in exactly the opposite
            # direction of the intended flick is physically implausible.
            # center -> direction slips are kept (a tap that slides into
            # a flick has no "opposite" direction).
            _OPPOSITE = {("up", "down"), ("down", "up"),
                         ("left", "right"), ("right", "left")}
            for other_dir, other in KEYS[key][2].items():
                if other != ch and other_dir != "center" \
                        and (direction, other_dir) not in _OPPOSITE:
                    yield ("same_key_direction", replace_at(reading, pos, other), pos, ch, other)
            # Neighbouring key, preserving flick direction.
            for other_key, (x, y, dirs) in KEYS.items():
                if abs(x - info["x"]) + abs(y - info["y"]) != 1:
                    continue
                if direction in dirs:
                    other = dirs[direction]
                    yield ("adjacent_key_same_direction", replace_at(reading, pos, other),
                           pos, ch, other)
                # 2026-12-21 spec fix 2: adjacent_key_tap is generated only
                # for center (tap) characters.  A flicked character
                # (left/up/right/down) cannot physically degrade into a
                # neighbouring key's plain tap; flicked-character neighbour
                # errors are covered by adjacent_key_same_direction only.
                if direction == "center":
                    center = dirs["center"]
                    if center != ch:
                        yield ("adjacent_key_tap", replace_at(reading, pos, center), pos, ch, center)

        if ch == "っ":
            yield ("deletion_sokuon", reading[:pos] + reading[pos + 1:], pos, ch, "")
        elif ch in "んー" and 0 < pos < len(reading) - 1:
            yield ("deletion", reading[:pos] + reading[pos + 1:], pos, ch, "")

    # Double-tap / repeated kana insertion, sampled at a few positions.
    # 2026-12-21 spec fix 2: only center (tap) characters are doubled.
    # Repeating a flicked character would require performing the whole
    # flick gesture twice, and dakuten kana (not in KANA_INFO) would
    # additionally require repeating the modifier tap; both are
    # physically implausible as an accidental double input.
    for pos, ch in enumerate(reading):
        if ch not in "っゃゅょぁぃぅぇぉー" \
                and KANA_INFO.get(ch, {}).get("direction") == "center":
            yield ("insertion_double", reading[:pos + 1] + ch + reading[pos + 1:], pos, "", ch)

    # Adjacent transposition.
    for pos in range(len(reading) - 1):
        if reading[pos] != reading[pos + 1]:
            observed = reading[:pos] + reading[pos + 1] + reading[pos] + reading[pos + 2:]
            yield ("transposition", observed, pos, reading[pos:pos + 2], observed[pos:pos + 2])


def make_record(seed_index, seed, error_type, observed, pos, intended_char, observed_char, serial):
    left, reading, surface, domain = seed
    intended_info = KANA_INFO.get(intended_char) if len(intended_char) == 1 else None
    observed_info = KANA_INFO.get(observed_char) if len(observed_char) == 1 else None
    return {
        "id": f"flick-{serial:05d}",
        "split": split_for(seed),
        "left_context": left,
        "input_kana": observed,
        "intended_reading": reading,
        "intended_surface": surface,
        "acceptable_surfaces": [surface],
        "error_type": error_type,
        "error_position": pos,
        "intended_char": intended_char,
        "observed_char": observed_char,
        "intended_key": intended_info["key"] if intended_info else None,
        "observed_key": observed_info["key"] if observed_info else None,
        "intended_direction": intended_info["direction"] if intended_info else None,
        "observed_direction": observed_info["direction"] if observed_info else None,
        "prior_cost": COST_PRIORS[error_type],
        "is_negative": error_type == "none",
        "observed_is_common_reading": observed in COMMON_READINGS and observed != reading,
        "domain": domain,
        "source": "synthetic_manual_seed_v0.2",
    }


def main():
    by_type = defaultdict(list)
    for seed_index, seed in enumerate(SEEDS):
        reading = seed[1]
        seen = set()
        for error_type, observed, pos, intended_char, observed_char in variants(reading):
            if observed == reading or (error_type, observed) in seen:
                continue
            seen.add((error_type, observed))
            by_type[error_type].append(
                (seed_index, seed, error_type, observed, pos, intended_char, observed_char))

    # Balance types: cap abundant geometric substitutions, keep all scarce types.
    caps = {
        "same_key_direction": 240,
        "adjacent_key_same_direction": 240,
        "adjacent_key_tap": 180,
        "direction_to_center": 180,
        "insertion_double": 110,
        "transposition": 110,
    }
    chosen = []
    for error_type, items in sorted(by_type.items()):
        RNG.shuffle(items)
        chosen.extend(items[:caps.get(error_type, len(items))])

    # Two-error examples for longer readings: combine two independent slips
    # at positions at least two kana apart.
    two_error = []
    first_types = ("modifier_omission_dakuten", "modifier_omission_small",
                   "direction_to_center", "same_key_direction",
                   "adjacent_key_same_direction")
    for seed_index, seed in enumerate(SEEDS):
        reading = seed[1]
        if len(reading) < 7:
            continue
        first = [v for v in variants(reading) if v[0] in first_types]
        RNG.shuffle(first)
        made = 0
        for _, mid, pos1, intended1, observed1 in first:
            if made >= 2:
                break
            second = [v for v in variants(mid)
                      if v[0] in first_types and abs(v[2] - pos1) > 1]
            if not second:
                continue
            _, observed, pos2, intended2, observed2 = RNG.choice(second)
            if observed == reading:
                continue
            two_error.append((seed_index, seed, "two_errors", observed, pos1,
                              intended1 + intended2, observed1 + observed2))
            made += 1
    RNG.shuffle(two_error)
    # Cap lowered 90 -> 85 on 2026-12-19 so the total lands on exactly
    # 1,800 records with the 14 seeds added above.
    chosen.extend(two_error[:85])

    # Negatives: correct input must not be "corrected" away.
    negatives = [(i, seed, "none", seed[1], -1, "", "") for i, seed in enumerate(SEEDS)]
    RNG.shuffle(negatives)
    chosen.extend(negatives)

    RNG.shuffle(chosen)
    records = [make_record(*item, serial=i + 1) for i, item in enumerate(chosen)]

    with (OUT / "data.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    (OUT / "cost_priors.json").write_text(
        json.dumps(COST_PRIORS, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = {
        "records": len(records),
        "seeds": len(SEEDS),
        "by_error_type": dict(sorted(Counter(r["error_type"] for r in records).items())),
        "by_split": dict(sorted(Counter(r["split"] for r in records).items())),
        "by_domain": dict(sorted(Counter(r["domain"] for r in records).items())),
        "negatives": sum(r["is_negative"] for r in records),
        "ambiguous_observed_common_reading": sum(r["observed_is_common_reading"] for r in records),
    }
    (OUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
