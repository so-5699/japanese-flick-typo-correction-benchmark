# improvement20 SPEC — 指標辞書・右文脈再現仕様・再現性・汚染防止

対象: improvement15 subset を既定とするフリック入力のタイポ補正
（ベンチマーク全体 R@1 64.9%、誤り 57.9%、クリーン誤補正 1.6%、
Recall@50 99.2%。いずれも旧版データでの値。2026-12-18の
仕様修正後の1,726件版での再評価は全体 62.9%、誤り 54.9%、
Recall@50 98.4%。現行版（1,800件、2026-12-19に種文追加で
拡張し、濁点↔半濁点の候補生成を追加した構成）での再評価は
全体 60.2%、誤り 51.6%、Recall@50 98.3%。2026-12-21の仕様修正2（物理的に不自然なフリック誤りの差し替え）後の再評価は、凍結構成で全体 60.3%、誤り 51.7%、Recall@50 98.8%、修正後学習データで再学習したモデルで全体 60.1%、誤り 51.5%。詳細は FREEZE.md の追記）。本書は improvement18/19/20 の数値を第三者が
再現・解釈できるようにするための定義集である。数値そのものは
各 results.json が正本で、本書は定義のみを定める。

## 1. 共通の前提

- 出力（top1）: 候補リスト先頭の文字列。gate 適用条件を除き
  τ（自動置換マージン）は top1 決定に使わない。
- 誤り行: `is_negative=false`（input ≠ intended）。
  クリーン行: `is_negative=true`（input = intended）。
- 同一文字列候補: 候補生成・subset 展開・reranker の各段階で
  文字列単位に重複排除されるため、最終候補リスト内に同一文字列は
  原則現れない。指標計算はリストの位置をそのまま数え、追加の
  重複排除はしない。identity（input と同一文字列）候補は
  スコア付きでリスト内に保持され、margin 計算の基準になる。
  identity がリストに無い行では margin=99.0 とみなす
  （improvement18/19/20 共通）。
- 比率の分母が 0 の場合は null。件数は results.json に num/den で残す。

## 2. 指標辞書

| 指標 | 対象行 | 分子 | 分母 | τ |
|---|---|---|---|---|
| overall R@1 | 全行 | top1 = intended | 全行 | なし |
| error R@1 | 誤り行 | top1 = intended | 誤り行 | なし |
| clean R@1 | クリーン行 | top1 = intended（=input） | クリーン行 | なし |
| clean false correction（クリーン誤補正） | クリーン行 | top1 ≠ input | クリーン行 | なし |
| Recall@k（error） | 誤り行 | intended の順位 ≤ k | 誤り行 | なし |
| Pass-Through Accuracy | クリーン行 | top1 = input | クリーン行 | なし |
| correction precision | 変更行 | top1=intended かつ top1≠input | top1≠input の行 | なし |
| correction coverage / attempt rate | 全行 | top1 ≠ input | 全行 | なし |
| harmful correction（有害なタイポ補正、全行版） | 全行 | lev(top1,intended) > lev(input,intended) | 全行 | なし |
| harmful_rate_error（誤り行版、mid指標） | 誤り行 | 同上 | 誤り行 | なし |
| edit precision/recall/F1 | 全行 | input→intended の編集操作集合と input→top1 の操作集合の共通部分 | 各操作総数 | なし |
| CER | 全行 | Σ lev(top1,intended) | Σ len(intended) | なし |
| objective（選択用） | calibration | 0.5·error R@1 + 0.5·clean R@1 + 0.25·Recall@50 | — | なし |

lev は Levenshtein 距離（かな単位）。harmful は「直そうとして
正解から遠ざかった」行の割合で、全行版（improvement3 metrics）と
誤り行版（improvement18 mid_metrics）で分母が違う。表では
どちらか明記する。

### 二層運用（τ）指標

margin = score(top1) − score(identity)。自動置換は
「top1 ≠ input かつ margin ≥ τ」のときだけ行う。
提示（presented）は「自動置換されず、top1 ≠ input」
（タイポ補正の候補プロンプトが出る状態）。top1 = input の行は、
下位候補があっても提示に数えない。

| 指標 | 対象行 | 分子 | 分母 | τ |
|---|---|---|---|---|
| error auto correct（自動正解） | 誤り行 | 自動置換かつ top1=intended | 誤り行 | あり |
| clean auto false（クリーン自動誤補正） | クリーン行 | 自動置換された行 | クリーン行 | あり |
| Top-5救済（not-auto分母、主定義） | 誤り行 | 自動置換されず、intended が top5 内の非identity候補 | 自動置換されなかった誤り行 | あり |
| Top-5救済（imp17定義、not-fixed分母） | 誤り行 | 自動正解でなく、intended が top5 内の非identity候補 | 自動正解でない誤り行（自動誤置換を含む） | あり |
| Top-5救済（presented-only） | 誤り行 | 提示され、intended が top5 内 | 提示された誤り行 | あり |
| gold top5（全誤り） | 誤り行 | intended が top5 内の非identity候補 | 誤り行 | なし |
| clean unnecessary presentation（不要提示） | クリーン行 | 提示された行 | クリーン行（all-clean版）／自動置換されなかったクリーン行（not-auto版） | あり |
| auto precision（クリーン比率シナリオ） | 再重み付け | (1−s)·自動正解率 | (1−s)·誤り自動率 + s·クリーン自動誤補正率 | あり |

クリーン比率 s=90/95/99% は再重み付けシナリオであり、
実測分布ではない。

### 候補妥当性 proxy

implausible（proxy不良）= 候補が辞書（学習・Flick・mitsume 等の
intended reading 集合）に無く、かつ LM per-char スコア
`lm.score(left_reading, cand)/max(1,len(cand))` が calibration
gold の5パーセンタイル未満。left は行の left_reading。

- top1 share: 提示行のうち top1 が implausible の割合。
- top5/top10 share: 提示行ごとに上位5/10候補中の implausible
  割合を取り、行平均したもの（候補が5/10未満なら存在する分）。
- rows any: 上位5/10に implausible を1つ以上含む提示行の割合。
- 提示クリーンと提示誤りで別々に集計する。
- proxy は人手判定ではない。「辞書に無く LM でも不自然」という
  機械的定義であり、固有名詞・新語・意図的表記を不良と誤判定し得る。

### 横山 EPC（Yokoyama EPC overall）

横山ら（2019）の実測フリック誤り分布で誤り行を重み付けし、
誤り率 10.5%（EPC）として全体を合成したシナリオ値。

- 群と実測シェア: adjacent（adjacent_key_same_direction +
  adjacent_key_tap）40.4、direction（same_key_direction +
  direction_to_center）21.2、transposition 3.7、
  modifier（dakuten/small omission）3.7。
- strict 版: 上記69.0分だけを再正規化し、他タイプ
  （deletion / deletion_sokuon / insertion_double / two_errors）
  の重みは0。
- full 版: other-key 12.9 を adjacent 群に加算（斜め隣接の近似）、
  misreading+unknown 18.1 を他タイプへ行数比例で配分し、
  合計100で正規化。群内配分は評価行数の比例。
- EPC overall = 0.895·clean R@1 + 0.105·（重み付き error R@1）。
- 配分は仮定を含む。実分布の測定値ではない。
- 2026-12-18追加の modifier_mismatch は、凍結した横山評価の
  実装ではどの群にも割り当てられていない（重み0として扱う）。

## 3. 右文脈スコア再現仕様（凍結条件）

improvement18 で選択し、19/20 で凍結した条件。再調整しない。

- 発火: 右文脈の実長（right_context_full_len）≥ 3 かな。
  0〜2 かなでは発火せず、候補リストは無変更（fallback=現行出力）。
- 対象: reranker 済み候補リストの上位50件のみ再スコア。
  51位以下は順序・スコアとも無変更で末尾に付く。
- スコア: `new = reranker_score + 2.0 × boundary_score`。
  reranker_score は識別的線形モデルの生スコア（確率・対数確率
  ではない）。重み2.0はこの尺度に依存する凍結値であり、
  reranker を差し替えたら再校正が必要。
- boundary_score: 右文脈の先頭3かなだけを使う。
  候補文字列 cand を文脈の初期値とし、右文脈の各文字 ch について
  `lm.logprob(ctx, ch)` を取り、ctx に ch を追加していく。
  3文字分の平均が boundary_score。分母は実際にスコアした
  文字数（発火時は常に3）。右文脈4文字目以降は使わない。
  逆向き trigram は含まない。左文脈は使わない
  （候補末尾2文字だけが文脈になる）。
- lm.logprob（文字 trigram、add-k 平滑化 k=0.1）:
  文脈は直前2文字（不足分は BOS `\x02` で左詰め）。
  `log((count(ctx,ch)+0.1) / (total(ctx)+0.1×vocab_size))`。
  vocab_size = 語彙数+1。未知文字・未知文脈は count=0 として
  平滑化のみで扱う。EOS はスコアしない。
- LM 学習系列: `BOS BOS left_reading \x04 intended EOS` と
  `BOS BOS intended EOS` の重み付き混合（improvement14 build_lm）。
  boundary_score の文脈は候補文字列そのもので、left_reading や
  区切り `\x04` は前置しない。
- 同点処理: Python の安定ソートで降順。同点は右文脈適用前の
  reranker 順序を保持する。
- 待ち時間: 右文脈3かなの到着を待つ UX コストは計算遅延とは別で、
  未測定。発火率は評価セット構築条件（全行右文脈≥3）では100%に
  なり、実入力での到達率・タイミングの推定にはならない。

## 4. 遅延統計の定義

- 右文脈追加遅延: 上位50件の boundary スコア計算＋ソートのみ。
  候補生成・reranker は含まない。単スレッド、warm-up 後、
  各行3回計測の中央値をその行の値とし、行分布の p50/p95/平均を
  報告する（paired 差ではない）。
- c2 境界特徴の追加遅延（improvement19 track D）: 特徴抽出のみ。
  calibration 先頭300行、各行 base/integrated を順序交互で3回ずつ
  計測し行ごとの中央値を取る。追加遅延は行ごとの
  「integrated 中央値 − base 中央値」の paired 差分布の
  p50/p95/平均。したがって p50 追加値（+0.43ms）は
  integrated p50 − base p50（12.93−12.43=0.50ms）と一致しない。
- いずれも共有VM上の値で、実機・実IME統合時の遅延ではない。

## 5. 再現用メタデータ

improvement20/results.json の `reproducibility` に以下を記録する。

- 実行コマンド、Python/プラットフォーム/numpy バージョン、seed。
- fold 定義: calibration OOF は `md5(row id) % 5`。
  文中セット grouped OOF は `md5(ood_id) % 5`。
  独立セットは fold なしの固定最終 split。
- コード・データファイルの SHA-256（主要スクリプトと
  data.jsonl / train / OOD / mid / 独立セット）。
- 候補キャッシュ: 実行中のみ raw_tmp/lists_*.json に置き、
  成功終了時に削除。タグと入力行順で一意に決まるため、
  コード＋データのハッシュが一致すれば再生成で同一になる。
- runtime 再起動時の重複排除・一致確認: results.json は
  メモリ状態から全体を書き直すため部分追記による重複は起きない。
  再起動時はキャッシュが残っていれば再利用、無ければ再生成する。
  比較を信頼する前に base の calibration OOF / validation が
  improvement19 の値（CV誤り54.06%・クリーン誤補正7.29%、
  validation誤り50.53%・6.19%）を再現していることを確認する。
  行数は run.log と results.json の両方に残す。
- 外部データ取得: LM 用コーパスは各 improvement の取得コードが
  毎回ダウンロード／ストリーミングし、raw は削除する。
  取得元URL・ライセンスは各 REPORT と BRIEF_FOR_AGENTS_V2 に記録。
  上流が変わると再現値がずれる可能性があるため、行数
  （data_rows）を一致確認の基準にする。

### 表と results.json キーの対応

improvement19:
- 右文脈（文中）: `track_a_right_context.{calibration_grouped_oof,validation}`
  の base_metrics / right_metrics / operating_base / operating_right、
  遅延は `track_a_right_context.latency_additional_right_context`。
- 提示監査: `track_b_presentation_audit.{calibration_oof,validation}`。
- 二重誤り: `track_c_two_error`。c2: `track_d_boundary`。
- ベンチマーク: `benchmark_final`（bonus 0.05 の1回評価）。

improvement20:
- 独立右文脈: `independent_right_context`（base/right metrics、
  operating、paired_bootstrap_tau3、latency_additional）。
- 文中 validation の paired bootstrap:
  `mid_validation_paired_bootstrap_tau3`。
- 提示フィルタ: `presentation_filter`（calibration_grid /
  calibration_scores / selected_delta / 各確認条件 / judgement）。
- c2 判断材料: `c2_decision_material`（improvement18/19 の転記）。
- 独立セット構築: `independent_set_build`、実体は
  `independent_aozora_mid_phrase.jsonl`（出典・ライセンス付き）。

## 6. ベンチマーク汚染防止運用

現状と、公開済みの範囲・今後の運用。未決定事項は未決定と明記する。

### 現状（2026-12-27 時点）

- ベンチマーク（data.jsonl）は開発中に何度も評価されて
  きた。2026-12-18にデータ仕様を修正し、旧版1,847行から
  1,726行版に再生成し、2026-12-19に種文追加で1,800行に拡張した（旧版の評価履歴は評価台帳に残す）。2026-12-21には仕様修正2として、物理的に不自然なフリック誤り（隣キー中心タップへのずれ、同キーでの180度真逆のフリック、フリック文字の二重入力）を計318件差し替え、学習データも同条件で再生成した（詳細は FREEZE.md の追記）。評価回数の完全な台帳は無い（各 improvement の REPORT に
  「1回評価」と記録された回が中心だが、初期の探索的評価は
  網羅できていない）。
- 選択は calibration のみ、validation は確認、ベンチマークは
  Pareto 通過した新規構成の凍結後に1回、という運用を
  improvement13 以降は守っている。improvement20 では
  ベンチマークを評価していない（除染・LM除外のため読み込むのみ）。
- ベンチマーク本体（benchmark/data.jsonl、1,800件）と合成訓練
  データは Hugging Face で、集計スコア（benchmark/summary.json）は
  GitHub で公開済み。生の予測ログ（results.json 等）は未公開。

### 公開の運用（決定済み・未決定を含む）

- 公開するもの: ベンチマーク本体（入力・正解・誤りタイプ）、
  合成訓練データ、生成スクリプト、評価ハーネス、
  ベースラインの集計スコア、本 SPEC の指標定義。公開範囲は決定済み。
- 最終評価セットの分離: 公開ベンチマークとは別に、開発時に
  見られない最終評価セット（held-out、v2）を用意し、公開後の
  構成変更の判断はそちらで1回だけ行う。2026-12-17に
  非公開保管＋ハッシュ先行公開の方針を決定。具体的な運用の詳細は未決定。
- 評価回数記録: 今後のベンチマーク評価は日付・構成・結果を
  台帳に残す。過去分の遡及は可能な範囲に限る。
- ライセンス分離:
  - 合成ベンチマーク・訓練データ: CC BY 4.0。
  - コード: Apache-2.0（`preprocessing/` は pykakasi 依存の別枠）。
  - JWTD 由来（CC BY-SA 3.0）と OOD の SA 部分（CC BY-SA 4.0）は
    非SAパッケージに混ぜず分離する。
  - Tatoeba（CC BY 2.0 FR）、SNOW（CC BY 4.0）、
    mitsume（ODC-BY / CC BY、Wikipedia 部分は除外済み）、
    Common Voice（CC0）、Flick-Error-Dataset（MIT）、
    zenz llm-jp（ODC-BY）は出典表示・改変明記を付ける。
  - GitHub Typo Corpus は集計と出典リンクのみ。
  - 青空文庫独立セット: データセット CC BY 4.0、作品・人物とも
    著作権フラグ「なし」の作品のみ使用。出典をレコード単位で保持。
  - LM 重み: 再配布せず、再構築スクリプトと手順のみ公開（2026-12-17決定）。
  - reranker 重みの公開範囲は未決定（学習データの
    ライセンス継承の整理が前提）。
- 特許: gesture 確率ランキング等の実装は公開前に
  US 10,101,822 / JP6404267B2 の請求項確認が必要（未実施）。
  現行参照実装はかな文字列チャネル＋LM/reranker で gesture 特徴なし。
- 実ユーザーの誤りログは収集しない。実分布は測定しない
  （想定シナリオと公開データのみ）。

## 7. 決定事項と未決定事項

### 決定・公開済み（docs/FREEZE.md の凍結判断・公開方針、2026-12-17）

- ライセンス: 合成ベンチマーク・訓練データ CC BY 4.0、コード Apache-2.0。
- 公開先: GitHub リポジトリ `so-5699/japanese-flick-typo-correction-benchmark`（public）と
  Hugging Face データセット `so-5699/japanese-flick-typo-correction-benchmark`（public）。
- LM 重み: 再配布せず、再構築スクリプトと手順のみ公開。
- v2 最終評価セット: 非公開保管＋ハッシュ先行公開。
- c2 境界特徴: 既定化しない（不採用。再開条件は docs/FREEZE.md）。

### 未決定

- reranker 重みの公開範囲。
- 最終評価セットの保管・公開運用の具体形。
- 右文脈・二層提示の UX 設計（発火タイミング、提示UI、待ち時間）。

## 8. 追補: improvement20 提示抑制フィルタの定義

- 提示候補リスト（フィルタ評価用）: 元候補リスト上位5件から
  identity を除いた非identity候補。補充（6位以下からの繰り上げ）は
  しない。§2 の operating proxy（top5 に identity を含む集計）とは
  分母・対象が異なるため、proxy 値を直接比較しない。
- フィルタ: 提示候補のうち「辞書に無く LM per-char <
  calibration gold p5 + δ」の候補を隠す。自動置換層
  （top1・margin・τ判定）は変更しない。
- 提示の存続: フィルタ後に候補が1つ以上残れば提示あり、
  全て隠れた場合のみ提示なし（不要提示の減少はこの経路でのみ起きる）。
- Top-5救済（フィルタ版）: 自動置換されなかった誤り行のうち、
  フィルタ後の提示候補に intended が残る行の割合。
