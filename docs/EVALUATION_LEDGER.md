# ベンチマーク評価台帳（improvement21で新設）

対象ベンチマーク: `data.jsonl`（手書きシード由来の合成
ベンチマーク）。2026-12-18のデータ仕様修正で旧版1,847件から
現行版1,726件に再生成した（下記「仕様修正後の再評価」参照）。
以下の表は旧版での評価履歴である。日付・構成・結果（全体R@1）の3列を基本とし、
各 improvement の REPORT.md に記録された評価だけを転記した。
初期の探索的評価は網羅できていないため、累積回数は**下限**である。

| 日付 | 構成 | 全体R@1 | 出典 |
|---|---|---:|---|
| 2026-12-16 | azooKey 従来型 typo on（外部ベースライン、セッション評価） | 21.9% | summary_run |
| 2026-12-16 | azooKey 従来型 typo off | 14.3% | summary_run |
| 2026-12-16 | azooKey Zenzai auto | 17.2% | summary_run |
| 2026-12-16 | 訓練ベースラインのタイポ補正器（拡張合成LM） | 28.9% | training/REPORT |
| 2026-12-16 | 比較 (a) 拡張訓練LM | 27.4% | comparison/REPORT |
| 2026-12-16 | 比較 (b) Flick Balance LM | 20.5% | comparison/REPORT |
| 2026-12-16 | combined (a) 拡張のみ | 27.6% | combined/REPORT |
| 2026-12-16 | combined (b) Flickのみ | 17.2% | combined/REPORT |
| 2026-12-16 | combined (c) 単純合算 | 33.5% | combined/REPORT |
| 2026-12-16 | combined (d) Flick重み0.3 | 34.1% | combined/REPORT |
| 2026-12-16 | combined (e) Flick重み3 | 33.9% | combined/REPORT |
| 2026-12-16 | improvement1 再現確認（測定のみ） | 34.1% | improvement/REPORT |
| 2026-12-16 | improvement2 候補生成拡張 v2 | 33.7% | improvement2/REPORT |
| 2026-12-16 | improvement3 v1＋gate 0.10 | 34.2% | improvement3/REPORT |
| 2026-12-16 | improvement4 種別緩和＋特徴ゲート | 35.0% | improvement4/REPORT |
| 2026-12-16 | improvement5 ＋Tatoeba LM | 56.2% | improvement5/REPORT |
| 2026-12-16 | improvement5 Flick HP置換 | 32.8% | improvement5/REPORT |
| 2026-12-16 | improvement5 ＋mozc gate | 35.1% | improvement5/REPORT |
| 2026-12-16 | improvement5 ＋JWTD修正後文 | 49.3% | improvement5/REPORT |
| 2026-12-16 | improvement6 A（mitsume）w0.3 | 43.3% | improvement6/REPORT |
| 2026-12-16 | improvement6 A w1.0 | 41.3% | improvement6/REPORT |
| 2026-12-16 | improvement6 B（種子）gate | 34.2% | improvement6/REPORT |
| 2026-12-16 | improvement6 AB | 43.7% | improvement6/REPORT |
| 2026-12-16 | improvement7 Tatoeba＋mitsume＋Flick HP | 56.3% | improvement7/REPORT |
| 2026-12-17 | improvement8 SNOW w0.6 | 56.2% | improvement8/REPORT |
| 2026-12-17 | improvement9 Common Voice w1.0 | 56.2% | improvement9/REPORT |
| 2026-12-17 | improvement10 SNOW full＋CV | 56.3% | improvement10/REPORT |
| 2026-12-17 | improvement11 候補2–5 全合算 | 55.1% | improvement11/REPORT |
| 2026-12-17 | improvement12 隣キー操作単独 | 58.1% | improvement12/REPORT |
| 2026-12-17 | improvement12 all-in（公開可能範囲） | 58.4% | improvement12/REPORT |
| 2026-12-17 | improvement13 識別的reranker | 61.0% | improvement13/REPORT |
| 2026-12-17 | improvement14 隣キー＋reranker（条件B） | 64.8% | improvement14/REPORT |
| 2026-12-17 | improvement15 subset選択 | 64.9% | improvement15/REPORT |
| 2026-12-17 | improvement15b base15再評価 | 64.9% | improvement15/REPORT_B |
| 2026-12-17 | improvement16 base_subset再現 | 64.9% | improvement16/REPORT |
| 2026-12-17 | improvement17 二重誤り重み×2 | 65.0% | improvement17/REPORT |
| 2026-12-17 | improvement18 c2境界特徴のみ | 65.0% | improvement18/REPORT |
| 2026-12-17 | improvement19 2編集ボーナス0.05 | 64.92% | improvement19/REPORT |
| 2026-12-17 | improvement20 | 評価なし | improvement20/REPORT |
| 2026-12-17 | improvement21 | 評価なし | improvement21/REPORT |

## 仕様修正後の再評価（現行版1,726件、2026-12-18）

データ生成仕様の不整合を修正したうえでの再評価である。
modifier_extra（清音→濁音、通常文字→小文字。旧版ベンチマーク130件、
学習データ4,000件）は、12キーフリックでは使わない「゛゜小」キーの
追加タップを前提にしており物理的に不自然なため、生成器から廃止した。
代替として半濁点と濁点のタップ回数ずれ modifier_mismatch
（ベンチマーク9件、学習データ500件）を新設した。機械検証では、
再生成後のベンチマーク・学習データの全行を編集アラインメントで
走査し、「清音→濁音」「通常文字→小文字」の編集が0件であることを
確認した（ID一意性・完全重複0件・split間の読み漏れなしも再確認）。
モデルは凍結構成（improvement15 subset）のままで条件選択は
行っておらず、モデルの構築入力も凍結時の旧訓練データのままである
（再生成した学習データは再学習に使っていない）。再現確認として、
OOD検証セットの再評価値が improvement15 の記録値と完全一致した
（誤りR@1 50.5%、クリーン誤補正6.2%）。

| 日付 | 構成 | 全体R@1 | 出典 |
|---|---|---:|---|
| 2026-12-18 | azooKey 従来型 typo on（現行版で再実測） | 23.9% | specfix |
| 2026-12-18 | azooKey 従来型 typo off | 15.2% | specfix |
| 2026-12-18 | azooKey Zenzai auto | 18.0% | specfix |
| 2026-12-18 | improvement15 subset（凍結構成のまま再評価） | 62.9% | specfix |

## 1,800件化後の再評価（2026-12-19）

本人の決定で種文を14件追加し、ベンチマークを1,800件ちょうどに
拡張した（種文331件、誤りあり1,469件、誤りなし331件）。
生成ルールは仕様修正後のまま（modifier_extra は生成しない、
modifier_mismatch は半濁点→濁点のみ）で、総数を合わせるため
two_errors の生成上限を90から85に下げた。機械検証
（specfix/verify_specfix.py の再実行）では、清音→濁音・
通常文字→小文字の編集0件、ID一意、完全重複0件、split間の
読み漏れ0件、学習→ベンチマークの読み漏れ0件を確認した。
モデルは凍結構成（improvement15 subset）のままで、再現確認
として OOD検証セットの再評価値が improvement15 の記録値と
完全一致した（誤りR@1 50.5%、クリーン誤補正6.2%）。なお、
ベンチマークの読みが増えたことで言語モデルの構築コーパス
から除染される行がわずかに変わり（Tatoeba −2行、mitsume
−1行）、同一の行でも候補が動いて型別の数値が小幅に変動して
いる。1,726件版との差（全体 −3.0pt）は、追加74件が難しい型
に寄っていることとの合成である。

| 日付 | 構成 | 全体R@1 | 出典 |
|---|---|---:|---|
| 2026-12-19 | azooKey 従来型 typo on（1,800件版で再実測） | 25.1% | expand1800 |
| 2026-12-19 | azooKey 従来型 typo off | 15.2% | expand1800 |
| 2026-12-19 | azooKey Zenzai auto | 18.1% | expand1800 |
| 2026-12-19 | improvement15 subset（凍結構成のまま再評価） | 59.9% | expand1800 |

## 濁点↔半濁点の候補生成の追加と採用（2026-12-19）

modifier_mismatch（意図した半濁点が濁点になる誤り）は凍結
モデルでは候補生成に半濁点化の操作がなく0/12件だったため、
候補生成に濁点↔半濁点の置換（ば行↔ぱ行）を追加した。
コストは OOD校正セットの5分割交差検証（目的関数 0.5×誤り
R@1 + 0.5×クリーンR@1 + 0.25×Recall@50）で
{なし, 0.7, 1.0, 1.4, 1.8, 2.4} から 2.4 を選んだ
（目的関数 0.9773、操作なし 0.9767、クリーン誤補正のCV値は
同等）。OOD検証セットでは誤りR@1 50.5%、クリーン誤補正
6.2% と凍結構成の記録値と完全一致した。そのうえで
ベンチマーク（1,800件版）を1回だけ評価した。

| 日付 | 構成 | 全体R@1 | 出典 |
|---|---|---:|---|
| 2026-12-19 | improvement15 subset + 濁点↔半濁点ティア（cost 2.4） | 60.2% | expand1800 |

modifier_mismatch R@1 は 0.0%→41.7%（0/12→5/12件、
Recall@50 0%→100%）、誤りありR@1 51.3%→51.6%、
クリーン誤補正1.8%（6/331）で不変、他の型別R@1に変化は
なかった。本人の採否条件（modifier_mismatch の改善と、
全体R@1・誤補正率が誤差範囲を超えて悪化しないこと）を
満たしたため採用し、以後の凍結構成はこのティアを含む。

## 仕様修正2後の再評価（2026-12-21）

| 日付 | 構成 | 全体R@1 | 記録 |
| --- | --- | ---: | --- |
| 2026-12-21 | improvement15 subset + 濁点↔半濁点ティア（cost 2.4）凍結構成のまま、仕様修正2後のベンチマークで再評価 | 60.3% | specfix2 |
| 2026-12-21 | 仕様修正2後の学習データで再学習（選択手順を再現し subset を再選択） | 60.1% | specfix2/retrain |

仕様修正2の内容：隣キータップを center→center のみに限定（145件差し替え）、同キー方向ミスの180度真逆を除去（61件差し替え、two_errors内包分18件も差し替え）、二重入力を中心タップ文字の二重のみに限定（94件差し替え）。全体1,800件・種別件数・split別件数は不変。学習データ100,000件も同条件で再生成し、不適合は全種別0件を機械検証した。凍結再評価の種別別：隣キータップ30.0%→40.6%、同キー方向ミス56.3%→54.2%、二重入力81.8%→76.4%、二重誤り22.4%→15.3%、対象外の種別は不変。再学習モデルは全体60.1%／誤りあり51.5%／クリーン誤補正1.8%で凍結モデルとほぼ同等。

## 累積評価回数

- 台帳で確認できる評価は **38回**（azooKey外部ベースライン3回を
  含む。自作のタイポ補正器のみでは35回）。
- 仕様修正後の現行版では上記4回を追加した。版をまたいだ単純合算は
  42回になるが、データ版が異なるため合算値は参考値である。
- 1,800件版では上記5回（azooKey 3回、自作2回）を追加した。
  版をまたいだ単純合算は47回になるが、データ版が異なるため
  合算値は参考値である。
- 外部レビューの推定「最低23回」を上回る。いずれも下限であり、
  初期の探索的評価（combined以前の調整時など）は記録が残って
  いない分を含む。
- improvement13以降は「選択はcalibrationのみ、ベンチマークは
  Pareto通過後の凍結構成を1回」という運用だが、それ以前は
  複数条件のベンチマーク評価で条件選択に使った時期がある。

## ベンチマークの位置づけ（再定義）

> 本ベンチマーク（data.jsonl）は開発中に繰り返し評価されてきた
> ため、「最終ホールドアウト」ではなく **v1開発・回帰ベンチマーク**
> と位置づける。数値は構成間の回帰検出と相対比較に用い、
> 未見データへの一般化の主張には使わない。一般化の確認は
> OOD validation および独立評価セット（improvement20）で行い、
> 公開後に構成を変更する場合は、開発時に見ていない最終評価
> セットを別途用意して1回だけ評価する。
