# ベンチマーク評価台帳（improvement21で新設）

対象ベンチマーク: `data.jsonl`（1,847件、手書きシード由来の合成
ベンチマーク）。日付・構成・結果（全体R@1）の3列を基本とし、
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

## 累積評価回数

- 台帳で確認できる評価は **38回**（azooKey外部ベースライン3回を
  含む。自作のタイポ補正器のみでは35回）。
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
