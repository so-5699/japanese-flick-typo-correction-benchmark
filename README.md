# japanese-flick-typo-correction-benchmark

日本語フリック入力の誤タップ訂正に関する、ベンチマーク・リファレンス実装・
再現手順の公開リポジトリです。個人開発IMEの開発者が、誤りコストの調整や
回帰テストの参考に使える材料として公開しています（特定のIMEへの提案では
ありません）。

データセット本体（ベンチマーク `data.jsonl` 1,847件＋合成訓練データ）は
Hugging Face で公開しています:

- **Dataset**: https://huggingface.co/datasets/so-5699/japanese-flick-typo-correction-benchmark

## 凍結構成と確定値（v1）

- 構成: improvement15 subset（部分集合選択を採用した構成）
- ベンチマーク全体 R@1 **64.9%** / 誤りあり R@1 **57.9%** /
  クリーン誤変更 **1.6%**（5/317）
- Pass-Through 98.4% / 訂正Precision 79.7% / 候補Recall@50 **99.2%** /
  有害訂正 4.4% / 遅延 約35ms/件
- ベンチマークは開発中に累積38回評価した **v1開発・回帰ベンチマーク**
  であり、新規手法のブラインドテスト用ではありません（詳細は
  `docs/EVALUATION_LEDGER.md` と `docs/FREEZE.md`）

## リポジトリ構成

- `benchmark/` — ベンチマーク生成器（`generate.py`）、採点スクリプト
  （`score.py`）、コスト事前分布（`cost_priors.json`）、ベンチマーク
  本体（`data.jsonl`、Hugging Face と同一物）
- `harness/` — リファレンス実装本体。候補生成器（`corrector.py` /
  `corrector_v2.py`）、加重文字LM（`run_combined.py`）、検証用
  パイプライン（`run_improvement3.py`）、隣キータップ対策
  （`run_improvement12*.py`）、識別的 reranker（`run_improvement13.py` /
  `run_improvement14.py`）、凍結構成（`run_improvement15*.py`）、
  訓練データ生成器と評価（`generate_training.py` / `evaluate.py`）
- `preprocessing/` — LM前処理スクリプト（**別枠**。下記 pykakasi の節）
- `docs/` — 指標仕様（`SPEC.md` / `SPEC_ADDENDUM.md`）、評価台帳
  （`EVALUATION_LEDGER.md`）、凍結記録（`FREEZE.md`）

## LM重みの再構築について

凍結構成の言語モデル（LM）の**重み自体は配布していません**。
外部コーパスから読み列を作り LM を再構築するスクリプトと手順は
`preprocessing/` にあります。再構築には出典データの入手が別途必要で、
完全な再現は利用者側で前処理環境（pykakasi 等）を用意できる場合に
限られます。LM の学習に使った外部データとライセンスは NOTICE を
参照してください。

## pykakasi 依存の切り分け（案D）

読み変換に使った pykakasi は **GPL-3.0-or-later** です。本体コード
（`benchmark/`・`harness/`・`docs/`）は pykakasi に依存せず
Apache-2.0 で公開し、読み列（変換済みデータ）を入力として受け取る
設計にしています。pykakasi を使うのは `preprocessing/` の
LM前処理スクリプトだけで、こちらは別枠として GPL 依存である旨を
明示しています（pykakasi 本体は同梱しません。利用者が別途
インストールしてください）。

## ライセンス

- コード: **Apache-2.0**（`LICENSE`）
- データ（`benchmark/data.jsonl`）: **CC BY 4.0**
  （データセット全体は Hugging Face 側で CC BY 4.0）
- `preprocessing/` のスクリプトは pykakasi（GPL-3.0-or-later）に
  依存します。スクリプト自体の扱いは同ディレクトリの README を
  参照してください。
- 特許本文・図は含みません（特許番号の引用のみ）。
