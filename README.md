# japanese-flick-typo-correction-benchmark

日本語フリック入力のタイポ補正に関する、ベンチマーク・リファレンス実装・再現手順の公開リポジトリです。個人開発 IME の開発者が、誤りコストの調整や回帰テストの参考に使える材料として公開しています（特定の IME への提案ではありません）。

データセット本体（ベンチマーク `data.jsonl` 1,847件＋合成訓練データ）は Hugging Face で公開しています。

- **Dataset**: https://huggingface.co/datasets/so-5699/japanese-flick-typo-correction-benchmark

## v1 最終版と確定値

- **構成**: 部分集合選択つきの候補並べ替えモデル（詳細は `docs/FREEZE.md` の `improvement15 subset`）
- **全体 R@1**: 64.9%
- **誤りあり R@1**: 57.9%
- **誤変更率（正しい文を壊す率）**: 1.6%（5/317）
- **無変更通過率（Pass-Through）**: 98.4%
- **タイポ補正 Precision（変更時の正解率）**: 79.7%
- **候補 Recall@50**: 99.2%
- **有害なタイポ補正（元の入力より悪化する率）**: 4.4%
- **遅延**: 約 35ms/件

> ベンチマークは開発中に累積 38 回評価した **v1 開発・回帰ベンチマーク** であり、新規手法のブラインドテスト用ではありません（詳細は `docs/EVALUATION_LEDGER.md` と `docs/FREEZE.md` を参照してください）。

## リポジトリ構成

- `benchmark/` — ベンチマーク生成器（`generate.py`）、採点スクリプト（`score.py`）、コスト事前分布（`cost_priors.json`）、ベンチマーク本体（`data.jsonl`、Hugging Face と同一物）
- `harness/` — リファレンス実装と実験スクリプト本体。候補生成器（`corrector.py` / `corrector_v2.py`）、加重文字 LM（`run_combined.py`）、検証用パイプライン（`run_improvement3.py`）、隣キータップ対策（`run_improvement12*.py`）、識別的並べ替えモデル（`run_improvement13.py` / `run_improvement14.py`）、v1 最終版（`run_improvement15*.py`）、訓練データ生成器と評価（`generate_training.py` / `evaluate.py`）
- `preprocessing/` — LM 前処理スクリプト（本体コードとは別枠。下記の `pykakasi` 依存を参照）
- `docs/` — 指標仕様（`SPEC.md` / `SPEC_ADDENDUM.md`）、評価台帳（`EVALUATION_LEDGER.md`）、v1 確定記録（`FREEZE.md`）、参照資料一覧（`REFERENCES.md`）、実験記録一覧（`EXPERIMENTS.md` / `IMPROVEMENT_RECORDS.md`）

## LM 重みの再構築について

v1 最終版の言語モデル（LM）の重み自体は配布していません。外部コーパスから読み列を作り LM を再構築するスクリプトと手順は `preprocessing/` にあります。再構築には出典データの入手が別途必要で、完全な再現は利用者側で前処理環境（`pykakasi` 等）を用意できる場合に限られます。LM の学習に使った外部データとライセンスは `NOTICE` を参照してください。

## pykakasi 依存の切り分け

読み変換に使った `pykakasi` は **GPL-3.0-or-later** です。本体コード（`benchmark/`・`harness/`・`docs/`）は `pykakasi` に依存せず Apache-2.0 で公開し、読み列（変換済みデータ）を入力として受け取る設計にしています。`pykakasi` を使うのは `preprocessing/` の LM 前処理スクリプトだけで、こちらは別枠として GPL 依存である旨を明示しています（`pykakasi` 本体は同梱しません。利用者が別途インストールしてください）。

## ライセンス

- コード: **Apache-2.0**（`LICENSE`）
- データ（`benchmark/data.jsonl`）: **CC BY 4.0**（データセット全体は Hugging Face 側で CC BY 4.0）
- `preprocessing/` のスクリプトは `pykakasi`（GPL-3.0-or-later）に依存します。スクリプト自体の扱いは同ディレクトリの README を参照してください。
- 特許本文・図は含みません（特許番号の引用のみ）。
