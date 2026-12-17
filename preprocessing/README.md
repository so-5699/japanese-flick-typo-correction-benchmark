# preprocessing/ — LM前処理スクリプト（別枠）

このディレクトリのスクリプトは、外部コーパスから読み列を作り、
リファレンス実装の言語モデル（LM）を再構築するための前処理です。

## GPL依存の明示

- `run_improvement10.py` / `run_improvement11.py` は読み変換に
  **pykakasi（GPL-3.0-or-later）** を使用します。
- そのため本ディレクトリは、Apache-2.0 のハーネス本体
  （`../benchmark/`・`../harness/`）とは**切り分けた別枠**として
  公開します。本体は pykakasi に依存せず、読み列を入力として
  受け取る設計です。
- pykakasi 本体は同梱しません。使う場合は利用者が GPL-3.0-or-later
  の条件のもとで別途インストールしてください。

## 再現の範囲

- LM重み自体は配布していません。再構築には、出典コーパス
  （Tatoeba、SNOW、Common Voice、mitsume-v1-dataset 等）の入手と、
  本スクリプトによる読み列生成が必要です（帰属は ../NOTICE 参照）。
- 凍結構成の確定値（全体R@1 64.9% 等）は `../docs/FREEZE.md` の
  とおりで、本スクリプトの再実行結果に依存しません。
