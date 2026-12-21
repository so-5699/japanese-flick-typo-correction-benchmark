# 参照資料一覧（REFERENCES）

フリック誤タップ訂正プロジェクトが参照・使用した論文、特許、データセット、
コード／モデル／ライブラリ、自作データの一覧。
出典は相談用ブリーフ BRIEF_FOR_AGENTS_V4.md §6・付録G。
記録のない項目は「未確認」と明記し、推測で埋めていない。
論文（§1）の著者名とApple特許（§2）の発明者名は、2026-12-17に各出典（ACL Anthology、arXiv、J-STAGE、ANLP／IPSJ公式PDF、USPTO公報PDF等）で確認して補完した。
未検証の数値は「未検証」と注記する。

---

## 1. 論文（22件）

### 1. Qiao et al. (2018) — GMM-LR-LM によるフリック訂正
- 著者：Gang Qiao、Yihua Huang、Yabo Li、Jianmin Wu、Tianhuang Su
- URL：https://www.anlp.jp/proceedings/annual_meeting/2018/pdf_dir/C5-2.pdf
- ライセンス／アクセス形態：©言語処理学会。PDF全文確認済み。データ・コード非公開
- 用途：チャネル＋LM＋ゲートの枠組みの参照。ジェスチャ特徴は未反映

### 2. Hagiya & Kato (2014) — HMM-Based Probabilistic Flick Keyboard
- 著者：Toshiyuki Hagiya、Tsuneo Kato
- URL：https://www.jstage.jst.go.jp/article/jip/22/2/22_410/_pdf ／ https://ipsj.ixsq.nii.ac.jp/record/100941/files/IPSJ-JIP2202037.pdf
- ライセンス／アクセス形態：Journal of Information Processing 22(2)、©情報処理学会。全文確認済み
- 用途：個人適応・ジェスチャトラックの設計参照のみ。現行モデルには未反映

### 3. Okuno & Mori (2012) — 単語・文字モデルアンサンブル
- 著者：Yoh Okuno、Shinsuke Mori
- URL：https://aclanthology.org/W12-4802/
- ライセンス／アクセス形態：ACL Anthology 収録。ライセンス未確認。PDF全文確認済み
- 用途：単語LM併用を improvement12 で検証したが悪化し不採用

### 4. Suzuki & Gao (2012) — 訂正と変換の共同順位付け（識別的reranker）
- 著者：Hisami Suzuki、Jianfeng Gao
- URL：https://aclanthology.org/D12-1056.pdf （EMNLP-CoNLL 2012）
- ライセンス／アクセス形態：CC BY-NC-SA 3.0扱い。PDF全文確認済み。データ・コード非公開
- 用途：improvement13 の識別的rerankerの直接の設計源（全体56.3%→61.0%の主因）

### 5. Kaji (2023) — Lattice Path Edit Distance
- 著者：Nobuhiro Kaji
- URL：https://aclanthology.org/2023.emnlp-industry.24/ （DOI: 10.18653/v1/2023.emnlp-industry.24）
- ライセンス／アクセス形態：論文は CC BY 4.0。PDF全文＋付録確認済み
- 用途：読みラティス距離によるデータ監査の候補として記録のみ。未実施

### 6. JWTD 論文群 (2020／2021)
- 著者：田中佑、村脇有吾、河原大輔、黒橋禎夫
- URL：ACL 2020: https://aclanthology.org/2020.acl-srw.31/ ／ 拡張版（自然言語処理 28(4)）: https://www.jstage.jst.go.jp/article/jnlp/28/4/28_995/_article/-char/ja ／ NLP2021予稿: https://murawaki.org/pubdb/NLP2021tanaka.pdf
- ライセンス／アクセス形態：拡張版論文は CC BY 4.0。ACL 2020版・拡張版とも全文確認済み
- 用途：データセットとしての利用は §3。知見は実スライスの読み方と公開時の説明に使用

### 7. Xin et al. (2021) — The Art of Abstention（選択的予測）
- 著者：Ji Xin、Raphael Tang、Yaoliang Yu、Jimmy Lin
- URL：https://aclanthology.org/2021.acl-long.84/
- ライセンス／アクセス形態：ACL Anthology 収録。ライセンス未確認。PDF全文＋付録確認済み
- 用途：gold-absentスライスと信頼度評価を improvement13 で導入

### 8. Mibayashi & Ohshima (2026) — 日本語LLMのIME誤りロバストネス
- 著者：Ryota Mibayashi、Hiroaki Ohshima
- URL：https://arxiv.org/abs/2610.01241
- ライセンス／アクセス形態：arXiv プレプリント、ライセンス種別は未確認。HTML全文確認済み
- 用途：意図的表記・境界スライスの着想元として参照のみ

### 9. Martynov et al. (2024) — SAGE
- 著者：Nikita Martynov、Mark Baushenko、Anastasia Kozlova、Katerina Kolomeytseva、Aleksandr Abramov、Alena Fenogenova
- URL：https://aclanthology.org/2024.findings-eacl.10/ ／ arXiv: https://arxiv.org/abs/2308.09435 ／ コード: https://github.com/ai-forever/sage
- ライセンス／アクセス形態：コード・モデル・作成データとも MIT。PDF全文＋付録確認済み
- 用途：SBSC型生成・意図的表記スライス・開示項目の設計参照。いずれも未実施

### 10. Wang et al. (2020) — Mobile keyboard error correction based on dynamic touch recognition
- 著者：Qiaofei Wang、Ting Li、Guolin Cao、Gang Qiao、Jianmin Wu、Tianhuang Su（Baidu Inc.）
- URL：https://www.jstage.jst.go.jp/article/pjsai/JSAI2020/0/JSAI2020_1G5ES504/_pdf/-char/ja
- ライセンス／アクセス形態：JSAI2020（人工知能学会全国大会）。ライセンス未確認。公式PDFで全文確認済み
- 用途：ジェスチャトラックの最小構成の設計参考のみ。数値は比較対象にしない

### 11. Garg et al. (2026) — 日本語音楽検索向け訂正
- 著者：Anshul Garg、Pavni Tandon、Karan Bhukar、Tanmay Khandelwal、Ujjal Kumar Dutta
- URL：https://arxiv.org/abs/2609.04262
- ライセンス／アクセス形態：arXiv プレプリント、ライセンス種別は未確認。HTML全文＋付録確認済み。コード・データ非公開
- 用途：評価指標（Attempt%、編集単位Precision/Recall、CER、Pass-Through）を improvement13/14 で導入。音韻混同層は improvement12/14 で採用

### 12. Ouyang et al. (2017) — Mobile Keyboard Input Decoding with FST（Gboard）
- 著者：Tom Ouyang、David Rybach、Françoise Beaufays、Michael Riley
- URL：https://arxiv.org/abs/1704.03987
- ライセンス／アクセス形態：arXiv、ライセンス種別は未確認。全文確認済み
- 用途：明示マージン＋妥当語ペナルティを improvement14 で検証し不採用。右文脈 post-correction は improvement18〜20 の着想源

### 13. Cao et al. (2024) — Correction Acceptability Discrimination (CAD)
- 著者：Bin Cao、Kai Jiang、Fayu Pan、Chenlei Bao、Jing Fan
- URL：https://aclanthology.org/2024.lrec-main.772.pdf
- ライセンス／アクセス形態：LREC-COLING 2024、CC BY-NC 4.0。全文確認済み
- 用途：部分集合選択を improvement15 で採用し、凍結構成の一部になった

### 14. Sheng et al. (2023) — EDMSpell
- 著者：Lei Sheng、Zhenxing Xu、Xiaolong Li、Zhansi Jiang
- URL：https://doi.org/10.1016/j.jksuci.2023.101573
- ライセンス／アクセス形態：Journal of King Saud University – Computer and Information Sciences（Elsevier）。ライセンス未確認。全文確認済み
- 用途：誤り率スイープ評価とスライス評価を improvement15 で実施。検出器特徴は improvement14 で検証し不採用

### 15. Goto et al. (2026) — Edit-level Majority Voting
- 著者：Takumi Goto、Yusuke Sakai、Taro Watanabe
- URL：https://aclanthology.org/2026.bea-1.60/
- ライセンス／アクセス形態：BEA 2026（ACL Anthology）。ライセンス未確認。全文確認済み
- 用途：合意度特徴として improvement15/16 で検証。現行構成を超えず不採用

### 16. 横山・加藤・山本 (2019) — フリック入力における個人特性と視線による影響の分析
- 著者：横山諒、加藤恒夫、山本誠一
- URL：https://www.jstage.jst.go.jp/article/his/21/3/21_325/_pdf/-char/ja
- ライセンス／アクセス形態：ヒューマンインタフェース学会論文誌 21(3)。ライセンス未確認。全文確認済み
- 用途：実フリック分布の最も直接的な根拠。シナリオ重み付け評価と訓練混合比の再配分実験に使用

### 17. Kikuchi et al. (2026) — Improving Flick Input Accuracy via Personalized Region Classification
- 著者：菊地智哉（工学院大学）、神山剛（長崎大学）、小口正人（お茶の水女子大学）、山口実靖（工学院大学）
- URL：https://doi.org/10.1109/icaiic68212.2026.11454371
- ライセンス／アクセス形態：ICAIIC 2026, pp.907–911（IEEE）。全文・抄録とも取得不可
- 用途：概念参照のみ。紹介時の数値「誤推論率2.12%→0.38%」は未検証であり、公開物で数値として引用しない

### 18. 馬場・鈴木 (2012) — キーストロークログからのスペルミス収集
- 著者：馬場雪乃、鈴木久美
- URL：https://www.anlp.jp/proceedings/annual_meeting/2012/pdf_dir/B2-1.pdf
- ライセンス／アクセス形態：言語処理学会年次大会（ANLP）。ライセンス未確認。全文確認済み
- 用途：母音保持／子音保持などのスライス評価を improvement15 で実施。分布の直接根拠にはしない

### 19. 小町 (2011) — スマートフォンにおける日本語入力の現状と課題
- 著者：小町守（共著に木田泰夫・Apple）
- URL：https://www.anlp.jp/proceedings/annual_meeting/2011/pdf_dir/C5-1.pdf
- ライセンス／アクセス形態：言語処理学会第17回年次大会。ライセンス未確認。全文確認済み
- 用途：KSPC相当指標と候補妥当性監査を improvement15b で導入

### 20. 佃ら (2023) — タッチデバイスにおける文章訂正効率化手法の提案
- 著者：佃充宏、宮尾秀俊、丸山稔
- URL：https://cir.nii.ac.jp/crid/1390858752018473728
- ライセンス／アクセス形態：情報処理学会論文誌 64(4)。ライセンス未確認。公式リポジトリで全文確認済み
- 用途：分布が合わない増強の負の結果と、リスト型提示の知見を設計根拠として参照

### 21. 志田・小林 (2014) — フリック入力における誤タッチ確率を考慮した文字入力補正
- 著者：志田雄祐、小林亜樹
- URL：https://www.ipsj.or.jp/event/taikai/76/76program/data/pdf/6Z-5.html
- ライセンス／アクセス形態：情報処理学会第76回全国大会。ライセンス未確認。全文確認済み
- 用途：誤入力率 6.7〜10.2% の出典として分布推定に使用。入力間隔ゲートは設計メモのみ

### 22. 菊地ら (2011) — 携帯電話における入力誤り自動訂正手法の日常的な文章に対する有効性について
- 著者：菊地直樹、松原雅文、Goutam Chakraborty、馬淵浩司
- URL：https://www.ipsj.or.jp/10jigyo/fit/fit2011/program/abstract/E-056.html
- ライセンス／アクセス形態：FIT2011 E-056。講演論文集は有料で要旨のみ確認（本文は取得不可）
- 用途：変換時重み付き訂正という構成の先行例として引用のみ。数値・評価条件は未確認のため根拠には使わない

---

## 2. Apple 特許（4件）

いずれも出願人は Apple Inc.、公報は USPTO が公開する公開文書（公式PDF）。
本文・図は転載せず、番号と関係のみを扱う。

### US 10,101,822 B2（日本ファミリ JP6404267B2） — Language input correction
- 発明者：Jun Hatori、Dominic Yu（2018-10-16登録）
- URL：https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10101822
- 関係：最も濃い。10キーかなのタップ／フリック／マルチタップを複数解釈のまま保持し、接触幾何＋LMで順位付けする設計。現行実装はジェスチャ特徴を使わず距離があるという整理の対象

### US 9,471,560 B2 — Autocorrecting language input for virtual keyboards
- 発明者：Yasuo Kida、Leland Douglas Collins, Jr.（2016-10-18登録）
- URL：https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/9471560
- 関係：中。キーボードイベント→trie→lattice→経路重み付けの一般形。主にラテン文字／ローマ字

### US 8,994,660 B2 — Text correction processing
- 発明者：Alice E. Neels、Nicholas K. Jong（2015-03-31登録）
- URL：https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8994660
- 関係：中。幾何スコアで上位候補を絞り込む方式

### US 8,661,340 B2 — Input methods for device having multi-language environment
- 発明者：Deborah Eileen Goldsmith、Takumi Takano、Toshiyuki Masui、Leland Douglas Collins、Yasuo Kida、Ken Kocienda（2014-02-25登録）
- URL：https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8661340
- 関係：薄い。多言語候補UIが中心で、訂正アルゴリズムとの関係は小さい

注記：JP6404267B2 の存続期間（2036年頃）はプロジェクト内の観測値であり、法的な確定情報ではない。

---

## 3. データセット／コーパス（17件）

### Flick-Error-Dataset
- 作成者・配布者：enfance-prog
- URL：https://github.com/enfance-prog/TypeCorrectionTrainingData-for-JapaneseIME
- ライセンス：MIT
- 用途：LM比較実験（Balance）と、High-Precision分のLM追加に使用

### JWTD v1
- 作成者・配布者：京都大学（田中ら）
- URL：https://nlp.ist.i.kyoto-u.ac.jp/nl-resource/JWTD/jwtd.tar.gz
- ライセンス：CC BY-SA 3.0
- 用途：分布推定、実スライス1,553件の抽出元、LM追加実験（訂正側テキスト）

### JWTD v2（拡張版）
- 作成者・配布者：京都大学（田中ら）
- URL：https://www.jstage.jst.go.jp/article/jnlp/28/4/28_995/_article/-char/ja （論文）
- ライセンス：データは CC BY-SA 3.0、論文は CC BY 4.0
- 用途：論文の全文確認のみ。データとしては未使用

### GitHub Typo Corpus
- 作成者・配布者：Hagiwara & Mita
- URL：https://github.com/mhagiwara/github-typo-corpus
- ライセンス：個別コミット・テキストの権利は出典リポジトリごと（統一ライセンスなし）
- 用途：分布推定の補完、実スライス41件の抽出元

### Tatoeba 日本語文
- 作成者・配布者：Tatoeba プロジェクト
- URL：https://tatoeba.org/en/downloads
- ライセンス：CC BY 2.0 FR
- 用途：自然文LMの主軸（約249,022文から215,858行）。OODクリーンセット3,000件の抽出元

### SNOW T15/T23
- 作成者・配布者：長岡技術科学大学 自然言語処理研究室
- URL：取得URL https://filedn.com/lit4DCIlHwxfS1gj9zcYuDJ/SNOW/T15-2020.1.7.xlsx ／ https://filedn.com/lit4DCIlHwxfS1gj9zcYuDJ/SNOW/T23-2020.1.7.xlsx ／ HFミラー https://huggingface.co/datasets/SNOW-NLP/snow_simplified_japanese_corpus
- ライセンス：CC BY 4.0
- 用途：やさしい日本語LM（43,809行）と hard negative に使用

### Common Voice 日本語文
- 作成者・配布者：Mozilla（Mozilla Data Collective）
- URL：https://mozilladatacollective.com/datasets/cmxnwzlnc00ft07o0gn7dcb60 ／ 検証済みミラー https://huggingface.co/datasets/fsicoli/common_voice_22_0
- ライセンス：CC0
- 用途：自然文LM（重複除去後21,404行）。クリーン誤補正の抑制に効果

### mitsume-v1-dataset
- 作成者・配布者：sizumita
- URL：https://huggingface.co/datasets/sizumita/mitsume-v1-dataset
- ライセンス：出典別（web/casual は ODC-BY 1.0＋Common Crawl規約、wiki は CC BY-SA 4.0、kokkai/gov は CC BY 4.0）
- 用途：フレーズLM（wiki除外分から163,001行を使用）

### zenz-v2.5-dataset の llm-jp-corpus 部分
- 作成者・配布者：Miwa-Keita
- URL：https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset ／ 取得ファイル https://huggingface.co/datasets/Miwa-Keita/zenz-v2.5-dataset/resolve/main/train_llm-jp-corpus-v3.jsonl
- ライセンス：データセット全体は CC BY-SA 4.0、llm-jp部分は ODC-BY＋Common Crawl利用規約
- 用途：improvement11 の候補として単独追加を検証（最終構成には不採用）

### RealPersonaChat
- 作成者・配布者：nu-dialogue（原配布）。取得は Miwa-Keita/azooKey-agentic-corpus 経由
- URL：取得経路 https://huggingface.co/datasets/Miwa-Keita/azooKey-agentic-corpus/resolve/main/real-persona-chat/data.jsonl ／ 原配布 https://github.com/nu-dialogue/real-persona-chat ／ https://huggingface.co/datasets/nu-dialogue/real-persona-chat
- ライセンス：CC BY-SA 4.0
- 用途：improvement11 の候補（全部入り組合せでのみ使用、公開可能組合せには不採用）

### Wiktionary 日本語見出し・用例
- 作成者・配布者：Wikimedia（kaikki.org の抽出を利用）
- URL：取得ファイル https://kaikki.org/dictionary/Japanese/kaikki.org-dictionary-Japanese.jsonl ／ 公式ダンプ https://dumps.wikimedia.org/jawiktionary/
- ライセンス：CC BY-SA 4.0
- 用途：improvement11 の候補（効果は誤差範囲）

### 技術文書 日本語版（Kubernetes、React 等）
- 作成者・配布者：各公式プロジェクト
- URL：各公式リポジトリ（GitHub）。一括URLなし
- ライセンス：Kubernetes は CC BY 4.0、HF docs 等は Apache-2.0（文書ごと）
- 用途：improvement11 の候補（効果は誤差範囲、10,539行）

### mitsume fresh（kokkai/casual）
- 作成者・配布者：sizumita
- URL：https://huggingface.co/datasets/sizumita/mitsume-v1-dataset （fresh分割）
- ライセンス：元出典のライセンスを継承
- 用途：improvement11 の候補（37,494行）

### 青空文庫 aozorabunko-clean
- 作成者・配布者：globis-university
- URL：https://huggingface.co/datasets/globis-university/aozorabunko-clean
- ライセンス：CC BY 4.0（収録作品は著作権フラグ「なし」・新字新仮名のみ）
- 用途：右文脈の独立評価セット（1,142ペア）の構築専用。学習には未使用

### 弁天OODクリーンセット
- 作成者・配布者：別AIエージェント（弁天）が so-5699 の公開データセット8件から抽出
- URL：抽出元 https://huggingface.co/datasets/so-5699/chimei ／ hirakiwake ／ kougo ／ jukujikun ／ ijidokun ／ josushi ／ dokeiiongo ／ doonigigo（いずれも同ドメイン配下）
- ライセンス：CC BY 4.0（7件）＋ CC BY-SA 4.0（dokeiiongo）。除染後3,824件の内訳は CC BY 4.0 3,437件＋CC BY-SA 4.0 387件（SA分はすべて dokeiiongo 由来）
- 用途：分布外のクリーン検証（過剰修正の測定）、OODフレーズ検証セットの種文

### Microsoft Research Spelling-Correction Data
- 作成者・配布者：Microsoft
- URL：https://www.microsoft.com/en-us/download/details.aspx?id=52418
- ライセンス：未確認（配布ページにライセンス名の明示なし。原論文の脚注では「研究目的で利用可能」）
- 用途：未使用（検討のみ）

### Aalto Mobile Typing Dataset
- 作成者・配布者：Aalto University
- URL：https://userinterfaces.aalto.fi/typing37k/
- ライセンス：未確認（公式ページは「openly available」と述べるがライセンス名の明示なし）
- 用途：未使用（日本語フリックではない）

---

## 4. コード／モデル／ライブラリ（13件）

### azooKey 変換器（AzooKeyKanaKanjiConverter、azkkc）
- 作成者・配布者：azooKey
- URL：https://github.com/azooKey/AzooKeyKanaKanjiConverter
- ライセンス：MIT
- 用途：ベースライン実測（ピン留めリビジョン 5a9c4f672f627c8db48241a3abc22409257f92cb）。classic typo correction と Zenzai の2経路を全件で実測（旧版1,847件。2026-12-18の仕様修正後は1,726件で、2026-12-19の種文追加後は現行版1,800件で再実測）

### zenz-v3.2-small
- 作成者・配布者：Miwa-Keita
- URL：https://huggingface.co/Miwa-Keita/zenz-v3.2-small-gguf
- ライセンス：CC BY-SA 4.0（HFカード確認済み。旧文書のApache-2.0表記は誤り）
- 用途：azooKey Zenzai の変換モデル（GGUF Q5_K_M）。improvement12 では変換器rerankの診断対象

### mitsume-v1（nano／xsmall／small／medium）
- 作成者・配布者：sizumita
- URL：https://huggingface.co/sizumita/mitsume-v1-nano （他サイズも同作者のHFコレクション）
- ライセンス：重み Apache-2.0
- 用途：データセット側がLMの主用途。モデル自体のrerankは improvement12 で診断のみ

### nagamochi-v1-stage2
- 作成者・配布者：Miwa-Keita
- URL：https://huggingface.co/Miwa-Keita/nagamochi-v1-stage2
- ライセンス：重み Apache-2.0、同梱RWKV-7実装 Apache-2.0、トークナイザ CC BY-SA 4.0
- 用途：参照のみ。現行変換器への統合なし、未使用

### kanakanji-edge-33m
- 作成者・配布者：yuuki14202028
- URL：https://huggingface.co/yuuki14202028/kanakanji-edge-33m
- ライセンス：重み Apache-2.0、トークナイザ語彙 CC BY-SA 4.0（ku-nlp/gpt2-small-japanese-char 由来）
- 用途：参照のみ（小型モデルreranking・遅延比較の候補）。未使用

### sweet-zenz-v1.2
- 作成者・配布者：haruuuuu-1256
- URL：https://huggingface.co/haruuuuu-1256/sweet-zenz-v1.2-small ／ GGUF版 https://huggingface.co/haruuuuu-1256/sweet-zenz-v1.2-small-gguf
- ライセンス：CC BY-SA 4.0
- 用途：学習データ調査の対象（候補抽出の経由）。モデル自体は未使用

### jinen
- 作成者・配布者：togatogah
- URL：https://huggingface.co/togatogah/jinen-v2-small.gguf ／ https://huggingface.co/togatogah/jinen-v1-small.gguf
- ライセンス：v2 は CC BY-SA 4.0。v1 はライセンス表示が未確認
- 用途：参照のみ。未使用

### shuntelligence
- 作成者・配布者：shuntilettuce
- URL：https://github.com/shuntilettuce/shuntelligence
- ライセンス：種別は未確認（LICENSEファイルはあるが GitHub表示が Other（NOASSERTION））
- 用途：モデル調査の対象（shunti IME の変換モデル学習・評価コード）。参照のみ、未使用

### pykakasi 2.3.0
- 作成者・配布者：pykakasi プロジェクト
- URL：https://pypi.org/project/pykakasi/
- ライセンス：GPL-3.0-or-later
- 用途：Tatoeba／Common Voice／mitsume 等の読み変換に使用。公開コードのライセンス判断の論点

### SudachiPy／SudachiDict
- 作成者・配布者：WorksApplications
- URL：https://github.com/WorksApplications/SudachiPy ／ https://github.com/WorksApplications/SudachiDict
- ライセンス：Apache-2.0
- 用途：pykakasi の移行候補（未使用）。SudachiDict はゲート特徴の候補にも挙がった

### mozc 辞書
- 作成者・配布者：Google
- URL：https://github.com/google/mozc
- ライセンス：BSD-3 等（辞書データは ICOT 等の混在あり）
- 用途：improvement5 でゲート特徴として検証し、悪化のため不採用

### wordfreq
- 作成者・配布者：rspeer
- URL：https://github.com/rspeer/wordfreq
- ライセンス：未確認（V4 §6.4にライセンス記載なし）
- 用途：Flick-Error-Dataset 側の語彙生成に使われているもの。本プロジェクトの直接使用はなし

### JMdict
- 作成者・配布者：EDRDG
- URL：https://www.edrdg.org/jmdict/j_jmdict.html
- ライセンス：CC BY-SA 系
- 用途：Flick-Error-Dataset 側の語彙生成に使われているもの。本プロジェクトの直接使用はなし

---

## 5. 自作データ（7件、URLなし）

- ベンチマーク data.jsonl（現行版1,800件）：手書き種文331件（左文脈・読み・表記・ドメイン）に誤り操作（濁点／小書き省略、半濁点と濁点の取り違え、方向ずれ、隣キー、脱落、二重入力、転置、2誤り複合、誤りなし）をプログラムで適用し、読み単位で分割。旧版（1,847件）には「濁点／小書きの付加」（modifier_extra）が含まれていたが、12キーフリックの打鍵モデルと整合しないため2026-12-18に廃止し再生成した。2026-12-21には仕様修正2として、隣キータップを中心タップ同士に限定し、同キー方向ミスの180度真逆とフリック文字の二重入力を除き、該当する318件を同じ種別の自然な候補に差し替えた（件数・split・種別件数は不変）
- 訓練データ（拡張版）（100,000件）：手書き語彙・テンプレートから文脈付きフレーズを生成し、想定混合比で誤りを注入。外部コーパス不使用
- 実データスライス（JWTD 1,553件、GitHub Typo Corpus 41件）：両コーパスから「フリック幾何で説明できる、かな1文字置換」等を条件抽出（フリック起因と確認された誤りではなく参考スライス）
- OODフレーズ検証セット（6,902ペア）：弁天OODクリーンセット除染後3,824件から文末フレーズを切り出し、訓練と同じ混合比で誤りを注入したクリーン／誤りのペア
- OODクリーンセット（Tatoeba由来）（3,000件）：Tatoeba から層化サンプリングで構築した分布外クリーン文。過剰修正の初期評価用
- 文中フレーズ検証セット（6,902行）：弁天セット3,824件から右側に3かな以上の後続がある文中フレーズを切り出し、同手順でペア化。右文脈検証専用
- 青空文庫独立評価セット（1,142ペア／2,284行、511作品・55著者）：aozorabunko-clean から完全一致および8-gram窓で除染して構築。確認専用に1回だけ使用し、調整には使っていない

---

## 件数内訳

- 論文：22件
- Apple特許：4件
- データセット／コーパス：17件
- コード／モデル／ライブラリ：13件
- 自作データ：7件

improvement毎の試行・主要数値・採否の記録は、別ファイル
[IMPROVEMENT_RECORDS.md](IMPROVEMENT_RECORDS.md)
（improvement1〜22、improvement15はREPORT_B分を含む）を参照。
