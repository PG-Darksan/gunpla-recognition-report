# 画像検索モデルの微調整（ファインチューニング）検証ツール

公開されている学習済みの画像モデルを、製品写真で微調整し、「写真 → 製品の特定」がどう変わるかを同じ問題で比べる為の一式です。

**結果の数値と画像はここには置きません。** 閲覧パスワードで開く検証レポートの中だけに載せます。

## 手順

`FT_WORK` に作業フォルダ（このリポジトリの外）を指定し、そのフォルダの中で順に実行します。写真は `$FT_WORK/dl_dalong/img/` に保存します。

| 順 | ファイル | 内容 |
|---|---|---|
| 1〜4 | `1_crawl_pages.py` 〜 `4_crawl_images.py` | 写真の収集、説明文による分類、学習／検証／テストの分割 |
| 5 | `5_prepare.py` | 大きさを揃え、切り抜きマスクを作る |
| 6 | `6_build_sets.py` | 棚と評価問題を固定の乱数で作る |
| 7 | `run_queue.py queue.json <スレッド数> [名前の先頭]` | 学習と評価をまとめて実行 |
| 8 | `analyze.py` | 集計、95%区間、McNemar 検定 |
| 9 | `extra.py`・`extra_an.py` | 切り抜き前処理と、棚の枚数を増やした時の比較 |
| 10 | `fuse.py`・`fuse2.py` | 複数モデルの併用。`fuse2.py` は SigLIP＋DINOv2 の組を再学習の前後で比べる |
| 11 | `7_export_eval.py` | レポートと同じ評価問題（100問＋未知20問）を、公開中の暗号化ZIPから取り出す。閲覧パスワード（`REPORT_PASSWORD`）だけで動く。出力の `images/` を `legacy.py` に渡す |
| 12 | `legacy.py <画像フォルダ> 名前=モデル[:重み]…` | 以前の評価問題（100問＋未知20問）の特徴を作る。使うモデルは `train.py` の `exclude` で、評価に出る機体を学習から外しておく |

1条件だけなら `python train.py '{"name":"test","model":"vit_b16","mode":"full"}'` で動きます。指定出来る項目は `train.py` の先頭の `C` を見て下さい。

## 10億個級のモデルを、GPU の無い 16GB の計算機で学習する

`train.py` の設定に `"lowmem":true` を足すと、全ての層の学習を省メモリ版（`lowmem.py`）で行います。学習の手順と式は通常版と同じで、途中の値の計算し直し、勾配と Adam の状態の16ビット化、重みのディスク退避で記憶量を減らします。

- 約11.6億個のモデルで、最大約13GBを使う。他の処理と重ねず、1本ずつ動かす事
- 空き容量が、1本につき約10GB要る（採点が終わると自動で消える）
- `amx_bf16` に対応した CPU が前提。対応していないと、記憶量は足りても時間が掛かり過ぎる
- 早期停止とも併用出来る。途中の保存に、検証の記録も含める

## 公開モデルの組み合わせで、生成AIと同じ100問を解く（`open/`）

公開されていて手元で動くモデルだけを組み合わせます。条件は、100問と機体が重ならない製品で作った練習問題だけで決め、100問は最後に1回だけ解きます。`FT_WORK` の中で、順に実行します。

| 順 | ファイル | 内容 |
|---|---|---|
| 1 | `open/practice.py` | 練習問題（`prox`）を作る。背景は部屋の写真（`dl_coco/train`・`dl_coco/val` に置いた JPEG） |
| 2 | `open/locate.py` | 写真の中の製品の位置を探す小さな部品を学習する。`locate.py legacy100` の様に名前を付けると、学習済みの部品で位置だけを求める |
| 3 | `run_queue.py` | 画像モデルを `"aug":"room"`（部屋に置いた様に見せる加工）と `"exclude"`（評価に出る機体を外す）付きで学習する |
| 4 | `open/match.py` | 製品を拡大した切り出しと棚の写真を、小片（14〜16px 角）毎に照合する |
| 5 | `open/score.py cand` → `open/vlm_pick.py` | 1位と2位の点差が小さい問だけ、公開の画像対応AI（llama.cpp で動かす）に上位4候補から選ばせる |
| 6 | `open/score.py show` | 正解率、95%区間、未知の製品の見分けを出す |

100問の側は、`open/hundred.py` で練習問題と同じ形に揃えてから、2・4・5・6 を `legacy100` の名前で実行します。

最終版で使うモデルは `vit_l16`・`vit_b16`・`siglip2_b16`・`dinov2_b14`・`siglip2_g16` の5つで、同じ重みで足します（学習の加工は `vit_b16` だけ `"strong"`、他は `"room"`）。5 は練習問題で上積みが無かったので、最終版では使っていません。

### 輪郭を強調した写真で解く（`open/contour.py`・`open/contour_match.py`）

レポートの「輪郭強調＋周辺背景保持」と同じ5種類の処理を写真に掛け、同じ5モデルの組で解きます。2・3 が済んだ `FT_WORK` の中で実行します。

1. `contour.py prox`：処理した写真を `ctr/` に作る（`REPORT_PASSWORD` が要る）
2. `contour_match.py run prox`：強調無し、問題だけに処理、棚にも処理、の10条件を照合する（4コアで約2時間40分）
3. `contour_match.py show prox`：採点。元の写真の点と足した条件も出る。選んだ条件だけを `legacy100` で解く

### 生成AIにも、同じ条件で解かせる（`open/vlm_all.py`）

公開モデルと生成AIを比べる時は、選ぶ範囲と手がかりを揃えます。画像検索で候補を絞ってから渡したり、製品名を文字で渡したりした成績は、公開モデルの成績と並べて比べません。

| 揃える事 | 内容 |
|---|---|
| 選ぶ範囲 | カタログの100製品全部（写真300枚）を、毎回見せる |
| 手がかり | 公開モデルに渡すのと同じ写真ファイル（長辺288px）だけ。製品名、ファイル名、元の番号、検索の点は渡さない。道具も使わせない |
| 番号 | 元の並びは同じ機体が続いて手がかりになるので、混ぜ直してから付ける |
| 問題同士 | 1問ずつ、カタログを見せた直後の状態から別々に始める |

`7_export_eval.py` の出力を `legacy/` に置き、`FT_WORK` の中で実行します。Claude Code の CLI（`claude -p`）を使います。

1. `vlm_all.py check <モデル>`：写真300枚が全部届いているかを、カタログの写真だけで確かめる
2. `vlm_all.py run <モデル> <名前> [乱数]`：120問を解く（約1分）。1回目を本番の値とし、乱数を変えた2回目以降は揺れを見る為に使う
3. `vlm_all.py score <名前>…`：採点

`claude -p` が使えない時は `open/vlm_batch.py` で、10問ずつのフォルダに分けた問題を作り、1フォルダ毎に新しく始めた生成AIに解かせます。1問ずつ別々に解かせた成績とは条件が少し違うので、並べる時はその事を書きます。

部品は `parts/vlm_parts.py` で、部品名・キット名・検索の点を除いた、番号と写真だけの問題を作ります。選択肢は、公開モデルと同じ候補5件（`five`）と、80部品全部（`all`）の2通りです。25問ずつのフォルダに分かれるので、1フォルダ毎に新しく始めた生成AIに解かせます。

1. `vlm_parts.py make <評価一式を開いたフォルダ> <問題の出力先> <対応表.json>`：問題と、生成AIに渡す指示文を作る。対応表は正解を含むので、解く側から見えない場所に置く
2. 生成AIが、各フォルダの `answers.json` に答えを書く
3. `vlm_parts.py score <対応表.json> <問題の出力先> five all`：採点

### カタログに無い製品を断る：広い参照棚（`open/wide_*.py`）

カタログの製品だけと比べると、良く似た別製品を「一番似ている物」として答えてしまいます。そこで、カタログに無い製品も載せた参照棚を別に持ち、カタログの1位より参照棚の1位の方が似ていれば「カタログに無い」と断ります。

| 順 | ファイル | 内容 |
|---|---|---|
| 1 | `1_crawl_pages.py dl_pages urls.txt 5000` → `2_parse_pages.py dl_pages kits_wide.json` | 対象の分類の全製品の頁を集める |
| 2 | `open/wide_get.py kits_wide.json dl_wide` → `open/wide_prep.py` | 1製品3枚の写真で参照棚を作り、質問と同じ写真を外す |
| 3 | `open/more_kits.py list xw` →（`xw` の中で）`4_crawl_images.py`・`5_prepare.py` → `open/more_kits.py pack xw` | 学習に足す製品を集める。`train.py` の `"extra":"extra.npz"` で渡す |
| 4 | `open/wide_match.py <名前=モデル:重み…>` | 練習問題480問と本番120問を、カタログと参照棚の両方と照合する。隠れた所や背景の小片に引きずられないまとめ方も、同時に計算する |
| 5 | `open/wide_judge.py <モデル…>`（本番を解く時は末尾に `score`） | 断る線を練習問題だけで決め、成績を出す |

- 参照棚は、未知の製品の一覧を見ずに、サイトの対象分類から機械的に作ります。未知の製品自身が参照棚にも無い場合の成績も、必ず一緒に出します（見分けはその分落ちます）
- 参照棚に載っている製品を断る方法なので、発売されたばかりの製品等を断るには、参照棚の更新が要ります

## 部品の識別：切り離した部品の写真から、ランナー写真の部品を当てる（`parts/`）

切り離した部品は、裏返しや斜めの向きで写ります。そこで、部品だけを切り抜き、向きと表裏を問わずに小片同士を比べるモデルを学習します。正解の組は、同じキットの「部品を並べた写真」と「ランナー写真」から自動で作ります。`FT_WORK` の中で、次の順に実行します。

| 順 | ファイル | 内容 |
|---|---|---|
| 1 | `parts/crawl_info.py` → `parts/pickkits.py` → `parts/getparts.py $(cat pk.txt)` | 写真の有るキットを調べ、学習に使うキットを選び、写真を取得する。評価に関わるキットの系列は `parts_exclude.json`（正規表現。公開しない）で外す |
| 2 | `parts/getparts.py <練習用4キット>` → `parts/mkpairs.py` → `parts/pquiz.py` | 練習問題 `pdev` を作る。正解の組（`parts/labels.py`）は、Claude が写真を見て付けた |
| 3 | `parts/pfeat.py pdev mask` → `parts/psil.py pdev` | 問題と棚の部品を切り抜き、輪郭と色の近さを求める。`mask` の代わりにモデル名（`dinov2_b14` 等）を渡すと、学習していないモデルの成績を測れる |
| 4 | `parts/pseudo.py <キット…>` | 学習していない DINOv2 で、互いに一番似た組を集める。`parts/plcheck.py` で正しさを確かめる |
| 5 | `parts/ptrain.py '{"name":"p1"}'` | 1回目の学習（約20分） |
| 6 | `parts/relabel.py p1 <キット…>` → `parts/ptrain.py '{"name":"p2","init":"p1","pl":2,"steps":350,"lr":1.5e-5,"seed":2,"ev":175}'` | 学習したモデルで組を付け直し、2回目の学習をする。`parts/plcheck2.py` で正しさを確かめる |
| 7 | `parts/pnetfeat.py pdev p1`（`p2` も）→ `parts/unk3.py p1 p2 p1,p2` | 練習問題の正解率と、未知の部品の見分けを測り、方法を決める |
| 8 | `parts/preal.py <評価一式を開いたフォルダ>` → 3 と 7 を `preal` の名前で実行 → `parts/pfinal.py p1,p2 score` | 本番を解く。重みと「該当無し」と断る線は、練習問題だけで決まる。採点した回数は `real_count.txt` に残る |

- 未知の問は、正解の部品を棚から抜いて作ります。点を問毎に揃えてから抜くと、正解の点が平均と幅に残って成績が甘く出るので、必ず抜いてから計算します（`unk3.py`）
- 1つの学習が約4GB、照合が約5GBを使います。16GB の計算機では、重ねて動かさない事

### 本番と同じ部品の別写真で学習する（`parts/same80/`）

本番の80部品そのものを、本番の問題とは別の写真で学習し、80部品全部から選ばせて測ります。別の写真は、同じ製品の別の角度の写真と、同じ金型を使う別製品の写真から集めます。`FT_WORK` で動かし、対応表の `same80_pairs.json`、本番の問題の切り抜き位置 `drop_loose.json`、カタログ `catalog.json` は公開しません。

1. `parts/same80/1_match_similar.py` → `2_match_views.py`：棚の写真を、別の写真に重ね合わせる
2. `parts/same80/3_number_loose.py` → 目で見て `same80_pairs.json` を書く → `4_views.py`：学習に使う写真を切り出す。別の写真が無い部品も表示する
3. `parts/pseudo.py <本番の4製品>` → `5_rest.py`：同じ製品の、問題に出ない部品の対を足す（本番の問題の部品は `drop_loose.json` で外す）
4. `parts/same80/pvar.py` → `parts/pfeat.py pvar mask` → `parts/psil.py pvar` → `parts/same80/train.py '{"name":"sA","loose":false,"steps":300,"ev":100,"ev0":1}'`：切り離した別写真を練習問題に回し、学習の長さを決める
5. `parts/same80/train.py '{"name":"sF","steps":300,"ev":300,"evalsets":["pdev"]}'`：全部の写真で学習する（4コアのCPUで約35分）
6. `parts/pnetfeat.py pdev sF`、`parts/pnetfeat.py preal sF` → `parts/pfinal.py sF score`：本番を1回だけ解く

## 早期停止

学習の途中で、検証用キットの1位正解率（4条件の平均）を測ります。伸びなくなったら打ち切り、一番高かった時の重みに戻してから、混合率の選択と採点に進みます。テスト用キットは使いません。

| 項目 | 既定 | 意味 |
|---|---|---|
| `early` | `true` | `false` にすると、途中の検証をせず最後まで学習する（2026-12-25 迄の結果はこの条件） |
| `eval_every` | 25 | 何回の更新毎に検証するか。最後の回は必ず検証する |
| `patience` | 3 | 最高点を更新出来ない検証が何回続いたら打ち切るか |
| `min_delta` | 0 | 更新と見なすのに必要な伸び（ポイント） |
| `samples` | 6000 | 学習の長さの上限（48枚×125回）。学習率はこの上限に合わせて下がる |

既定では、早くても100回目迄は打ち切りになりません。上限を伸ばして早期停止に任せる時は `"samples":12000`（250回）等にします。検証の記録は `runs/<名前>.json` の `early` に残り、早期停止なしの結果では `null` か項目無しになります。

## 本番と同じ製品の別画像で学習する（`same100/`）

カタログに登録した100製品そのものを、本番とは別の写真で学習します。どれを組むかも、同じ製品の別の写真で作った練習問題で決めます。`7_export_eval.py` の出力を `legacy/` に置き、`FT_WORK` の中で実行します。

1. `legacy/meta.json` の `page_url` を `urls100.txt` に書き出し、`1_crawl_pages.py dl_pages100 urls100.txt 5000` → `2_parse_pages.py dl_pages100 kits100.json`
2. `same100/1_list.py` → `4_crawl_images.py dl_dalong/img` → `5_prepare.py`
3. `same100/2_similar.py` → `same100/3_sets.py`：本番の写真と、その元、ほぼ同じ写真を外してから、学習用・検証用・練習問題に分ける
4. `open/locate.py` → `run_queue.py same100/queue.json 4`
5. `open/match.py prox l_vit_l16=vit_l16:runs/l_vit_l16.pt …` → `same100/4_pick.py`：組を決める
6. `open/hundred.py` → `open/locate.py legacy100` → `open/match.py legacy100 …` → `same100/4_pick.py final`：本番を1回だけ解く

背景の部屋の写真（COCO val2017 の5,000枚）は、ファイル名の順に並べ、5枚毎の5枚目（番号を0から数えて、5で割った余りが4の物）を `dl_coco/val`、残りを `dl_coco/train` に置きます。この分け方で、以前の練習問題と同じ画像になります。

`queue.json` の最後の2つ（ViT-H/14 と、DINOv2 の ViT-g/14）は、大きいモデルを足して試す為の物です。`match/` に照合の結果が有れば、`4_pick.py` が組の候補に加えます。要らない時は、`run_queue.py same100/queue.json 4 l_vit_l l_vit_b l_siglip2 l_dinov2_b` の様に、学習する名前を渡します。

カタログの300枚だけで学習した時と比べるには、空の作業場所を別に作り、その中で `same100/5_catalog_only.py <元の作業場所>` を実行してから、4 以降を繰り返します。変わるのは学習に使う写真だけで、検証、練習問題、本番は同じ物です。組は選び直さず、元と同じ組で比べます。

学習曲線に検証損失を入れるには、`3_sets.py` の後に `same100/6_curve.py` を実行し、`train.py` の設定に `"curve":"curve_tr.npz"` を足します。検証の度に、学習に使った写真から作った問題と検証用の問題の損失を、学習と同じ式で測って `early.val` に残します（`[歩数, 正解率, 学習側の損失, 検証側の損失]`）。加工と写真の間引きを無くし、問題の作り方も揃えるので、2つの損失はそのまま比べられます。学習の結果は変わりません。

### CNN を再学習して、直接分類する（`same100/cnn.py`・`same100/cnn_pick.py`）

画像検索をせず、公開されている CNN の最後の層を100製品の分類に付け替えて再学習します。学習写真、加工、検証用の問題、練習問題、本番は、上の画像検索のモデルと同じです。上の 3 と、`open/hundred.py`、`open/locate.py`（`prox` と `legacy100` の両方）迄済んだ作業場所で実行します。

1. `same100/cnn.py '{"name":"c_convnext_b","model":"convnext_b"}'`：再学習。`model` は `convnext_b`・`convnext_l`・`effnetv2_m`。`convnext_l` は `"ckpt":true` を足すと16GBの計算機で動く
2. `same100/cnn_pick.py c_convnext_b c_convnext_l c_effnetv2_m`：練習問題だけで、写真の見せ方（全体・製品の拡大・両方）と、どれを組むかを決める
3. `same100/cnn_pick.py final`：本番を1回だけ解く

重みは timm の Hugging Face の頁の `convnext_base.fb_in22k`・`convnext_large.fb_in22k`・`tf_efficientnetv2_m.in21k` で、どれも Apache-2.0 です。ConvNeXt V2 の公開重み（CC BY-NC）は商用利用出来ず、DINOv3 の ConvNeXt は独自の利用許諾なので使いません。

分類なので、100製品に無い物を増やすには学習し直しが要ります。

## 商用利用出来るデータだけでの再検証（`commercial/`）

ガンプラ以外の、利用条件の明らかな写真だけで同じ形の検証をする一式です。検証損失による早期停止と学習曲線の記録も有ります。`commercial/README.md` を見て下さい。

## 公平に比べる為の決まり

- 同じ機体の系列（派生機、色違い）は、学習側とテスト側に跨らせない
- 条件や混合率の選択は検証用キットだけで行い、テスト用キットは最後の採点にだけ使う
- 背景の差し替えに使う写真は、学習用と評価用で別の物を使う
- 評価の画像は固定の乱数で一度だけ作り、全モデルに同じ物を出す

## 使う重み（`$FT_WORK/dl_weights/` に置く）

`zoo.py` の `ZOO` にファイル名が有ります。SigLIP 2・SigLIP・ViT（AugReg）は Google の公開バケット、Swin は公式の GitHub Releases、EfficientNetV2・ResNet50・MobileNetV3 は timm の GitHub Releases、ConvNeXt（1k版）は Keras の公開バケット、DINOv2・ConvNeXt（22k版）は Meta の公開サーバー（`dl.fbaipublicfiles.com`）、DINOv3・CLIP は Hugging Face から入手出来ます。DINOv3 は独自の利用許諾なので、使う前に条件を確認して下さい。

大型の4つ（`siglip2_g16`・`dinov2_g14`・`vit_h14`・`vit_l16`）は、Hugging Face の timm の頁（`vit_giantopt_patch16_siglip_256.v2_webli`・`vit_giant_patch14_dinov2.lvd142m`・`vit_huge_patch14_224.orig_in21k`・`vit_large_patch16_224.augreg_in21k`）の `model.safetensors` を使います。どれも Apache-2.0 です。`vit_h14` だけは初期の学習法の版しか無いので、同じ学習法の ViT-B/16（`vit_b16_orig`、`vit_base_patch16_224.orig_in21k`）を対照に使います。

384px版の SigLIP2・SigLIP（`siglip2_b16_384`・`siglip_b16_384`）も同じ Google の公開バケット（big_vision）に有ります。学習時の記憶量が大きいので、16GBの計算機では1本ずつ動かし、他の重い処理と重ねない事。
