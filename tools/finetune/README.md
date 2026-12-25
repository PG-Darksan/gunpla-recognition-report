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

## 公平に比べる為の決まり

- 同じ機体の系列（派生機、色違い）は、学習側とテスト側に跨らせない
- 条件や混合率の選択は検証用キットだけで行い、テスト用キットは最後の採点にだけ使う
- 背景の差し替えに使う写真は、学習用と評価用で別の物を使う
- 評価の画像は固定の乱数で一度だけ作り、全モデルに同じ物を出す

## 使う重み（`$FT_WORK/dl_weights/` に置く）

`zoo.py` の `ZOO` にファイル名が有ります。SigLIP 2・SigLIP・ViT（AugReg）は Google の公開バケット、Swin は公式の GitHub Releases、EfficientNetV2・ResNet50・MobileNetV3 は timm の GitHub Releases、ConvNeXt（1k版）は Keras の公開バケット、DINOv2・ConvNeXt（22k版）は Meta の公開サーバー（`dl.fbaipublicfiles.com`）、DINOv3・CLIP は Hugging Face から入手出来ます。DINOv3 は独自の利用許諾なので、使う前に条件を確認して下さい。

大型の4つ（`siglip2_g16`・`dinov2_g14`・`vit_h14`・`vit_l16`）は、Hugging Face の timm の頁（`vit_giantopt_patch16_siglip_256.v2_webli`・`vit_giant_patch14_dinov2.lvd142m`・`vit_huge_patch14_224.orig_in21k`・`vit_large_patch16_224.augreg_in21k`）の `model.safetensors` を使います。どれも Apache-2.0 です。`vit_h14` だけは初期の学習法の版しか無いので、同じ学習法の ViT-B/16（`vit_b16_orig`、`vit_base_patch16_224.orig_in21k`）を対照に使います。

384px版の SigLIP2・SigLIP（`siglip2_b16_384`・`siglip_b16_384`）も同じ Google の公開バケット（big_vision）に有ります。学習時の記憶量が大きいので、16GBの計算機では1本ずつ動かし、他の重い処理と重ねない事。
