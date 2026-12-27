# 商用利用出来るデータだけでの再検証

ガンプラの検証で使った写真（dalong.net）と背景（Imagenette、COCO）には、商用の資料に使えない物、条件を1枚ずつ確かめる必要が有る物が含まれます。そこで、条件の明らかなデータだけで、同じ形の検証をやり直す為の一式です。結果の数値はここには置きません。

## 使う物と利用条件（2026-12-26 確認）

| 物 | 条件 | 出典 |
|---|---|---|
| 製品の写真：Amazon Berkeley Objects（ABO）の椅子・ソファの360度写真 | CC BY 4.0（出典の表示が必要） | 配布元の `README.md`・`LICENSE-CC-BY-4.0.txt`（https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html ）。2021年の公開時は CC BY-NC 4.0 で、論文や AWS の一覧には古い表記が残っている |
| 部屋の背景：Poly Haven の屋内の全周写真 | CC0 | https://polyhaven.com/license 。入手元の Kubric の一覧（`HDRI_haven.json`）でも1件毎に CC0 1.0 と記載 |
| 学習済みの重み5つ | Apache-2.0 | Hugging Face の timm の各頁。ViT の2つは ImageNet-21k、DINOv2 は LVD-142M、SigLIP 2 は WebLI で学習された物で、元の学習写真の条件とは別 |
| 切り抜き | 自前で学習（`segment.py`） | 以前使った IS-Net・U2NetP は、学習データの商用利用の条件を確認出来ないので使わない |

ABO の表示：写真 © Amazon.com、CC BY 4.0。データセットの作成 Matthieu Guillaumin, Thomas Dideriksen, Kenan Deng, Himanshu Arora（Amazon.com）, Jasmine Collins, Jitendra Malik（UC Berkeley）。切り抜き、縮小、背景の合成、輪郭強調の変更を加えている。

## 手順

作業フォルダ（このリポジトリの外）の中で、順に実行します。`dl_weights/` に重み、`abo/` に `listings/metadata/` と `spins.csv.gz` を置きます。

1. `1_select.py` → `2_photos.py`・`3_backgrounds.py` → `4_similar.py` → `5_sets.py`：製品の系列毎、背景の撮影場所毎に、学習・検証・テストへ分ける。区別出来ない重複と、組をまたぐそっくりな製品は外す
2. `segment.py train` → `segment.py apply val.npz test.npz curve_tr.npz`：製品の形を求める部品
3. `pick_variant.py siglip2_b16,dinov2_b14,vit_b16`：輪郭強調の種類を、検証用の製品だけで比べる
4. `6_batches.py <種類>` → `train_curve.py '{"model":"vit_b16","arm":"plain"}'`（`edge` は `"shelf":"e"` も付ける）：学習。`runs/*.json` に学習損失・検証損失・止めた所が残る。上限の150歩を延ばして早期停止が掛かるかを見る時は `"steps":450` を付ける
5. `7_score.py <モデル> <frozen|plain|edge>` → `8_table.py`：採点。方法と断る線は検証用だけで決める
6. `opus_quiz.py`：同じ棚と問題を、生成AIに写真だけで解かせる
7. `9_curves.py`：5モデルの学習曲線（学習損失と検証損失）を図にする
