# PDF から図・型番・詳細を取り出し、検証済みのモデルへ渡す

PDF（カタログ、部品表、スキャン）から「図の画像・型番・詳細（名称、個数、材質、価格など）」を1組ずつ取り出し、
[`tools/finetune`](../finetune) の照合モデルの棚にする道具です。外部の API は使いません。動かすのは公開された重みだけで、CPU で足ります。

**結果の数値と画像はここには置きません。** 閲覧パスワードで開く検証レポートの「部品識別」⑦ に載せます。

## 使うモデル

| 役割 | モデル | ライセンス |
|---|---|---|
| 頁の中の図・表の位置 | PP-DocLayoutV3 | Apache-2.0 |
| 文字の位置 | PP-OCRv6 small（検出） | Apache-2.0 |
| 文字の読み取り | PP-OCRv6 medium（認識） | Apache-2.0 |
| 図の照合（渡す先） | DINOv2 等。`tools/finetune` を参照 | 同左 |

## 使い方

```bash
pip install onnxruntime opencv-python-headless pypdfium2 pyyaml numpy pillow
export PDF_MODELS=$PWD/pdf_models
python tools/pdf_extract/engine.py get                       # 重みを1回だけ取得
python tools/pdf_extract/extract.py カタログ.pdf -o out      # out/カタログ/ に items.json・items.csv・img/
```

`items.csv` は1行が図1つです。**`要確認` が空でない行は、人が見て下さい。** 型番が無い、他と桁数が違う、同じ型番が複数有る、文字の確からしさが低い等の理由が入ります。
実在のカタログでは、寸法や価格を型番と取り違える事が多いので、**カタログ毎に型番の書き方を `--id-pattern 'HG-\d{4}'` の様に指定するのを勧めます**。指定に合う語だけを型番の候補にします。長い番号の一部だけに合う事は有りません。指定しても、図と型番の組み合わせの誤りは残ります。
表の升の文字が繋がって出る PDF は、`--ocr always` で文字認識に切り替えて下さい。

取り出した画像を、検証済みのモデルに渡します（`$FT_WORK` は `tools/finetune/README.md` の作業フォルダ）。

```bash
cd $FT_WORK; F=/path/to/tools
python $F/pdf_extract/to_model.py product cat out/*/items.json --query 写真/   # 棚と質問を作る
python $F/finetune/open/match.py cat dino=dinov2_b14 sig=siglip2_b16          # 照合。学習済みの重みは dinov2_b14:重み.pt
python $F/pdf_extract/to_model.py rank cat match/cat_dino.npy match/cat_sig.npy   # cat_answer.csv（写真毎の型番・詳細・上位5件）
```

写真の中の製品の位置は、`open/locate.py` の学習済みの `det_head.pt` が有ればそれで、無ければ公開の切り抜きモデル（`dl_seg/u2netp.onnx`）で決めます。どちらも無いと写真全体を照合するので、背景の有る写真では大きく外れます。

部品は `product` を `part` に、照合を `parts/pfeat.py cat dinov2_b14`、点のファイルを `pm/cat_dinov2_b14.npz` に替えます。

## 処理の流れ（`extract.py`）

1. 頁を 200dpi で画像にする。PDF 内の文字は、一部を OCR と突き合わせて正しい時だけ使う。文字化けなら OCR に切り替える
2. スキャンは傾きを直す
3. 図の枠を決める。埋め込み画像が有ればその物を使い（劣化無し）、無ければ配置のモデル、写真の境目、線画のまとまりから探す
4. 表は行と見出しで、それ以外は図の上下左右のどちらに番号が付くかを頁毎に決めて、型番と組にする
   - 図毎に違う型番が揃わない頁（実在のカタログに多い）は、番号の塊を先に見付けて図に付ける方法（`catalog.py`）に切り替える。価格・寸法・日付を除き、「品番」「Model No.」等の見出しが付いた値を優先する
5. 型番の「形」（英字と数字の並び方）を文書全体から決め、形の合わない物に `要確認` を付ける

## 試験

```bash
python bench/make.py  <素材> data --seed 101 --docs 3             # 10種類 × 4状態の PDF と正解
python bench/make.py  <素材> new  --seed 202 --docs 3 --set new   # 調整に使っていない4種類（bench/unseen.py）
python bench/score.py data result                                 # 図・型番・詳細の正解率
python bench/shelf.py make <素材> e2e                             # 検証済みの問題と同じ製品・部品のカタログ（通しの試験用）
```

素材（写真、書体）は公開しません。

## 取れない物

- ランナー表（枠に繋がった部品の横に丸数字だけが有る図）。部品1つずつの切り抜きも、「A」＋「④」の様な型番の組み立ても、していません
- 雑誌風の頁（型番が文章の終わりに有る）。隣の記事の型番が付く事が有ります
- 写真を挟んで型番の反対側に有る名前
- 1つの型番に写真が何枚も有る頁。「同じ型番が複数」と出るか、型番無しになります。向き毎に別の PDF にすれば使えます
- 縦書きと手書きは、試していません
