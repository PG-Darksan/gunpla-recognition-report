#!/usr/bin/env python3
"""ローカルNN（手元で動く画像検索モデル）の微調整検証を、「発展検証」タブの④と、先頭の「総合比較」に載せる。
何度実行しても1つだけになる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_finetune.py <作業フォルダ> [finetune_study.json] [--video=<フォルダ>] [--no-push]

finetune_study.json を省くと、レポートに今入っている結果をそのまま使う（表示だけを直す時）。
先頭の頁に出す文と数値は、その中の overview に書く。無ければ先頭の頁には何も出さない。
モデルの構造と、学習した層の図解は arch に、学習設定と学習曲線は training に、モデルの大きさの比較は size に、
公開モデルの組み合わせ（生成AIと同じ100問）は open に書く。
学習に使った写真と、使っていない写真の損失の図は training の valcurve に書く。
無ければその部分は出ない。
--video を付けると、モデルの仕組みの解説動画を入れる（差し替える）。フォルダには models.mp4、
models_video_poster.jpg、video.json（front/data.json の videos に書く1件分）を置く。一度入れれば、次からは付けなくて良い。

作業フォルダは公開リポジトリの外に作る。中身を取り出し、書き換え、閉じ直す迄を行う。
結果の数値（finetune_study.json）は暗号化した data/ の中にだけ入り、このリポジトリに平文では残らない。
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
S, E = "FT:START", "FT:END"

BUTTON = '\n      <button type="button" class="subtab-btn" role="tab" data-subtab-group="advanced" data-subtab="adv-ft">④ ローカルNNの微調整検証</button>'
JUMP = '\n      <button type="button" class="hero-quick-link emerald" data-jump-tab="advanced" data-jump-sub="adv-ft">★ ローカルNN（微調整）検証 →</button>'
VIDEO_ID = "models"
VIDEO_MARK = "    <!-- FT:VIDEO -->\n"
VIDEO = """    <div class="figure-card" id="ft-video">
      <div class="figure-head">
        <h3 class="figure-title">動画：ViT・SigLIP 2・DINOv2 の仕組みと、学習のしかた（{length}）</h3>
        <span class="figure-caption">3つの共通点と違い、写真の見え方、今回学習させた層と結果</span>
      </div>
      <div data-video="models"></div>
      <p class="story-credit">動画の音声: VOICEVOX:九州そら。写真: dalong.net</p>
    </div>
"""
VIDEO_QUICK = '\n      <span data-open-deck="models-video" data-label="▶ 画像AIの解説 ({short})"></span>'
DECK_QUICK = '\n      <span data-open-deck="nn" data-label="画像AIの内部構造 (17枚)"></span>'
LEGEND = '<div class="ft-legend">{}</div>'
ARCH_KEYS = '<span><i class="sq train"></i>学習した（重みを更新）</span><span><i class="sq calc"></i>重みが無い（計算だけ）</span>'
PANE = f"""<!-- {S} -->
  <div id="subpane-adv-ft" class="subtab-pane hidden" data-subpane-group="advanced">
    <div class="callout" id="ft-lead" style="margin-bottom:14px;"></div>
    <div class="kpi-strip" id="ft-kpis"></div>
    <div class="figure-card" id="ft-legacy">
      <div class="figure-head">
        <h3 class="figure-title">同じ100問での比較：公開モデルの組と生成AI</h3>
        <span class="figure-caption">型番を1位で当てた率。上の段は、選ぶ範囲（100製品全部）と手がかり（写真だけ）を揃えた比較。下の段は条件が違うので、上の段とは比べられない</span>
      </div>
      {LEGEND.format('<span><i class="after"></i>画像検索・再学習後</span><span><i class="before"></i>画像検索・再学習前</span><span><i class="ai"></i>生成AI</span><span><i class="ci"></i>95%区間</span>')}
      <div class="ft-plot" id="ft-legacy-plot"></div>
      <div id="ft-legacy-body" style="margin-top:14px;"></div>
    </div>
    <div class="figure-card" id="ft-open">
      <div class="figure-head">
        <h3 class="figure-title" id="ft-open-title"></h3>
        <span class="figure-caption" id="ft-open-caption"></span>
      </div>
      <div class="callout" id="ft-open-lead" style="margin:0 0 14px; font-size:0.84rem;"></div>
      {LEGEND.format('<span><i class="after"></i>公開モデルの組</span><span><i class="before"></i>出発点</span><span><i class="ai"></i>生成AI</span><span><i class="ci"></i>95%区間</span>')}
      <div class="ft-plot" id="ft-open-plot"></div>
      <div id="ft-open-body" style="margin-top:14px;"></div>
    </div>
    <div class="figure-card">
      <div class="figure-head">
        <h3 class="figure-title">モデル別：微調整の前と後</h3>
        <span class="figure-caption">学習に使っていない150キットの写真を、582キットの棚から1位で当てた率（4条件の平均）</span>
      </div>
      {LEGEND.format('<span><i class="before"></i>微調整前</span><span><i class="after"></i>微調整後</span>')}
      <div class="ft-plot" id="ft-models"></div>
      <div class="table-wrap" style="margin:14px 0 10px;">
        <table class="vlm-table">
          <thead><tr>
            <th>モデル</th><th class="num">微調整前</th><th class="num">微調整後<br>(95%区間)</th>
            <th class="num">T1<br>角度・ポーズ</th><th class="num">T2<br>部分アップ</th><th class="num">T3<br>背景差し替え</th><th class="num">T4<br>画質劣化</th>
            <th class="num">5位以内</th><th class="num">学習済み<br>キットの新写真</th><th class="num">改善 / 悪化<br>(問)</th><th class="num">学習時間<br>(CPU)</th>
          </tr></thead>
          <tbody id="ft-model-rows"></tbody>
        </table>
      </div>
      <div class="callout" id="ft-model-note" style="margin:0; font-size:0.8rem;"></div>
    </div>
    <div class="figure-card" id="ft-size">
      <div class="figure-head">
        <h3 class="figure-title" id="ft-size-title"></h3>
        <span class="figure-caption">同じ作り方のモデル同士を線で結ぶ。点に触れると内訳が出る</span>
      </div>
      <div class="callout" id="ft-size-lead" style="margin:0 0 14px; font-size:0.84rem;"></div>
      <div class="ft-legend" id="ft-size-legend"></div>
      <p class="fc-axis-note" style="margin-bottom:6px;">縦：微調整後の1位正解率（582択・4条件の平均）　横：重みの個数（右へ進む程大きい。目盛りは対数）</p>
      <div id="ft-size-plot"></div>
      <div class="table-wrap" style="margin:16px 0 10px;">
        <table class="vlm-table">
          <thead><tr>
            <th>モデル</th><th class="num">重みの個数</th><th class="num">微調整前</th><th class="num">微調整後<br>(95%区間)</th>
            <th class="num">T3<br>背景差し替え</th><th class="num">T4<br>画質劣化</th><th class="num">段数 × 幅</th><th class="num">学習時間<br>(同じ計算機)</th><th class="num" id="ft-size-infer">写真1枚の<br>処理時間</th>
          </tr></thead>
          <tbody id="ft-size-rows"></tbody>
        </table>
      </div>
      <div class="callout" id="ft-size-note" style="margin:0; font-size:0.8rem;"></div>
    </div>
    <!-- FT:VIDEO -->
    <div class="figure-card" id="ft-arch">
      <div class="figure-head">
        <h3 class="figure-title">図解：モデルの構造と、学習させた層</h3>
        <span class="figure-caption">入口から出口へ、矢印の順に進む。数字は重みの個数</span>
      </div>
      <div class="story-btns" id="ft-arch-deck" style="margin:0 0 14px;">
        <span data-open-deck="nn" data-label="スライドで見る（17枚）"></span>
        <div style="display:flex; flex-direction:column; gap:4px;">
          <button type="button" class="dl-pack-btn bom-dl" data-enc-url="downloads/local_nn_structure_slides.pdf.enc?v=2" data-save-name="local_nn_structure_slides.pdf" style="cursor:pointer; font-family:inherit;">PDFを保存（0.5 MB）</button>
          <div class="dl-status" style="font-size:0.72rem; color:var(--ink-muted);"></div>
        </div>
      </div>
      <div class="callout" id="ft-arch-lead" style="margin:0 0 14px; font-size:0.84rem;"></div>
      {LEGEND.format(ARCH_KEYS + '<span><i class="sq none"></i>その部品が無い</span><span><b class="fa-diff">違い</b>ViT と違う所</span>')}
      <div id="ft-arch-models"></div>
      <h4 class="fa-h">ブロック1段の中身</h4>
      <div class="fa-flow" id="ft-arch-block"></div>
      <p class="fa-note" id="ft-arch-block-note"></p>
    </div>
    <div class="figure-card" id="ft-arch2">
      <div class="figure-head">
        <h3 class="figure-title">図解：学習の進め方と、学習する範囲の比較</h3>
      </div>
      {LEGEND.format(ARCH_KEYS + '<span><i class="sq temp"></i>学習中だけ使う</span><span><i class="sq frozen"></i>固定（動かさない）</span>')}
      <h4 class="fa-h" style="margin-top:4px;">全ての層をどうやって直したか</h4>
      <div class="fa-flow" id="ft-arch-train"></div>
      <p class="fa-note" id="ft-arch-train-note"></p>
      <h4 class="fa-h">学習する範囲を4通りで比べた（上が入口、下が出口）</h4>
      <div class="fa-ranges" id="ft-arch-ranges"></div>
      <p class="fa-note" id="ft-arch-ranges-note"></p>
      <div class="callout" id="ft-arch-basis" style="margin:14px 0 0; font-size:0.78rem;"></div>
    </div>
    <div class="figure-card" id="ft-train">
      <div class="figure-head">
        <h3 class="figure-title">学習設定の一覧</h3>
        <span class="figure-caption">学習率、最適化手法、早期停止、損失関数など</span>
      </div>
      <div class="callout" id="ft-train-lead" style="margin:0 0 14px; font-size:0.84rem;"></div>
      <div class="table-wrap">
        <table class="vlm-table">
          <thead><tr><th>項目</th><th>設定</th><th>補足</th></tr></thead>
          <tbody id="ft-train-rows"></tbody>
        </table>
      </div>
      <h4 class="fa-h">モデル別の設定と、重みの混合率の選択</h4>
      <div class="table-wrap">
        <table class="vlm-table">
          <thead><tr>
            <th>モデル</th><th class="num">学習率</th><th class="num">区画の<br>間引き</th><th class="num">損失<br>始め → 終わり</th>
            <th class="num">検証の正解率<br>混合率 0.5</th><th class="num">混合率<br>0.75</th><th class="num">混合率<br>1.0</th><th class="num">使った<br>混合率</th><th class="num">試験の<br>正解率</th><th class="num">学習時間<br>(CPU)</th>
          </tr></thead>
          <tbody id="ft-train-models"></tbody>
        </table>
      </div>
      <p class="fa-note" id="ft-train-models-note"></p>
      <div class="callout" id="ft-train-todo" style="margin:14px 0 0; font-size:0.8rem;"></div>
    </div>
    <div class="figure-card" id="ft-curves">
      <div class="figure-head">
        <h3 class="figure-title">学習曲線：損失と学習率の推移</h3>
        <span class="figure-caption">点や線に触れると、その回の値が出る</span>
      </div>
      <div id="ft-val">
        <h4 class="fa-h" style="margin-top:0;" id="ft-val-title"></h4>
        <div class="ft-legend"><span class="fc-key"><i class="tr"></i>学習損失（学習に使った写真）</span><span class="fc-key"><i class="va"></i>検証損失（使っていない写真）</span></div>
        <p class="fc-axis-note">縦：損失（小さい程良い。目盛りは共通）　横：更新の回数</p>
        <div class="fc-grid fc-half" id="ft-val-plots"></div>
        <p class="fa-note" id="ft-val-note"></p>
        <details class="fc-details">
          <summary>図と同じ数値を、表で見る</summary>
          <div class="table-wrap" style="margin-top:10px;"><table class="vlm-table" id="ft-val-table"></table></div>
        </details>
      </div>
      <h4 class="fa-h">学習率の推移（全モデル共通の形）</h4>
      <p class="fc-axis-note">縦：設定した学習率に対する割合　横：更新の回数</p>
      <div class="fc-wide" id="ft-sched"></div>
      <p class="fa-note" id="ft-sched-note"></p>
      <h4 class="fa-h">モデル別の学習曲線</h4>
      <p class="fc-axis-note">縦：損失（小さい程良い。目盛りは全て共通）　横：更新の回数　正解率は試験用の150製品で測った値</p>
      <div class="fc-grid" id="ft-loss"></div>
      <p class="fa-note" id="ft-loss-note"></p>
      <h4 class="fa-h">学習率を変えた時の学習曲線</h4>
      <div class="ft-legend"><span class="fc-key"><i class="l1"></i>学習率 0.00001</span><span class="fc-key"><i class="l2"></i>学習率 0.00003（基本）</span><span class="fc-key"><i class="l3"></i>学習率 0.0001</span></div>
      <div class="fc-grid" id="ft-loss-lr"></div>
      <p class="fa-note" id="ft-loss-lr-note"></p>
      <h4 class="fa-h">100問の比較で使った3モデルの組の学習曲線</h4>
      <div class="fc-grid" id="ft-loss-team"></div>
      <p class="fa-note" id="ft-loss-team-note"></p>
      <h4 class="fa-h">学習の長さと正解率</h4>
      <div class="table-wrap">
        <table class="vlm-table">
          <thead><tr><th>条件</th><th class="num">62回の学習</th><th class="num">125回の学習</th><th class="num">差</th></tr></thead>
          <tbody id="ft-length"></tbody>
        </table>
      </div>
      <p class="fa-note" id="ft-length-note"></p>
      <details class="fc-details">
        <summary>損失の数値を表で見る（10回毎の平均）</summary>
        <div class="table-wrap" style="margin-top:10px;"><table class="vlm-table" id="ft-loss-table"></table></div>
      </details>
    </div>
    <div class="figure-card">
      <div class="figure-head">
        <h3 class="figure-title">学習条件の比較：何が効いて、何が効かなかったか</h3>
        <span class="figure-caption">1条件だけを変え、残りは基準と同じにして比較。指標は上の図と同じ</span>
      </div>
      {LEGEND.format('<span><i class="after"></i>1位正解率</span><span><i class="ci"></i>95%区間</span><span><i class="ref"></i>基準の条件</span>')}
      <div class="ft-plot" id="ft-conds"></div>
      <div class="table-wrap" style="margin:14px 0 0;">
        <table class="vlm-table">
          <thead><tr><th>論点</th><th>結果</th><th>判定</th><th>分かった事</th></tr></thead>
          <tbody id="ft-cond-rows"></tbody>
        </table>
      </div>
    </div>
    <div class="figure-card">
      <div class="figure-head"><h3 class="figure-title">推奨構成と、微調整以外の手段との比較</h3></div>
      <div id="ft-final"></div>
    </div>
    <div class="figure-card" style="margin-bottom:0;">
      <div class="figure-head"><h3 class="figure-title">検証方法と、まだ言えない事</h3></div>
      <div id="ft-limits" style="font-size:0.82rem; line-height:1.75; color:var(--ink-secondary);"></div>
    </div>
  </div>
<!-- {E} -->
"""

# ---- 先頭の「総合比較」に出す分
# 題名の下の説明文は置かない。古い本文に残っていれば外す
HERO_LEAD = re.compile(r' *<p class="hero-lead">(?:(?!</p>).)*で算出しました。\s*</p>\n', re.S)
CARD = f"""    <!-- {S} --><article class="rec-card ov-ft-card" id="ov-ft-card"></article><!-- {E} -->
"""
FIGURE = f"""    <!-- {S} -->
    <div class="figure-card" id="ov-ft-figure">
      <div class="figure-head">
        <h3 class="figure-title">ローカルNN（手元で動く画像検索モデル）の検証結果</h3>
        <span class="figure-caption">型番を1位で当てた率。外部APIを使わず、自前の計算機だけで動く。点に触れると内訳が出る</span>
      </div>
      <div class="ov-ft-cols">
        <div>
          <h4>生成AIと同じ100問での比較</h4>
          {LEGEND.format('<span><i class="after"></i>ローカルNN・再学習後</span><span><i class="before"></i>ローカルNN・再学習前</span><span><i class="ai"></i>生成AI</span><span><i class="ci"></i>95%区間</span>')}
          <div class="ft-plot" id="ov-ft-legacy-plot"></div>
        </div>
        <div>
          <h4>モデル別：微調整の前と後（別の試験・582択）</h4>
          {LEGEND.format('<span><i class="before"></i>微調整前</span><span><i class="after"></i>微調整後</span>')}
          <div class="ft-plot" id="ov-ft-models"></div>
        </div>
      </div>
      <div class="callout" id="ov-ft-note" style="margin:14px 0 12px; font-size:0.8rem;"></div>
      <div class="ov-ft-btns">
        <button type="button" class="pdf-cta-btn" data-jump-tab="advanced" data-jump-sub="adv-ft">学習条件の比較と全ての表を開く（発展検証④）→</button>
        <button type="button" class="pdf-cta-btn" id="ov-ft-arch-btn" data-jump-tab="advanced" data-jump-sub="adv-ft">構造と学習した層の図解を開く →</button>
        <button type="button" class="pdf-cta-btn" id="ov-ft-train-btn" data-jump-tab="advanced" data-jump-sub="adv-ft">学習設定と学習曲線を開く →</button>
      </div>
    </div>
    <!-- {E} -->
"""
# 表の説明の、部品の選び方（前の文は patch_parts.py が探すのに使う）
PARTS_NOTE_OLD = "部品は候補5件から（小さい字は80部品全部から）。"
PARTS_NOTE = "部品は80部品全部から（小さい字の「候補5件」は、他の生成AIと同じ候補から選んだ時）。"
# 見出し等の言い換え（元の文, 新しい文）
BODY_SWAPS = [
    ("ガンプラ全10モデル ＆ スマホ・画面攻略検証", "ガンプラ全10モデル＋ローカルNN ＆ スマホ・画面攻略検証"),
    ("（全10モデル比較・型番＆部品識別）</h1>", "（全10モデル＋ローカルNN比較・型番＆部品識別）</h1>"),
    ("① 全10モデル比較・推奨構成", "① 全10モデル比較・ローカルNN・推奨構成"),
    ("全10モデル横断ベンチマーク一覧（", "全10モデル＋ローカルNN 横断ベンチマーク一覧（"),
    ("（各25問・全10モデル）</h3>", "（各25問・全10モデル＋ローカルNN）</h3>"),
    ("他の生成AIは 12/06 に、同じ問題で計測</span>", "他の生成AIは 12/06 に、同じ問題で計測。Opus 5.6 は2行とも推論の強さ「高」（通常の行は 12/26 に取り直し。費用と秒数は 12/23 の値）。12/06 の生成AIは「中」、Sonnet 5.6・Fable 5.2・Haiku 5.5 は強さの記録なし。成績は条件が2通り有る：ローカルNN と「同じ条件」の行は写真だけで選び、型番は100製品全部から、" + PARTS_NOTE + "他の生成AIの行は、型番は画像検索が絞った3〜10件、部品は同じ候補5件から、製品名や部品名も見て選ぶので、そのまま比べられない</span>"),
]
COUNT = " ＋ 12/25 ローカルNN {}種の微調整"  # 種類の数は、結果に入っているモデルの数から書く
JS_SWAPS = [
    ("図面BOM・開発者解説動画）\"", "図面BOM・開発者解説動画・ローカルNNの微調整）\""),
    ('setHtml("ov-matrix-tbody", baseRow + matrixRows);', 'setHtml("ov-matrix-tbody", baseRow + ftOverviewRow("matrix") + matrixRows);'),
    ('setHtml("ov-tier-tbody", baseTierRow + tierRows);', 'setHtml("ov-tier-tbody", baseTierRow + ftOverviewRow("tier") + tierRows);'),
]


def once(text: str, anchor: str, new: str, label: str) -> str:
    if text.count(anchor) != 1:
        sys.exit(f"差し込む場所が見付かりません（{label}：{text.count(anchor)}箇所）。何も変更していません。")
    return text.replace(anchor, new, 1)


def patch(report: dict, study: dict, video: dict | None = None) -> dict:
    body, css, js = report["body_html"], report["css"], report["js"]
    # 前回の分を外してから入れ直す（ボタンは名前を変えても外せる様に、行き先で探す）
    body = re.sub(rf" *<!-- {S} -->.*?<!-- {E} -->\n", "", body, flags=re.S)
    body = re.sub(r'\n *<button[^>]*data-(?:subtab|jump-sub)="adv-ft">[^<]*</button>', "", body)
    body = re.sub(rf'\n *<span data-open-deck="{VIDEO_ID}-video"[^>]*></span>', "", body)
    body = re.sub(r'\n *<span data-open-deck="nn"[^>]*></span>', "", body)
    for old, new in BODY_SWAPS:
        body = body.replace(new, old)
    for old, new in JS_SWAPS:
        js = js.replace(new, old)
    js = re.sub(COUNT.format(r"\d+"), "", js)
    css = re.sub(rf"\n/\* {S} \*/.*?/\* {E} \*/", "", css, flags=re.S)
    js = re.sub(rf"\n/\* {S} \*/.*?/\* {E} \*/", "", js, flags=re.S).replace("\n    renderFinetuneStudy();", "")

    tab = re.search(r'<button[^>]*data-subtab="adv-bom">.*?</button>', body, re.S)
    if not tab:
        sys.exit("「発展検証」の③のタブが見付かりません。何も変更していません。")
    body = body[: tab.end()] + BUTTON + body[tab.end():]
    body = once(body, "</div><!-- /#pane-advanced -->", PANE + "</div><!-- /#pane-advanced -->", "本文")
    body = once(body, VIDEO_MARK, VIDEO.format(length=video["length"]) if video else "", "動画")
    if video:
        dev = re.search(r'<span data-open-deck="dev-video"[^>]*></span>', body)
        if not dev:
            sys.exit("先頭の頁の、動画のボタンの列が見付かりません。何も変更していません。")
        body = body[: dev.end()] + VIDEO_QUICK.format(short=video["length"].replace("分", ":").replace("秒", "")) + body[dev.end():]
    jump = re.search(r'<button[^>]*data-jump-sub="adv-swap">.*?</button>', body, re.S)
    if jump:
        body = body[: jump.end()] + JUMP + body[jump.end():]

    story = re.search(r'<span data-open-deck="story" [^>]*></span>', body)
    if not story:
        sys.exit("先頭の頁の、スライドのボタンが見付かりません。何も変更していません。")
    body = body[: story.end()] + DECK_QUICK + body[story.end():]

    tiers, difficulty = '    <div class="rec-grid" id="ov-rec-grid"></div>', "    <!-- Gundam T1 / T2 / T3 / T4 Difficulty Breakdown"
    body = HERO_LEAD.sub("", body)
    study.get("overview", {}).pop("lead_html", None)
    body = once(body, tiers, CARD + tiers, "推奨構成の上")
    body = once(body, difficulty, FIGURE + difficulty, "難易度別の表の上")
    for old, new in BODY_SWAPS:
        body = once(body, old, new, old)
    for old, new in JS_SWAPS:
        js = once(js, old, new, old)
    measured = "＝ 計10モデル実測"
    js = once(js, f'{measured}"', f'{measured}{COUNT.format(len(study["models"]))}"', "実測したモデルの数")
    js = once(js, "    renderAdvancedStudies();", "    renderAdvancedStudies();\n    renderFinetuneStudy();", "描画の呼び出し")
    wrap = lambda name: f"\n/* {S} */\n{(TOOLS / name).read_text(encoding='utf-8')}/* {E} */"
    report.update(body_html=body, raw_index_html=HERO_LEAD.sub("", report["raw_index_html"]), css=css + wrap("finetune_addon.css"), js=js + wrap("finetune_addon.js"))
    report["data"]["finetune_study"] = study
    return report


def place_video(work: Path, source: str | None) -> dict | None:
    """動画、表紙、章の一覧を作業フォルダに置き、その1件を返す。source が無ければ、今入っている1件を返す。"""
    path = work / "front" / "data.json"
    front = json.loads(path.read_text(encoding="utf-8"))
    if source:
        entry = json.loads((Path(source) / "video.json").read_text(encoding="utf-8"))
        shutil.copyfile(Path(source) / entry["file"], work / "videos" / entry["file"])
        shutil.copyfile(Path(source) / Path(entry["poster"]).name, work / "images" / entry["poster"])
        others = [v for v in front["videos"] if v["id"] != VIDEO_ID]
        at = next((i + 1 for i, v in enumerate(others) if v["id"] == "dev"), len(others))
        front["videos"] = [*others[:at], entry, *others[at:]]
        path.write_text(json.dumps(front, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return next((v for v in front["videos"] if v["id"] == VIDEO_ID), None)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) not in (1, 2):
        sys.exit(__doc__)
    work = Path(args[0])
    build = [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path = work / "report" / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    study = json.loads(Path(args[1]).read_text(encoding="utf-8")) if len(args) == 2 else report["data"].get("finetune_study")
    if not study:
        sys.exit("レポートに微調整検証の結果が入っていません。finetune_study.json を指定して下さい。")
    source = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--video=")), None)
    report = patch(report, study, place_video(work, source))
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("微調整検証を差し込みました。")
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
