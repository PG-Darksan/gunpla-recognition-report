#!/usr/bin/env python3
"""Build the unified Gunpla Technical Verification Report on top of the split-chunk data/ architecture:
1. Pulls the current split bundle via tools/build_site.py (preserving all 4 seekable videos including
   the 11-min developer deep-dive video, all BOM PDFs/PPTXs, and the existing encryption key).
2. Patches report/report.json idempotently (or directly from a clean pulled copy) to:
   - Compact the Tab 1 hero into a single-row Quick Access bar (story video/slides, dev video, BOM1/2, SD Lab, Advanced)
   - Integrate the Dec-23 VLM addendum (Claude Opus 5.6 / Sonnet 5.6 / Fable 5.2 / Haiku 5.5) into Tab 1
   - Add Tab 4 Subtab 2: Smartphone & Display Accuracy Optimization 13-Hypothesis Lab (H1-H13 + Track 2 MV + Track 3 VLM)
   - Add Tab 5: Advanced Studies (① 32-Car Part-Diff, ② Structured RAG Catalog, ③ Developer Video + Drawing-to-BOM + Finished-Kit Catalog)
     restyled 100% in the Gunpla Technical Report warm light paper design system.
3. Copies curated SD Lab visual rescue thumbnails into images/assets/sd_lab/.
4. Pushes the updated split chunks back into data/ via tools/build_site.py push.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPORT_REPO = Path("/home/antigravity/PG-Darksan/gunpla-recognition-report")
TOOLS_DIR = REPORT_REPO / "tools"
SCRATCH_ROOT = Path(
    "/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/"
    "7cc14fc4-9610-4e3c-8bd1-0e2fbf03740e/scratch"
)
WORK_DIR = SCRATCH_ROOT / "site_work"
SD_LAB_JSON = SCRATCH_ROOT / "exp_sd/results/sd_lab_report_payload.json"
SD_LAB_ASSETS = SCRATCH_ROOT / "exp_sd/results/web_assets"


def build_dec23_addendum_data() -> dict:
    return {
        "date": "2026-12-23",
        "models": [
            {
                "key": "claude-opus-5-6",
                "vendor": "Anthropic",
                "display_name": "Claude Opus 5.6",
                "note": "同シート再計測・候補内 97.9% (94/96)・並び替え一致率 99%",
                "model_always": 94.0,
                "model_cond": 95.0,
                "model_t1": 100.0,
                "model_t2": 100.0,
                "model_t3": 100.0,
                "model_t4": 76.0,
                "model_auc": 0.990,
                "model_unk": 20,
                "parts_always": 87.5,
                "parts_auc": 0.949,
                "parts_unk": 20,
                "all_jpy_model": 1725,
                "cond_jpy_model": 690,
                "cond_jpy_parts": 625,
                "sec_model": 1.54,
            },
            {
                "key": "claude-fable-5-2",
                "vendor": "Anthropic",
                "display_name": "Claude Fable 5.2",
                "note": "候補内 90.6% (型番) / 97.2% (部品)・並び替え再現 87.0%→87.0%",
                "model_always": 87.0,
                "model_cond": 91.0,
                "model_t1": 96.0,
                "model_t2": 100.0,
                "model_t3": 92.0,
                "model_t4": 60.0,
                "model_auc": 0.968,
                "model_unk": 17,
                "parts_always": 87.5,
                "parts_auc": 0.921,
                "parts_unk": 16,
                "all_jpy_model": 11208,
                "cond_jpy_model": 4483,
                "cond_jpy_parts": 5542,
                "sec_model": 16.41,
            },
            {
                "key": "claude-sonnet-5-6",
                "vendor": "Anthropic",
                "display_name": "Claude Sonnet 5.6",
                "note": "最速 1.22s/問・型番条件付 89.0% / 部品 86.2%・低価格主力候補",
                "model_always": 86.0,
                "model_cond": 89.0,
                "model_t1": 96.0,
                "model_t2": 100.0,
                "model_t3": 80.0,
                "model_t4": 68.0,
                "model_auc": 0.989,
                "model_unk": 17,
                "parts_always": 86.2,
                "parts_auc": 0.936,
                "parts_unk": 18,
                "all_jpy_model": 896,
                "cond_jpy_model": 358,
                "cond_jpy_parts": 296,
                "sec_model": 1.22,
            },
            {
                "key": "claude-haiku-5-5",
                "vendor": "Anthropic",
                "display_name": "Claude Haiku 5.5",
                "note": "最安 ¥29/1k だが単体63%で埋込を下回る（実用下限未満）",
                "model_always": 63.0,
                "model_cond": 76.0,
                "model_t1": 60.0,
                "model_t2": 80.0,
                "model_t3": 60.0,
                "model_t4": 52.0,
                "model_auc": 0.726,
                "model_unk": 7,
                "parts_always": 76.2,
                "parts_auc": 0.817,
                "parts_unk": 12,
                "all_jpy_model": 72,
                "cond_jpy_model": 29,
                "cond_jpy_parts": 25,
                "sec_model": 2.59,
            },
        ],
    }


def patch_body_html(body_html: str) -> str:
    idx_vlinks = body_html.find('<div class="video-links">')
    idx_bom = body_html.find("<!-- Drawing-to-BOM videos + slides -->")
    idx_hmeta = body_html.find('<div class="hero-meta">', idx_bom)
    assert idx_vlinks != -1 and idx_bom != -1 and idx_hmeta != -1, "Could not locate hero video/BOM blocks"

    story_block = body_html[body_html.find("<!-- Flow video + story slides -->") : idx_bom].strip()
    bom_block = body_html[idx_bom:idx_hmeta].strip()

    quick_bar = """    <div class="hero-quick-bar">
      <span class="hero-quick-label">Quick Access</span>
      <span data-open-deck="story-video" data-label="▶ 概要動画 (3:55)"></span>
      <span data-open-deck="dev-video" data-label="▶ 開発者解説 (10:59)"></span>
      <span data-open-deck="story" data-label="スライド (17枚)"></span>
      <span data-open-deck="bom1-video" data-label="▶ 図面BOM①"></span>
      <span data-open-deck="bom2-video" data-label="▶ 図面BOM②"></span>
      <button type="button" class="hero-quick-link emerald" data-jump-tab="cross" data-jump-sub="cd-sd-lab">★ スマホ・画面 13仮説検証 →</button>
      <button type="button" class="hero-quick-link" data-jump-tab="advanced" data-jump-sub="adv-swap">発展検証（差分・RAG）→</button>
    </div>
"""
    body_html = body_html[:idx_vlinks] + quick_bar + body_html[idx_hmeta:]

    body_html = body_html.replace(
        "2026-12-06 再計測版 · 全9モデルID厳密特定",
        "2026-12-24 統合版 · ガンプラ全13モデル ＆ スマホ・画面攻略検証",
    )
    body_html = body_html.replace(
        "Verified Exact-Model Benchmark · 2026-12-06 Re-Measurement",
        "Gunpla Visual Identification Technical Report · Unified Edition (2026-12-24)",
    )
    body_html = body_html.replace(
        "<h1>全9モデル厳密精度検証 ＆ 公式API呼び出し費用比較</h1>",
        "<h1>ガンプラ画像特定 精度検証レポート（全13モデル比較・型番＆部品識別）</h1>",
    )

    old_tab_cross = """        <button type="button" class="mode-tab-btn" role="tab" aria-selected="false" data-report-tab="cross" id="tab-btn-cross">
          <span>他製品横断検証</span>
          <span class="mode-tab-meta">マキタ・スマホ・画面</span>
        </button>"""
    new_tabs_tail = """        <button type="button" class="mode-tab-btn" role="tab" aria-selected="false" data-report-tab="cross" id="tab-btn-cross">
          <span>他製品横断・スマホ＆画面攻略</span>
          <span class="mode-tab-meta">マキタ・スマホ・画面</span>
        </button>
        <button type="button" class="mode-tab-btn" role="tab" aria-selected="false" data-report-tab="advanced" id="tab-btn-advanced">
          <span>発展検証</span>
          <span class="mode-tab-meta">差分・RAG・図面BOM</span>
        </button>"""
    assert old_tab_cross in body_html, "Could not find tab-btn-cross"
    body_html = body_html.replace(old_tab_cross, new_tabs_tail, 1)
    body_html = body_html.replace('<span class="mode-tab-meta">9モデル</span>', '<span class="mode-tab-meta">13モデル</span>', 1)

    old_cd_subtabs = """    <div class="subtab-bar hidden" id="subtab-bar-cross" role="tablist" aria-label="他製品横断検証サブタブ" style="display:none;">
      <button type="button" class="subtab-btn active" role="tab" data-subtab-group="cross" data-subtab="cd-summary">① 4製品横断比較（ガンプラ vs 他3製品）</button>
      <button type="button" class="subtab-btn" role="tab" data-subtab-group="cross" data-subtab="cd-makita">② マキタ電動工具（100＋80）</button>
      <button type="button" class="subtab-btn" role="tab" data-subtab-group="cross" data-subtab="cd-smartphone">③ スマートフォン（100＋80）</button>
      <button type="button" class="subtab-btn" role="tab" data-subtab-group="cross" data-subtab="cd-display">④ ディスプレイ（100＋80）</button>
      <button type="button" class="subtab-btn" role="tab" data-subtab-group="cross" data-subtab="cd-explorer">⑤ 他製品データ一覧（型番300＋部品240）</button>
    </div>"""
    new_cd_and_adv_subtabs = """    <div class="subtab-bar hidden" id="subtab-bar-cross" role="tablist" aria-label="他製品横断検証サブタブ" style="display:none;">
      <button type="button" class="subtab-btn active" role="tab" data-subtab-group="cross" data-subtab="cd-summary">① 4製品横断比較</button>
      <button type="button" class="subtab-btn" role="tab" data-subtab-group="cross" data-subtab="cd-sd-lab">② ★スマホ・画面 精度改善仮説検証</button>
      <button type="button" class="subtab-btn" role="tab" data-subtab-group="cross" data-subtab="cd-makita">③ マキタ電動工具</button>
      <button type="button" class="subtab-btn" role="tab" data-subtab-group="cross" data-subtab="cd-smartphone">④ スマートフォン</button>
      <button type="button" class="subtab-btn" role="tab" data-subtab-group="cross" data-subtab="cd-display">⑤ ディスプレイ</button>
      <button type="button" class="subtab-btn" role="tab" data-subtab-group="cross" data-subtab="cd-explorer">⑥ 他製品データ一覧</button>
    </div>
    <div class="subtab-bar hidden" id="subtab-bar-advanced" role="tablist" aria-label="発展検証サブタブ" style="display:none;">
      <button type="button" class="subtab-btn active" role="tab" data-subtab-group="advanced" data-subtab="adv-swap">① 一部パーツ差分検知（32台CG）</button>
      <button type="button" class="subtab-btn" role="tab" data-subtab-group="advanced" data-subtab="adv-rag">② 構造化RAGカタログ設計</button>
      <button type="button" class="subtab-btn" role="tab" data-subtab-group="advanced" data-subtab="adv-bom">③ 図面BOM・開発者動画・完成品カタログ</button>
    </div>"""
    assert old_cd_subtabs in body_html, "Could not find subtab-bar-cross"
    body_html = body_html.replace(old_cd_subtabs, new_cd_and_adv_subtabs, 1)

    dec23_card = """
    <!-- Dec-23 Latest VLM Addendum (Claude Opus 5.6 / Sonnet 5.6 / Fable 5.2 / Haiku 5.5) -->
    <div class="figure-card" style="border-color:#93c5fd;">
      <div class="figure-head">
        <h3 class="figure-title">【2026-12-23 追試】次世代 Claude 5.6 / Fable 5.2 追加計測（同一ガンプラブラインドシート）</h3>
        <span class="figure-caption">Opus 5.6 がガンプラ型番 <strong>94.0%（条件付 95.0%・T1〜T3 100%・候補内 97.9%）</strong> へ最高記録を更新</span>
      </div>
      <div class="table-wrap" style="margin-bottom:10px;">
        <table class="vlm-table">
          <thead>
            <tr>
              <th>追試モデル（2026-12-23 実測）</th>
              <th class="num">型番 単体</th>
              <th class="num">型番 条件付</th>
              <th class="num">T1 / T2 / T3 / T4</th>
              <th class="num">型番 未知AUC<br>(棄却/20)</th>
              <th class="num">部品 単体</th>
              <th class="num">部品 未知AUC<br>(棄却/20)</th>
              <th class="num">条件付費用/1k<br>(型番 / 部品)</th>
            </tr>
          </thead>
          <tbody id="ov-addendum-tbody"></tbody>
        </table>
      </div>
      <div class="callout good" style="margin:0; font-size:0.8rem;">
        <strong>12/23 追試の要点：</strong>
        <code>Claude Opus 5.6</code> は Step 7 候補（上限96%）に対し <strong>94.0%（候補内97.9%・修正9/破壊1・並び替え再現99/100一致・1.54s/問）</strong>、部品 <strong>87.5%（候補内97.2%・未知20/20全棄却）</strong> を達成。コスト・速度重視の <code>Claude Sonnet 5.6</code>（1.22s/問・型番条件付89.0%・部品86.2%・¥358/1k）と並び、Gemini 4 Neon / Carbon と双璧をなす最新推奨構成となりました（下表の既存9モデルは12/06同日同環境計測として分離維持）。
      </div>
    </div>
"""
    anchor_tier = "<!-- Gundam T1 / T2 / T3 / T4 Difficulty Breakdown"
    assert anchor_tier in body_html, "Could not find Gundam T1-T4 anchor"
    body_html = body_html.replace(anchor_tier, dec23_card + "\n    " + anchor_tier, 1)

    old_low_story = re.search(r"<!-- Story slides -->\s*<div class=\"story-card story-card-low\">.*?</div>\s*</div>\s*</div>", body_html, re.S)
    if old_low_story:
        body_html = body_html[: old_low_story.start()] + story_block + body_html[old_low_story.end() :]

    sd_lab_html = """
  <!-- CD SUBTAB 2: SMARTPHONE & DISPLAY ACCURACY OPTIMIZATION HYPOTHESIS LAB -->
  <div id="subpane-cd-sd-lab" class="subtab-pane hidden" data-subpane-group="cross">
    <div class="callout" style="margin-bottom:14px;">
      <strong>検証テーマ：なぜスマホ（41%）とディスプレイ（47%）は精度が出なかったのか？ — 全13仮説（H1〜H13）の徹底実証</strong><br>
      既存ベンチマークでは「ガンプラと同じ手法（白背景前提クロップ・4回転・Lab色度）」を無調整で当てたため、スマホ・ディスプレイで候補再現率が 60〜64% 止まりでした（一方 VLM は候補にさえ入れば <strong>98.3%〜98.4%</strong> 正答）。本検証では全360問の失敗画像を解剖し、<strong>前処理（H1〜H3）・表裏対称性＆シルエット（H4〜H5）・6種異種バックボーン＆Trimmed密パッチ（H6）・局所幾何＆OCR（H7）・平均減算＆Hubness解消（H8）・3分割マルチクロップ（H13）・多信号融合（H9）・実データ多視点拡充（H10）・ドメイン特化VLM再評価（H11）・ブランド/カテゴリ併用（H12）</strong>の全13仮説を同一ゼロリーク条件で実測しました。
    </div>

    <div class="kpi-strip" id="sdlab-kpi-strip"></div>

    <div class="figure-card">
      <div class="figure-head">
        <h3 class="figure-title">全13仮説（H1〜H13）実測結果 ＆ 採否マトリクス（スマホ・ディスプレイ × 型番・部品）</h3>
        <span class="figure-caption">すべて実画像360問（＋PRAD.de実400枚・iFixit実表裏173枚）での実測値に基づく厳密判定</span>
      </div>
      <div class="table-wrap" style="margin-bottom:0;">
        <table class="vlm-table">
          <thead>
            <tr>
              <th>仮説ID</th>
              <th>仮説内容・狙い</th>
              <th class="num">スマホ型番</th>
              <th class="num">画面型番</th>
              <th class="num">スマホ部品</th>
              <th class="num">画面部品</th>
              <th>判定</th>
              <th>実測から得た技術知見（なぜ効いた／なぜ効かなかったか）</th>
            </tr>
          </thead>
          <tbody id="sdlab-hyp-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="figure-card">
      <div class="figure-head">
        <h3 class="figure-title">タスク別 全仮説アブレーション詳細（Top-1 / Top-5 / Top-8 / MRR / Hubness / McNemar検定）</h3>
        <div class="tab-bar" style="margin:0;">
          <button type="button" class="tab-btn active" data-sdlab-task="smartphone_model">スマホ型番 (100)</button>
          <button type="button" class="tab-btn" data-sdlab-task="display_model">ディスプレイ型番 (100)</button>
          <button type="button" class="tab-btn" data-sdlab-task="smartphone_parts">スマホ部品 (80)</button>
          <button type="button" class="tab-btn" data-sdlab-task="display_parts">ディスプレイ部品 (80)</button>
        </div>
      </div>
      <div id="sdlab-task-chart" style="margin-bottom:14px;"></div>
      <div class="table-wrap" style="margin-bottom:10px;">
        <table class="vlm-table">
          <thead>
            <tr>
              <th>実験ID</th>
              <th>構成・仮説条件</th>
              <th class="num">Top-1</th>
              <th class="num">Top-5</th>
              <th class="num">Top-8</th>
              <th class="num">MRR</th>
              <th class="num" id="sdlab-th-dyn">T1 / T2 / T3 / T4</th>
              <th class="num">最大Hub<br>誤集中</th>
              <th class="num">改善/破壊<br>(McNemar p)</th>
            </tr>
          </thead>
          <tbody id="sdlab-task-tbody"></tbody>
        </table>
      </div>
      <div class="callout" id="sdlab-task-note" style="margin:0; font-size:0.8rem;"></div>
    </div>

    <div class="figure-card">
      <div class="figure-head">
        <h3 class="figure-title">Track 2（実マルチビュー拡充：H10）＆ Track 3（ドメイン特化VLM盲検再評価：H11）総括</h3>
        <span class="figure-caption">全追加視点はクエリ画像との D4 相関 &ge; 0.80 を完全排除した厳格ゼロリーク実測</span>
      </div>
      <div class="table-wrap" style="margin-bottom:0;">
        <table class="vlm-table">
          <thead>
            <tr>
              <th>対象タスク / カタログ条件</th>
              <th class="num">旧1視点基準<br>(SigLIP2)</th>
              <th class="num">改善1視点<br>(H1-H9)</th>
              <th class="num">実マルチビュー<br>(H10)</th>
              <th class="num">旧VLM<br>(汎用6候補)</th>
              <th class="num">新ドメインVLM<br>(特化8候補 H11)</th>
              <th>最大の突破要因</th>
            </tr>
          </thead>
          <tbody id="sdlab-mv-vlm-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="figure-card">
      <div class="figure-head">
        <h3 class="figure-title">仮説による救済実例ギャラリー（旧手法で圏外 → 新パイプラインで Top-1 / 上位へ救済）</h3>
        <span class="figure-caption">実際のカタログ・クエリ原画・改善前処理（AI前景分離・スタンドROI・シルエット構造）の比較</span>
      </div>
      <div class="sd-rescue-grid" id="sdlab-rescue-gallery"></div>
    </div>

    <div class="figure-card" style="margin-bottom:0;">
      <div class="figure-head">
        <h3 class="figure-title">検証から確立した「スマホ・ディスプレイ高精度特定」本番設計ガイドライン</h3>
        <span class="figure-caption">ガンプラ設計との決定的な違い（何を残し、何を捨て、何を足すべきか）</span>
      </div>
      <div class="sd-guide-grid">
        <div class="sd-guide-card">
          <h4>1. スマートフォン型番：平均減算＋マルチクロップ＋CNN融合＋背面撮影規範</h4>
          <ul>
            <li><strong>重要な罠</strong>：<code>rembg</code> 単独は横長レビュー写真の「化粧箱」を誤抽出し悪化（24→22%）、色遮断も筐体色情報を失い悪化（14%）。</li>
            <li><strong>検索アルゴリズム</strong>：<strong>3分割マルチクロップ（H13：Top-8 +10pt）</strong>＋<strong>CNN系 ConvNeXt-Base</strong>＋<strong>ドメイン平均減算＆CSLS/S-Norm</strong>＋Trimmed密パッチが中核。</li>
            <li><strong>撮影・UI運用</strong>：画面側ではなく<strong>背面（カメラアイランド正面）</strong>の標準登録＋<strong>ブランド1タップ選択（Top-8 79%）</strong>＋VLMカメラ配列チェックリストを併用。</li>
          </ul>
        </div>
        <div class="sd-guide-card emerald">
          <h4>2. ディスプレイ型番：細脚保護＋原スタンドROI＋実多視点必須</h4>
          <ul>
            <li><strong>重要な罠</strong>：暗い背景のモニターに <code>rembg</code> を単独適用すると<strong>細い金属スタンド脚まで消滅</strong>し悪化（18→14%）。必ず<strong>原画像＋原スタンド下部ROI</strong>を非破壊で保持。</li>
            <li><strong>カタログ設計</strong>：真っ黒な正面1枚では同型モニターが判別不能。<strong>PRAD.de 実4〜5視点（正面＋背面＋側面＋スタンド脚）</strong>登録だけで検索Top-1が <strong>18%→37%（ブランド併用50%・Top-8 87%）</strong>へ倍増。</li>
            <li><strong>VLM特化</strong>：黒い画面表示を無視し「スタンド脚形状・支柱穴・下部ベゼルロゴ・背面VESA意匠」を比較させる特化シートが極めて有効。</li>
          </ul>
        </div>
        <div class="sd-guide-card amber">
          <h4>3. スマホ・ディスプレイ部品：非破壊BBox＋D4鏡像＋シルエット＋両面登録</h4>
          <ul>
            <li><strong>物理法則の活用</strong>：画面・パネル部品はカタログが表面（黒ガラス）、現場写真が裏面（銅箔・フレキ）になりやすく、<code>rembg</code> は極細フレキを削るため非破壊の白背景BBoxクロップが必須。</li>
            <li><strong>アルゴリズム突破</strong>：<strong>8方向二面体群 D4（4回転×左右鏡像反転）</strong>＋<strong>シルエット＆距離変換構造</strong>＋<strong>DINOv2 Trimmed密パッチD4</strong>＋<strong>平均減算Dual-Softmax</strong>で1視点でも旧3モデルを超過（55% / 65%）。</li>
            <li><strong>カタログ標準</strong>：iFixit実検証の通り<strong>「表面＋裏面」の両面登録</strong>を必須ルール化すれば、VLM無しの検索単体で <strong>72.5%〜75.0%（両面対象部品75〜80%・Top-8 96.2%）</strong>へ到達。</li>
          </ul>
        </div>
      </div>
    </div>
  </div>
"""
    anchor_makita = "  <!-- CD SUBTAB 2: MAKITA -->"
    assert anchor_makita in body_html, "Could not find CD SUBTAB 2 anchor"
    body_html = body_html.replace(anchor_makita, sd_lab_html + "\n" + anchor_makita, 1)

    tab5_html = f"""
<!-- ========================================================================= -->
<!-- TAB 5: ADVANCED STUDIES (一部パーツ差分検知・構造化RAG・図面BOM・開発者解説動画) -->
<!-- ========================================================================= -->
<div id="pane-advanced" class="report-pane hidden" role="tabpanel" aria-labelledby="tab-btn-advanced">
  <section class="hero compact-hero">
    <div class="hero-kicker">Extended Verification &amp; System Architecture Studies · Unified Design</div>
    <h1>関連・発展検証：一部パーツ差分検知・構造化RAGカタログ・図面BOM・開発者解説</h1>
    <p class="hero-lead">
      ガンプラ型番・部品識別のコア検証から派生した発展研究を、同一のデザイン体系に整理して収録しています。① <strong>装着部品の一部差し替え検知（CG車32台）</strong>、② <strong>「位置×部品」分離型の構造化RAGカタログスキーマ</strong>、③ <strong>開発者向けAI仕組み詳細動画（10分59秒・14チャプター）・設計図面からの部品表自動生成（プラモデル編 / 産業用ロボット編）・完成品写真からの部品カタログ自動構築</strong> を確認出来ます。
    </p>
  </section>

  <!-- ADV SUBTAB 1: 32-CAR PART DIFF DETECTION -->
  <div id="subpane-adv-swap" class="subtab-pane" data-subpane-group="advanced">
    <div class="kpi-strip">
      <div class="kpi-card cobalt"><div class="kpi-label">高画質 1080px 正答率（Opus 5.6）</div><div class="kpi-value">25 / 25台</div><div class="kpi-sub">視認可能な全25台で場所・品番とも100%的中</div></div>
      <div class="kpi-card emerald"><div class="kpi-label">純正車両の誤報ゼロ</div><div class="kpi-value">6 / 6台</div><div class="kpi-sub">全部純正を「違いあり」と誤判定した例は0件</div></div>
      <div class="kpi-card amber"><div class="kpi-label">粗画質 480px の劣化影響</div><div class="kpi-value">16 / 25台</div><div class="kpi-sub">特に「色だけ違う部品」が 8/8 → 3/8台 へ低下</div></div>
      <div class="kpi-card"><div class="kpi-label">死角（スポーク陰）の限界</div><div class="kpi-value">1台 視認不可</div><div class="kpi-sub">写っていない部品は検知不可 → 撮影ガイドが必要</div></div>
    </div>

    <div class="figure-card">
      <div class="figure-head">
        <h3 class="figure-title">一部パーツ差分検知：差分種別・画質別 正解率（CGコンセプトカー32台検証）</h3>
        <span class="figure-caption">※ CG3Dモデルによる先行検証（実車写真では汚れ・反射により低下が見込まれる）</span>
      </div>
      <div class="table-wrap" style="margin-bottom:10px;">
        <table class="vlm-table">
          <thead>
            <tr>
              <th>変更カテゴリ / 変更例</th>
              <th class="num">台数</th>
              <th class="num">高画質（1080px）</th>
              <th class="num">粗画質（480px）</th>
            </tr>
          </thead>
          <tbody id="adv-swap-bars"></tbody>
        </table>
      </div>
      <div class="callout" style="margin:0; font-size:0.8rem;">
        <strong>モデル別比較（全31台＝視認可能25＋純正6）：</strong>
        Claude Opus 5.6 <strong>25/25台（純正6/6）</strong> ／ Claude Sonnet 5.6 <strong>20/25台（純正6/6）</strong> ／ Opus 5.6 カタログ無し（純正写真のみ比較）<strong>場所検知 24/25台</strong>（ただし品番特定にはカタログ必須） ／ Claude Haiku 5.5 <strong>1/25台</strong>。
      </div>
    </div>

    <div class="figure-card" style="margin-bottom:0;">
      <div class="figure-head">
        <h3 class="figure-title">全32台インタラクティブ検証ビューワー（赤枠＝正解変更箇所・AIには非提示）</h3>
        <div class="tab-bar" style="margin:0;">
          <button type="button" class="tab-btn active" data-adv-res="clear">高画質 (1080px)</button>
          <button type="button" class="tab-btn" data-adv-res="rough">粗画質 (480px)</button>
        </div>
      </div>
      <div class="adv-chip-bar" id="adv-car-filters"></div>
      <div class="adv-thumbs" id="adv-car-thumbs"></div>
      <div class="adv-shots-2" id="adv-car-shots"></div>
      <div class="adv-ans-grid" id="adv-car-ans"></div>
    </div>
  </div>

  <!-- ADV SUBTAB 2: STRUCTURED RAG CATALOG -->
  <div id="subpane-adv-rag" class="subtab-pane hidden" data-subpane-group="advanced">
    <div class="figure-card">
      <div class="figure-head">
        <h3 class="figure-title">構造化RAG用カタログ設計：「取り付け位置（Slot）」と「部品（Part）」の分離スキーマ</h3>
        <span class="figure-caption">丸ピンまたはプルダウンで位置を選択すると、純正定義・適合別部品・6テーブル実レコード・JSONが連動表示</span>
      </div>
      <div class="adv-rag-cols">
        <div>
          <div class="adv-pin-map" id="adv-rag-map"></div>
          <div style="margin-top:8px;">
            <label for="adv-rag-select" style="font-size:0.76rem; font-weight:600; color:var(--ink-muted); display:block; margin-bottom:4px;">取り付け位置（Slot）を選択：</label>
            <select id="adv-rag-select" style="width:100%; padding:8px 10px; border:1px solid var(--border-strong); border-radius:6px; font-family:inherit; font-size:0.84rem; background:var(--surface);"></select>
          </div>
        </div>
        <div id="adv-rag-slotcard"></div>
      </div>
      <div id="adv-rag-tables"></div>
    </div>

    <div class="figure-card">
      <div class="figure-head">
        <h3 class="figure-title">従来フラット型データ vs 構造化RAGカタログ（6テーブル構成）の違い</h3>
      </div>
      <div class="table-wrap" style="margin-bottom:0;">
        <table class="vlm-table">
          <thead>
            <tr><th>比較軸</th><th>従来のフラット構成</th><th>構造化RAG構成（推奨）</th></tr>
          </thead>
          <tbody id="adv-rag-diff"></tbody>
        </table>
      </div>
    </div>

    <div class="figure-card" style="margin-bottom:0;">
      <div class="figure-head">
        <h3 class="figure-title">実装用データ定義（選択位置 JSON ＆ SQL スキーマ）</h3>
        <button type="button" class="hero-quick-link" id="adv-rag-copy">選択位置のJSONをコピー</button>
      </div>
      <pre class="adv-code-box" id="adv-rag-json"></pre>
      <pre class="adv-code-box" id="adv-rag-sql"></pre>
    </div>
  </div>

  <!-- ADV SUBTAB 3: DEVELOPER VIDEO + DRAWING-TO-BOM + FINISHED-KIT CATALOG -->
  <div id="subpane-adv-bom" class="subtab-pane hidden" data-subpane-group="advanced">
    <div class="figure-card" style="border-color:#93c5fd;">
      <div class="figure-head">
        <h3 class="figure-title">開発者向け詳細動画：AIの仕組み・SigLIP 2・検索コード・生成AI連携（10分59秒・14チャプター）</h3>
        <span class="figure-caption">SigLIP と CLIP の違い、検索パイプライン実装、生成AI振り分け閾値、パーツ差分検知、構造化カタログ構築順まで解説</span>
      </div>
      <div data-video="dev"></div>
    </div>

    {bom_block}

    <div class="figure-card" style="margin-top:16px; margin-bottom:0;">
      <div class="figure-head">
        <h3 class="figure-title">【2026-12-23 追加検証】ガンプラ完成品写真から部品カタログを自動構築出来るか（4製品・80部品）</h3>
        <span class="figure-caption">公式パーツリストが無い製品を想定し、完成品写真（3枚 / 14枚）から AI に部品表を自動生成させ実用照合テスト</span>
      </div>
      <div class="table-wrap" style="margin-bottom:10px;">
        <table class="vlm-table">
          <thead>
            <tr>
              <th>カタログ生成条件</th>
              <th>入力データ</th>
              <th class="num">独立掲載 (80部品)</th>
              <th class="num">まとめて掲載</th>
              <th class="num">欠落</th>
              <th class="num">生成項目数</th>
              <th class="num">実用照合テスト<br>(既知80 / 未知20)</th>
            </tr>
          </thead>
          <tbody>
            <tr><td><strong>条件 A</strong>（Opus 5.6）</td><td>製品名テキストのみ</td><td class="num">54 (67.5%)</td><td class="num">5</td><td class="num">21</td><td class="num">334</td><td class="num">43/80 (53.8%) · 未知16/20</td></tr>
            <tr><td><strong>条件 B</strong>（Opus 5.6）</td><td>完成品写真 3枚</td><td class="num">66 (82.5%)</td><td class="num">6</td><td class="num">8</td><td class="num">325</td><td class="num">—</td></tr>
            <tr><td><strong>条件 C</strong>（Opus 5.6）</td><td>完成品写真 14枚</td><td class="num"><strong>76 (95.0%)</strong></td><td class="num">3</td><td class="num">1</td><td class="num">359</td><td class="num">—</td></tr>
            <tr class="highlight-row"><td><strong>条件 D</strong>（Opus 5.6）</td><td>完成品写真 14枚＋製品名</td><td class="num"><strong>73 (91.3%)</strong></td><td class="num">5</td><td class="num">2</td><td class="num">377</td><td class="num"><strong>61/80 (76.3%)</strong> · 未知16/20</td></tr>
            <tr><td><strong>条件 S</strong>（Sonnet 5.6）</td><td>完成品写真 14枚＋製品名</td><td class="num">64 (80.0%)</td><td class="num">13</td><td class="num">3</td><td class="num">290</td><td class="num">—</td></tr>
            <tr style="background:var(--surface-alt);"><td><strong>基準</strong>（公式カタログ）</td><td>公式実写ランナー部品表</td><td class="num">80 (100%)</td><td class="num">0</td><td class="num">0</td><td class="num">442</td><td class="num"><strong>70/80 (87.5%)</strong> · 未知20/20</td></tr>
          </tbody>
        </table>
      </div>
      <div class="callout" style="margin:0; font-size:0.8rem;">
        <strong>知見：</strong>完成品写真14枚からでも外装・武装を中心に <strong>91〜95%</strong> の部品項目を自動抽出出来、実用照合でも <strong>76.3%</strong>（公式カタログ 87.5% に迫る水準）へ到達。一方、外から見えない内部フレーム部品（9/20正解 vs 公式15/20）が主な差分であり、分解写真・図面の併用が鍵となります。
      </div>
    </div>
  </div>
</div><!-- /#pane-advanced -->
"""
    anchor_main_end = "\n</main>"
    assert anchor_main_end in body_html, "Could not find </main>"
    body_html = body_html.replace(anchor_main_end, tab5_html + anchor_main_end, 1)

    return body_html


def patch_js(js: str, addons_js: str) -> str:
    js = js.replace('  cross: "cd-summary",\n};', '  cross: "cd-summary",\n  advanced: "adv-swap",\n};', 1)
    js = js.replace('["overview", "model", "parts", "cross"]', '["overview", "model", "parts", "cross", "advanced"]')
    js = js.replace(
        'overview: "全9モデル × 220問（型番120＋部品100）＝ 1,980件ブラインド実測",',
        'overview: "12/06 全9モデル (1,980件) ＋ 12/23 次世代Claude 5.6等4モデル追試 ＝ 計13モデル実測",',
        1,
    )
    js = js.replace(
        'cross: "他3製品（マキタ・スマホ・画面）× 同規模（型番120＋部品100）× Geminiプラン容量実測",',
        'cross: "他3製品（マキタ・スマホ・画面）横断検証 ＋ スマホ・ディスプレイ精度改善 13仮説実証",\n    advanced: "関連・発展検証（CG車32台パーツ差分検知・構造化RAGカタログ・図面BOM・開発者解説動画）",',
        1,
    )
    jump_hook = """  document.querySelectorAll("[data-jump-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchReportTab(btn.dataset.jumpTab, btn.dataset.jumpSub || null, true));
  });"""
    js = js.replace('  const brand = $("brand-home");', jump_hook + '\n\n  const brand = $("brand-home");', 1)
    js = js.replace(
        "    renderPdfExtractionBenchmark();\n    updateScrollProgress();",
        "    renderPdfExtractionBenchmark();\n    renderDec23Addendum();\n    renderSmartphoneDisplayLab();\n    renderAdvancedStudies();\n    updateScrollProgress();",
        1,
    )
    return js + "\n\n" + addons_js


def main():
    if not os.environ.get("REPORT_PASSWORD", "").strip():
        sys.exit("REPORT_PASSWORD environment variable is required")

    # 1. Pull fresh clean copy from current data/ (preserves all 4 videos, encryption key, and front data!)
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    subprocess.run([sys.executable, str(TOOLS_DIR / "build_site.py"), "pull", str(WORK_DIR)], check=True)

    front_data = json.loads((WORK_DIR / "front/data.json").read_text(encoding="utf-8"))
    report_path = WORK_DIR / "report/report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    # Safety: ensure we aren't double-patching an already patched report
    if "pane-advanced" in report["body_html"]:
        sys.exit("report.json appears already patched; pull from pristine origin/main commit first.")

    # 2. Inject data payloads into report["data"]
    report["data"]["advanced_studies"] = front_data
    report["data"]["vlm_dec23_addendum"] = build_dec23_addendum_data()
    if SD_LAB_JSON.exists():
        report["data"]["sd_optimization_lab"] = json.loads(SD_LAB_JSON.read_text(encoding="utf-8"))
        print("Loaded sd_optimization_lab JSON payload.")
    else:
        sys.exit(f"Missing {SD_LAB_JSON}")

    # 3. Copy SD Lab visual rescue thumbnails into WORK_DIR/images/assets/sd_lab/
    dst_sd = WORK_DIR / "images/assets/sd_lab"
    if dst_sd.exists():
        shutil.rmtree(dst_sd)
    dst_sd.mkdir(parents=True, exist_ok=True)
    added = 0
    for p in sorted(SD_LAB_ASSETS.rglob("*")):
        if p.is_file():
            rel = p.relative_to(SD_LAB_ASSETS)
            out_f = dst_sd / rel
            out_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out_f)
            added += 1
    print(f"Copied {added} sd_lab rescue thumbnails into split image pack.")

    # 4. Patch report HTML, CSS, JS, title
    addons_css = (TOOLS_DIR / "unified_addons.css").read_text(encoding="utf-8")
    addons_js = (TOOLS_DIR / "unified_addons.js").read_text(encoding="utf-8")
    report["title"] = "ガンプラ画像特定 技術検証レポート（全13モデル比較・他製品＆スマホ・画面攻略）"
    report["body_html"] = patch_body_html(report["body_html"])
    report["css"] = report["css"] + "\n\n" + addons_css
    report["js"] = patch_js(report["js"], addons_js)

    report_path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # 5. Push updated split bundle back into data/ (reusing existing key and untouched video chunks!)
    subprocess.run([sys.executable, str(TOOLS_DIR / "build_site.py"), "push", str(WORK_DIR)], check=True)
    print("SUCCESS: Unified split-chunk site built cleanly!")


if __name__ == "__main__":
    main()
