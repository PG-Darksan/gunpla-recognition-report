"""版の記録が無い生成AI（「Gemini Flash / Pro」、及び AI 名の記録が無い H11）の結果を外す。patch_drop_models.py から呼ぶ。

外した後の他製品横断の画面は、画像検索（埋め込み）だけの結果を表示する。
"""
import re

LEFT = re.compile(
    r"Gemini (?:Flash|Pro)\b|gemini[-_](?:flash|pro)\b|gemini[-_](?:flash|pro)[-_]|Flash ?[/・] ?Pro|Pro ?/ ?Flash|旧 ?9[01]\.\d|[MP]-Opt ?6|"
    r"vlm_(?:flash|pro)_hit|vlm_rows|\bold_vlm|\bnew_vlm|\bH11|ドメイン特化VLM|H1〜H13|13仮説|Gemini 2階層|旧 Gemini|legacy_vlm|vlm_verdict_html")

NEEDLESS = {"vlm_benchmark", "vlm_comparison", "vlm_verdict_html", "gemini_flash_adaptive", "gemini_pro_adaptive", "vlm_flash_hit",
            "vlm_pro_hit", "opt6_vlm_rows", "opt6_raw", "mopt6_vlm_rows", "mopt6_raw", "vlm_rows", "legacy_vlm_deprecation_note",
            "old_vlm", "old_vlm_sub", "new_vlm", "new_vlm_sub", "new_vlm_num"}

SWAPS = [
    # 総合比較
    (r"モデル番号が未記録だった旧 Gemini 検証を廃止し、(<strong>プラン容量.*?</strong>で全6モデル.*?を同一ブラインド条件で)完全再計測。", r"\1計測。"),
    (r"\*\*モデル番号が未記録だった旧 Gemini 検証を廃止し、(プラン容量[^*]*?)完全再計測（", r"**\1計測（"),
    (r"(何故|なぜ)「僅差だけ再検証」で精度が伸び、かつ旧実験（91\.0% / 91\.2%）と数値が異なって見えたのか？", r"\1「僅差だけ再検証」で精度が伸びるのか？"),
    (r" *<li><strong>旧91\.[02]%（(?:型番|部品)）との条件差</strong>[^\n]*\n", ""),
    (r" *<li><strong>旧 Gemini 実測の廃止</strong>[^\n]*\n", ""),
    (r"モデルバージョン監査・旧データ取扱", "モデルバージョン監査"),
    # 他製品横断の説明
    (r"Same Scale as Gunpla · Plan-Quota Gemini Blind Eval", "Same Scale as Gunpla"),
    (r"実写データセットを新規構築し、<strong>Gemini プラン容量（Pro / Flash 2階層）</strong>による完全ブラインド評価を実測しました。", "実写データセットを新規構築し、画像検索（埋め込み）だけの精度を実測しました。"),
    (r"＝ 660問 × Gemini 2階層（計 1,320件ブラインド実測）", "＝ 660問"),
    (r'<div class="kpi-label">型番 Step 7×Gemini Pro</div>(.*?)条件付き／グループ保護', r'<div class="kpi-label">型番 候補再現率（他3製品平均）</div>\1正解が候補に入る割合'),
    (r'<div class="kpi-label">部品 P-Step 5×Gemini Pro</div>(.*?)条件付きハイブリッド', r'<div class="kpi-label">部品 候補再現率（他3製品平均）</div>\1正解が候補に入る割合'),
    (r"（Step 0→7 無調整転用）＋ Gemini プラン容量（Flash / Pro）完全ブラインド実測", "（Step 0→7 無調整転用）・画像検索だけの結果"),
    (r' *<th class="num">Gemini (?:Flash|Pro)<br>\(条件 / 単体\)</th>\n', ""),
    (r"未知AUROC<br>\((?:Step7|P-Step5) → Pro\)", "未知<br>AUROC"),
    (r"（Step 0 → 埋込最適 → Gemini Flash / Pro ・ 難易度別比較）", "（Step 0 → 埋込最適・難易度別比較）"),
    (r"無調整転用＋Gemini プラン容量 Pro/Flash ブラインド実測）", "無調整転用。画像検索だけの結果）"),
    # スマホ・ディスプレイの仮説検証。H11 は使った生成AIの名前が記録に無い
    (r"全13仮説（H1〜H13）", "全12仮説（H1〜H10・H12・H13）"), (r"13仮説", "12仮説"),
    (r"（一方 VLM は候補にさえ入れば <strong>98\.3%〜98\.4%</strong> 正答）", ""),
    (r"・ドメイン特化VLM再評価（H11）", ""),
    (r"Track 2（実マルチビュー拡充：H10）＆ Track 3（ドメイン特化VLM盲検再評価：H11）総括", "Track 2（実マルチビュー拡充：H10）総括"),
    (r' *<th class="num">(?:旧VLM<br>\(汎用6候補\)|新ドメインVLM<br>\(特化8候補 H11\))</th>\n', ""),
    (r"＋VLMカメラ配列チェックリストを併用", "を併用"),
    (r" *<li><strong>VLM特化</strong>：[^\n]*\n", ""),
    (r" → Track 3 ドメイン特化Top-8 VLM <strong>[\d.]+%</strong>", ""),
    (r"1視点のみ（手元単写真）＋ 特化Top-8 VLM", "1視点のみ（手元単写真）"),
    (r"（1視点のまま47%、ブランド併用で", "（ブランド併用で"),
    (r"・ブランド50%、VLM T1 80%・T3 \+36pt救済）", "・ブランド50%）"),
    (r"＋iFixit実裏面＋鏡像並置VLMで旧80%→90\.0%（P-T2 100%・display_glass 90%）", "＋iFixit実裏面（検索27.5→72.5%）"),
    (r"検索20→55%・VLM65%へ突破、全体旧81\.2%→88\.8%（cables_audio 100%・boards/power 95%）", "が検索20→55%へ突破（全体38.8→75.0%）"),
]

COLS = r'      <td class="num">\$\{r\.%sCond != null \?[^\n]*\n'
JS_SWAPS = [
    # 横断比較の表とグラフ
    (r"  const gpMRows = DATA\.multimodel_vlm.*?(?=  const pb = DATA\.parts_benchmark)", ""),
    (r"  const getVlm = \(rows, key\)[^\n]*\n", ""),
    (r"  const mProVals = domOrder\.map.*?\n  \}\);\n", "  const mRecVals = domOrder.map((d) => cd.domains[d].model_id.candidate_recall);\n"),
    (r"  const pProVals = domOrder\.map.*?\n  \}\);\n", "  const pRecVals = domOrder.map((d) => cd.domains[d].parts_id.candidate_recall);\n"),
    (r'  setText\("cd-kpi-([mp])-vlm", [^\n]*\n[^\n]*\n',
     r'  setText("cd-kpi-\1-vlm", `${avg(\1RecVals).toFixed(1)}%`);' "\n"
     r'  setText("cd-kpi-\1-vlm-sub", `範囲 ${Math.min(...\1RecVals).toFixed(1)}–${Math.max(...\1RecVals).toFixed(1)}%（正解が候補に入る割合）`);' "\n"),
    (r"      (?:flash|pro)(?:Cond|Always|Sub|Auc): [^\n]*\n", ""),
    (r'    const (?:fl|pr) = getVlm\([^\n]*\n', ""),
    (COLS % "flash", ""), (COLS % "pro", ""),
    (r'\$\{r\.vecAuc\.toFixed\(3\)\} → <strong>\$\{r\.proAuc[^\n]*?</strong></td>', "<strong>${r.vecAuc.toFixed(3)}</strong></td>"),
    (r'        \{ label: "Gemini (?:Flash|Pro) \(条件\)"[^\n]*\n', ""),
    (r"      <li><strong>部品識別 P-Step 5＋Gemini Pro は全4製品[^\n]*\n",
     '      <li><strong>部品識別も P-Step 0 → P-Step 5 で全製品が改善</strong>：${pGains.map((g) => `${esc(g.name)}部品 <strong>${g.p0.toFixed(1)}%→${g.p5.toFixed(1)}%（+${g.d.toFixed(1)}pt）</strong>`).join(" / ")}。</li>\n'),
    (r"      <li><strong>スマホ・ディスプレイ型番の真のボトルネック[^\n]*\n",
     '      <li><strong>スマホ・ディスプレイ型番のボトルネックは「1段目候補再現率」</strong>：正解が候補に入る割合は、スマホ <strong>${cd.domains.smartphone?.model_id.candidate_recall.toFixed(0)}%</strong>・ディスプレイ <strong>${cd.domains.display?.model_id.candidate_recall.toFixed(0)}%</strong> に留まり、ガンプラ（96%）やマキタ（${cd.domains.makita?.model_id.candidate_recall.toFixed(0)}%）との差が大きい。<strong>カタログ撮影の統一（正面＋背面カメラ/スタンド＋側面）</strong>と候補数の拡大が改善の要点となる。</li>\n'),
    (r"      <li><strong>未知製品検知（Open-Set AUROC）の劇的救済[^\n]*\n",
     '      <li><strong>未知製品の検知は、画像検索だけでは不十分</strong>：型番の AUROC は ${domOrder.map((d) => `${esc(cd.domains[d].domain_jp)} <strong>${cd.domains[d].model_id.open_set.auroc.toFixed(3)}</strong>`).join(" / ")}（0.5 が当てずっぽうと同じ水準）。</li>\n'),
    # 製品別の画面
    (r"  const mPro = \(dm\.vlm_rows.*?  const pBest = [^\n]*\n", ""),
    (r'<div class="kpi-label">型番 Step 7 × Gemini Pro</div>[^\n]*', '<div class="kpi-label">型番 候補再現率</div><div class="kpi-value">${dm.candidate_recall.toFixed(1)}%</div><div class="kpi-sub">未知 AUROC ${dm.open_set.auroc.toFixed(3)}</div></div>'),
    (r'<div class="kpi-label">部品 P-Step 5 × Gemini Pro</div>[^\n]*', '<div class="kpi-label">部品 候補再現率</div><div class="kpi-value">${dp.candidate_recall.toFixed(1)}%</div><div class="kpi-sub">未知 AUROC ${dp.open_set.auroc.toFixed(3)}</div></div>'),
    (r'    <div class="figure-card">\n      <div class="figure-head">\n        <h3 class="figure-title">型番識別：Gemini プラン容量ブラインド評価.*?(?=    <div class="figure-card">\n      <div class="figure-head">\n        <h3 class="figure-title">部品識別（80部品)', ""),
    (r'\n    <div class="figure-card" style="margin-bottom:0;">\n      <div class="figure-head">\n        <h3 class="figure-title">部品識別：Gemini プラン容量ブラインド評価.*?  drawDomModelVlm\(\);\n\}', "`;\n}"),
    # スマホ・ディスプレイの仮説検証
    (r'          <td class="num">\$\{esc\(r\.old_vlm\)\}[^\n]*\n[^\n]*new_vlm[^\n]*\n', ""),
    (r' \|\| e\.id\.startsWith\("H11_"\)', ""), (r'e\.id\.startsWith\("H11_"\) \? "#0f766e" : ', ""),
    (r" \+ Track 2 MV \+ Track 3 VLM\)", " + Track 2 MV)"), (r"Track 2 Real Multi-View & Track 3 Domain-Specialized VLM Comparison Table", "Track 2 Real Multi-View Comparison Table"),
]


def drop(value):
    """要らない鍵と、H11 の行を外す。"""
    if isinstance(value, dict):
        return {k: drop(v) for k, v in value.items() if k not in NEEDLESS}
    if isinstance(value, list):
        return [drop(v) for v in value if v != "H11_domain_vlm" and not (isinstance(v, dict) and (v.get("code") == "H11" or v.get("id") == "H11_domain_vlm"))]
    return value


def patch_data(data: dict) -> dict:
    data = drop(data)
    data.get("cross_domain", {}).pop("execution_basis", None)
    return data
