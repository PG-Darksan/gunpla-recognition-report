#!/usr/bin/env python3
"""総合比較の「追試モデル」の表を外し、全モデルを1つの表（型番の正解率の高い順）にまとめる。何度実行しても同じ結果になる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_one_table.py <作業フォルダ> [one_table.json] [--no-push]

one_table.json は公開リポジトリの外に置く。{"models": {モデルの key: 足す値}, "finding_html": 箇条書きの1項目, "row": ローカルNNの行に足す値,
"texts": 本文に入れるモデル名と計測日}を書く。2回目からは省ける。省くと、今入っている物を使う。結果の数値は、暗号化した data/ の中にだけ入る。
この後で patch_finetune.py を実行しても、まとめた表は変わらない。
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import patch_finetune as ft

TOOLS = Path(__file__).resolve().parent
MARK = "function overviewModels("

# 本文の言い換え（元の文, 新しい文）
BODY = [
    ("① 6モデル横断比較・ローカルNN・推奨構成", "① 全10モデル比較・ローカルNN・推奨構成"),
    ("全6モデル＋ローカルNN 横断ベンチマーク一覧（", "全10モデル＋ローカルNN 横断ベンチマーク一覧（"),
    ("（各25問・全6モデル＋ローカルNN）</h3>", "（各25問・全10モデル＋ローカルNN）</h3>"),
    ('<th class="num">型番 単体</th>\n              <th class="num">型番 条件付</th>\n              <th class="num">型番 別機体</th>',
     '<th class="num">型番 単体<br>(T1/T2/T3/T4)</th>\n              <th class="num">型番 条件付</th>\n              <th class="num">型番 別機体</th>'),
    ("費用は条件発動時のAPI定価換算（/1,000件）</span>",
     "費用は条件発動時のAPI定価換算（/1,000件）。並びは型番 単体の高い順、「—」は計測していない項目。{dated}</span>"),
    ('<strong>プラン容量（Swarm モデル固定ワーカー）</strong>で全6モデル（', "<strong>全10モデル</strong>（"),
    ("</code>）を同一ブラインド条件で計測。", "</code>・<code>{names}</code>）を、同じブラインド問題で計測。"),
    ("プラン容量（Swarm モデル固定）</span>", "プラン容量（Swarm モデル固定・{first}）</span>"),
    ("<strong>再計測規模:</strong> 6モデル ×（型番120＋部品100）＝ 1,320件", "<strong>計測規模:</strong> 10モデル ×（型番120問＋部品100問）"),
    ('<h3 class="figure-title">精度 vs 1,000件当たり公式API費用（パレート比較）</h3>',
     '<h3 class="figure-title">精度 vs 1,000件当たり公式API費用（パレート比較・「別機体」と部品「条件付」も計測した6モデル）</h3>'),
    ('<div id="ov-tier-chart-wrap" style="margin-bottom:14px;"></div>\n',
     '<div id="ov-tier-chart-wrap" style="margin-bottom:14px;"></div>\n      <p class="price-sub" id="ov-tier-note" style="margin:0 0 10px;"></p>\n'),
]
# 表を描く所の書き換え（元の文, 新しい文）
JS = [
    ("12/06 全6モデル (1,320件) ＋ 12/23 次世代Claude 5.6等4モデル追試 ＝ 計10モデル実測", "型番120問＋部品100問 × Gemini 4種・Claude 6種 ＝ 計10モデル実測"),
    ("  // 最高値は、12/23追試の4モデルも含めて選ぶ\n", "  // 最高値は、全10モデルから選ぶ\n"),
    ("%、12/23追試）。12/06の6モデルでは Gemini 4 Carbon と 4 Neon の ", "%）。Gemini では 4 Carbon と 4 Neon の "),
    ("Tier 3 · 全指標最高精度", "Tier 3 · Gemini で最高精度"),
    ("全6モデル中<strong>唯一単体で Step 7 超え", "Gemini 4種の中で<strong>唯一単体で Step 7 超え"),
    ('<span class="rec-badge top">最高精度枠</span>', '<span class="rec-badge top">Gemini最高精度</span>'),
    ("</strong>${modelRoleBadge(r.key)}\n", "</strong>${r.badge_html || modelRoleBadge(r.key)}\n"),
    ("<strong>Gemini 4 世代の圧倒的な精度と未知検知</strong>", "<strong>Gemini 4 世代の精度と未知検知</strong>"),
    ('  setHtml("ov-key-findings", `\n', '  setHtml("ov-key-findings", `${(DATA.vlm_dec23_addendum || {}).finding_html || ""}\n'),
    ("：全6モデルで全件置換より「", "：全10モデルで、全件置換より「"),
    ("のみVLM転送」または「別機体変更のみ採用」が精度・API費用", "のみVLM転送」の方が、型番の精度・API費用"),
    ("の両面で優位。</li>", "の両面で優位。「別機体変更のみ採用」も、計測した6モデル全てで全件置換を上回る。</li>"),
    ("  const matrixRows = mRows.map((mr) => {\n    const pr = pMap[mr.key];\n",
     "  const tierSub = (t) => (t ? `<div class=\"price-sub\">${[t.T1_pose, t.T2_closeup, t.T3_wild_bg, t.T4_hard_deg].map((v) => Number(v).toFixed(0)).join(\"/\")}</div>` : \"\");\n"
     "  const matrixRows = overviewModels(mRows, pMap).map(({ mr, pr }) => {\n"),
    ('mr.key === "gemini-4-carbon-medium";\n    const isBad = mr.always.top1 < 70;', 'mr.key === "gemini-4-carbon-medium" || mr.highlight;\n    const isBad = mr.always.top1 < 70;'),
    ('全件: ${fmtYen(mr.api_cost.always_jpy_1k)} / ${pr ? fmtYen(pr.api_cost.always_jpy_1k) : "—"}</div>`;',
     '全件: ${fmtYen(mr.api_cost.always_jpy_1k)} / ${pr && pr.api_cost.always_jpy_1k != null ? fmtYen(pr.api_cost.always_jpy_1k) : "—"}</div>`;'),
    ('${mr.always.top1.toFixed(1)}%</span></td>\n        <td class="num"><strong>${mr.cond_margin.top1.toFixed(1)}%</strong></td>\n        <td class="num"><strong>${mr.suit_switch.top1.toFixed(1)}%</strong></td>',
     '${mr.always.top1.toFixed(1)}%</span>${tierSub(mr.always.tiers)}</td>\n        <td class="num"><strong>${mr.cond_margin.top1.toFixed(1)}%</strong></td>\n        <td class="num">${mr.suit_switch ? `<strong>${mr.suit_switch.top1.toFixed(1)}%</strong>` : "—"}</td>'),
    ('<td class="num">${pr ? `<strong>${pr.cond_margin.top1.toFixed(1)}%</strong>` : "—"}</td>\n        <td class="num">${pr ? `<strong>${pr.open_set',
     '<td class="num">${pr && pr.cond_margin ? `<strong>${pr.cond_margin.top1.toFixed(1)}%</strong>` : "—"}</td>\n        <td class="num">${pr ? `<strong>${pr.open_set'),
    ('fmtYen(pr.api_cost.cond_jpy_1k) : "—"}</strong>${promoSub}</td>', 'fmtYen(pr.api_cost.cond_jpy_1k) : "—"}</strong>${promoSub}<div class="price-sub">${mr.measured_sec_per_query.toFixed(1)}秒/問</div></td>'),
    ("    const tierRows = mRows.map((mr) => {\n      const pk = getTierPack(mr, mode);",
     "    const single = mode === \"always\";  // 12/23 に測った4モデルは、VLM単体の難易度別だけが有る\n"
     "    setText(\"ov-tier-note\", single ? \"\" : \"他の4モデルの難易度別は「VLM単体」だけを計測。右上の「VLM単体」を押すと、全10モデルが並ぶ。\");\n"
     "    const tierModels = single ? overviewModels(mRows, pMap).map((x) => x.mr) : mRows;\n"
     "    const tierRows = tierModels.map((mr) => {\n      const pk = getTierPack(mr, mode);"),
    ('<td class="num">${(pk.hard ?? 0).toFixed(1)}%</td>\n          <td class="num">+${pk.fix ?? 0} / −${pk.brk ?? 0}</td>',
     '<td class="num">${pk.hard == null ? "—" : `${pk.hard.toFixed(1)}%`}</td>\n          <td class="num">${pk.fix == null ? "—" : `+${pk.fix} / −${pk.brk ?? 0}`}</td>'),
    ('].map((s) => s.tiers ? s : (mMap[s.key]', '].map((s) => (star && (s.key || "").startsWith("claude") ? { label: star.chart_label, color: s.color, tiers: star.always.tiers } : s)).map((s) => s.tiers ? s : (mMap[s.key]'),
    ("      const seriesDefs = [\n        { label: \"Step 7 (埋込)\"", "      const star = mode === \"always\" ? overviewModels(mRows, pMap).map((x) => x.mr).find((m) => m.chart_label) : null;\n      const seriesDefs = [\n        { label: \"Step 7 (埋込)\""),
    ("    renderDec23Addendum();\n", ""),
]
HELPERS = """// 総合比較の表に並べる全モデル。12/23 に測った分も同じ形に揃え、型番 単体の高い順（同点は条件付の高い順）に並べる
function overviewModels(mRows, pMap) {
  const added = ((DATA.vlm_dec23_addendum && DATA.vlm_dec23_addendum.models) || []).map((m) => ({
    mr: {
      badge_html: m.badge_html, highlight: m.highlight, chart_label: m.chart_label,
      key: m.key, vendor: m.vendor, display_name: m.display_name, api_model_id: m.key, swarm_model_id: m.key,
      always: { top1: m.model_always, tiers: { T1_pose: m.model_t1, T2_closeup: m.model_t2, T3_wild_bg: m.model_t3, T4_hard_deg: m.model_t4 }, hard_group_top1: null, fixes: m.fix ?? null, breaks: m.brk ?? null },
      cond_margin: { top1: m.model_cond }, suit_switch: null,
      open_set: { auroc: m.model_auc, direct_unk_rejected: m.model_unk },
      api_cost: { cond_jpy_1k: m.cond_jpy_model, always_jpy_1k: m.all_jpy_model }, measured_sec_per_query: m.sec_model,
    },
    pr: {
      always: { top1: m.parts_always }, cond_margin: null, open_set: { auroc: m.parts_auc, direct_unk_rejected: m.parts_unk },
      api_cost: { cond_jpy_1k: m.cond_jpy_parts, always_jpy_1k: null },
    },
  }));
  return [...mRows.map((mr) => ({ mr, pr: pMap[mr.key] })), ...added]
    .sort((a, b) => b.mr.always.top1 - a.mr.always.top1 || b.mr.cond_margin.top1 - a.mr.cond_margin.top1);
}

function baselineTiers() {
  const t = DATA.ablation[DATA.ablation.length - 1].tiers;
  return `<div class="price-sub">${["T1_pose", "T2_closeup", "T3_wild_bg", "T4_hard_deg"].map((k) => t[k].top1.toFixed(0)).join("/")}</div>`;
}

"""


def one(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        sys.exit(f"書き換える場所が1つに決まりません（{text.count(old)}箇所）：{old[:70]}\n何も変更していません。")
    return text.replace(old, new, 1)


def patch(report: dict, extra: dict | None) -> dict:
    add, study = report["data"]["vlm_dec23_addendum"], report["data"]["finetune_study"]
    if extra:
        for m in add["models"]:
            m.update(extra["models"].get(m["key"], {}))
        add["finding_html"] = extra["finding_html"]
        study["overview"]["row"].update(extra["row"])
    # 図と表に付いた「12/23追試」の札も外す（計測した日は、まとめた表の説明に書いた）
    report["data"]["finetune_study"] = json.loads(json.dumps(study, ensure_ascii=False).replace("・12/23追試", ""))
    body, js, raw = report["body_html"], report["js"], report["raw_index_html"]
    if MARK not in js:
        if not extra:
            sys.exit("初めて実行する時は one_table.json が要ります。何も変更していません。")
        body, n = re.subn(r"\n *\n *<!-- Dec-23 Latest VLM Addendum.*?(?=\n *<!-- FT:START -->\n *<div class=\"figure-card\" id=\"ov-ft-figure\">)", "\n", body, flags=re.S)
        if n != 1:
            sys.exit("追試の表が見付かりません。何も変更していません。")
        for old, new in BODY:
            new = new.format(**extra["texts"]) if "{" in new else new
            body = one(body, old, new)
            # ダウンロード用の頁は、ローカルNNを足す前の文のまま。有る文だけ同じ様に言い換える
            plain = lambda t: re.sub(r"[＋・]ローカルNN ?", "", t)
            raw = raw.replace(plain(old), plain(new))
        js, n = re.subn(r"function renderDec23Addendum\(\) \{.*?\n\}\n\n", "", js, flags=re.S)
        if n != 1:
            sys.exit("追試の表を描く関数が見付かりません。何も変更していません。")
        for old, new in JS:
            js = one(js, old, new)
        js, n = re.subn(r"(部品 P-Step 5（候補上限\d+%）</div></td>\n      <td class=\"num\"><strong>[\d.]+%</strong>)", r"\1${baselineTiers()}", js)
        if n != 1:
            sys.exit("基準の行が見付かりません。何も変更していません。")
        js = one(js, "function renderOverview() {\n", HELPERS + "function renderOverview() {\n")
    report.update(body_html=body, js=js, raw_index_html=raw)
    return report


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) not in (1, 2):
        sys.exit(__doc__)
    work, build = Path(args[0]), [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path = work / "report" / "report.json"
    report = patch(json.loads(path.read_text(encoding="utf-8")), json.loads(Path(args[1]).read_text(encoding="utf-8")) if len(args) == 2 else None)
    report = ft.patch(report, report["data"]["finetune_study"], ft.place_video(work, None))
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("表を1つにまとめました。")
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
