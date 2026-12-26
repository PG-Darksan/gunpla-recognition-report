#!/usr/bin/env python3
"""総合比較の表を、見出しを押して並べ替えられる様にし、使わない列（条件付・別機体）と表の下の箇条書きを外す。何度実行しても同じ結果になる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_sort_table.py <作業フォルダ> [--no-push]

費用は、全件を生成AIに見せた時の金額を出す。ローカルNNの行は finetune_addon.js が書くので、patch_finetune.py を先に実行する（その時に外れる比較の動画は、patch_compare_video.py で戻す）。
動きは sort_addon.js、見た目は sort_addon.css に書く。直した後にもう一度実行すれば差し替わる。
"""
import json
import re
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
S, E = "SORT:START", "SORT:END"
CALL = "\n  setupMatrixSort();"
ROWS = re.compile(r'\n  setHtml\("ov-matrix-tbody", [^\n]*\);')
LIST = re.compile(r'\n *<ul class="compact-bullets" id="ov-key-findings"></ul>')
FINDINGS = re.compile(r'\n  // Key findings[^\n]*\n  setHtml\("ov-key-findings", `.*?\n  `\);\n', re.S)
CAPTION = ("並びは型番 単体の高い順、", "見出しを押すと、その項目で並べ替わる（初めは型番 単体の高い順）。")

# 使わない列を外し、費用を全件の金額にする（元の文, 新しい文）
HEADS = [
    ('              <th class="num">型番 条件付</th>\n              <th class="num">型番 別機体</th>\n              <th class="num">型番 AUC<br>(棄却/20)</th>\n              <th class="num">部品 単体</th>\n              <th class="num">部品 条件付</th>\n',
     '              <th class="num">型番 AUC<br>(棄却/20)</th>\n              <th class="num">部品 単体</th>\n'),
    ('<th class="num">条件付API費用/1k<br>(型番 / 部品)</th>', '<th class="num">API費用/1k<br>(型番 / 部品)</th>'),
    ("費用は条件発動時のAPI定価換算（/1,000件）。", "費用は全件を生成AIに見せた時のAPI定価換算（/1,000件）。"),
]
CELLS = [
    ('${baselineTiers()}</td>\n      <td class="num">—</td>\n      <td class="num">—</td>\n', "${baselineTiers()}</td>\n"),
    ('<td class="num"><strong>80.0%</strong></td>\n      <td class="num">—</td>\n      <td class="num">0.855', '<td class="num"><strong>80.0%</strong></td>\n      <td class="num">0.855'),
    ('        <td class="num"><strong>${mr.cond_margin.top1.toFixed(1)}%</strong></td>\n        <td class="num">${mr.suit_switch ? `<strong>${mr.suit_switch.top1.toFixed(1)}%</strong>` : "—"}</td>\n', ""),
    ('        <td class="num">${pr && pr.cond_margin ? `<strong>${pr.cond_margin.top1.toFixed(1)}%</strong>` : "—"}</td>\n        <td class="num">${pr ? `<strong>${pr.open_set',
     '        <td class="num">${pr ? `<strong>${pr.open_set'),
    ("""    const promoSub = mr.api_cost.cond_jpy_1k_2027
      ? `<div class="price-sub" style="color:var(--amber);">2027/1〜: ${fmtYen(mr.api_cost.cond_jpy_1k_2027)} / ${pr ? fmtYen(pr.api_cost.cond_jpy_1k_2027) : "—"}</div>`
      : `<div class="price-sub">全件: ${fmtYen(mr.api_cost.always_jpy_1k)} / ${pr && pr.api_cost.always_jpy_1k != null ? fmtYen(pr.api_cost.always_jpy_1k) : "—"}</div>`;
""", """    const promoSub = mr.api_cost.always_jpy_1k_2027
      ? `<div class="price-sub" style="color:var(--amber);">2027/1〜: ${fmtYen(mr.api_cost.always_jpy_1k_2027)} / ${pr ? fmtYen(pr.api_cost.always_jpy_1k_2027) : "—"}</div>`
      : "";
    // 部品の全件の金額が無いモデルは、迷った33問だけ（80問中）を見せた時の金額から逆算する
    const partsYen = !pr ? "—" : pr.api_cost.always_jpy_1k != null ? fmtYen(pr.api_cost.always_jpy_1k) : `約${fmtYen(pr.api_cost.cond_jpy_1k * 80 / 33)}`;
"""),
    ('<strong>${fmtYen(mr.api_cost.cond_jpy_1k)} / ${pr ? fmtYen(pr.api_cost.cond_jpy_1k) : "—"}</strong>${promoSub}<div class="price-sub">${mr.measured',
     '<strong>${fmtYen(mr.api_cost.always_jpy_1k)} / ${partsYen}</strong>${promoSub}<div class="price-sub">${mr.measured'),
]


def swap(text: str, pairs: list) -> str:
    """どれも1箇所ずつ書き換える。全て書き換え済みなら、そのまま返す。"""
    if text.count(pairs[0][0]) == 0:
        return text
    for old, new in pairs:
        if text.count(old) != 1:
            sys.exit(f"書き換える場所が1つに決まりません（{text.count(old)}箇所）：{old[:80]}\n何も変更していません。")
        text = text.replace(old, new)
    return text


def patch(report: dict) -> dict:
    block = re.compile(rf"\n/\* {S} \*/.*?/\* {E} \*/", re.S)
    js, css = block.sub("", report["js"]).replace(CALL, ""), block.sub("", report["css"])
    if len(ROWS.findall(js)) != 1:
        sys.exit("総合比較の表を描く所が見付かりません。何も変更していません。")
    js = ROWS.sub(lambda m: m[0] + CALL, FINDINGS.sub("\n", js))
    if "ov-key-findings" in js:
        sys.exit("箇条書きを描く所を外せませんでした。何も変更していません。")
    for name in ("body_html", "raw_index_html"):
        report[name] = LIST.sub("", report[name]).replace(*CAPTION)
        report[name] = swap(report[name], HEADS)
    js = swap(js, CELLS)
    report["data"]["vlm_dec23_addendum"].pop("finding_html", None)
    wrap = lambda name: f"\n/* {S} */\n{(TOOLS / name).read_text(encoding='utf-8')}/* {E} */"
    report.update(js=js + wrap("sort_addon.js"), css=css + wrap("sort_addon.css"))
    return report


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    work, build = Path(args[0]), [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path = work / "report" / "report.json"
    report = patch(json.loads(path.read_text(encoding="utf-8")))
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("総合比較の表を、並べ替えられる様にしました。")
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
