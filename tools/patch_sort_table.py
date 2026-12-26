#!/usr/bin/env python3
"""総合比較の表を、見出しを押して並べ替えられる様にし、表の下の箇条書きを外す。何度実行しても同じ結果になる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_sort_table.py <作業フォルダ> [--no-push]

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
