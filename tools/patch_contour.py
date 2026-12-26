#!/usr/bin/env python3
"""輪郭強調した写真で、公開モデル5つの組を解いた検証（tools/finetune/open/contour_match.py）を、
「型番識別」の「輪郭強調＋周辺背景保持」の表の直ぐ下に載せる。何度実行しても1つだけになる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_contour.py <作業フォルダ> [contour5.json] [--no-push]

contour5.json を省くと、レポートに今入っている結果をそのまま使う（表示だけを直す時）。
作業フォルダは公開リポジトリの外に作る。結果の数値と文は contour5.json にだけ書き、このリポジトリに平文では残さない。
"""
import json
import re
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
S, E = "CONTOUR5:START", "CONTOUR5:END"


def table(x):
    side = lambda i: "" if not i else ' class="num"'
    row = lambda r: f'<tr{" class=highlight-row" if r[0].startswith("<strong>") else ""}>' + "".join(f"<td{side(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>"
    return (f'<h4 class="c5-h">{x["title"]}</h4>\n      <div class="table-wrap"><table class="vlm-table c5-table"><thead><tr>' + "".join(f"<th{side(i)}>{h}</th>" for i, h in enumerate(x["head"]))
            + "</tr></thead><tbody>" + "".join(map(row, x["rows"])) + "</tbody></table></div>")


def card(d):
    pics = "".join(f'<figure><img data-enc-src="{p["img"]}" alt="{p["name"]}" loading="lazy"><figcaption>{p["name"]}</figcaption></figure>' for p in d["pictures"])
    return f"""
    <!-- {S} -->
    <div class="figure-card" id="contour5-card" style="margin:16px 0 0;">
      <div class="figure-head"><h3 class="figure-title">{d["title"]}</h3><span class="figure-caption">{d["caption"]}</span></div>
      <div class="callout" style="margin-bottom:14px;">{d["lead"]}</div>
      <div class="c5-pics">{pics}</div>
      {"".join(table(x) for x in d["tables"])}
      <ul class="c5-list">{"".join(f"<li>{v}</li>" for v in d["notes"])}</ul>
    </div>
    <!-- {E} -->"""


CSS = """
.c5-pics { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 10px; margin-bottom: 14px; }
.c5-pics figure { margin: 0; }
.c5-pics img { width: 100%; height: auto; display: block; border-radius: var(--radius-sm); }
.c5-pics figcaption { font-size: 0.74rem; line-height: 1.5; color: var(--ink-secondary); margin-top: 4px; }
.c5-h { margin: 14px 0 6px; font-size: 0.9rem; }
.c5-table td:first-child { min-width: 150px; white-space: normal; }
.c5-table td small { color: var(--ink-muted); }
.c5-list { margin: 12px 0 0; padding-left: 1.2em; font-size: 0.84rem; line-height: 1.8; color: var(--ink-secondary); }
@media (max-width: 700px) { .c5-pics { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
"""


def patch(report, study):
    body = re.sub(rf"\n *<!-- {S} -->.*?<!-- {E} -->", "", report["body_html"], flags=re.S)
    css = re.sub(rf"\n/\* {S} \*/.*?/\* {E} \*/", "", report["css"], flags=re.S)
    at = list(re.finditer(r'<div id="contour-matrix-wrap"></div>\s*</div>', body))
    if len(at) != 1:
        sys.exit("以前の輪郭強調の表が見付かりません。何も変更していません。")
    body = body[: at[0].end()] + card(study) + body[at[0].end():]
    report.update(body_html=body, css=css + f"\n/* {S} */{CSS}/* {E} */")
    report["data"]["contour_bg_study"]["open5"] = study
    return report


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) not in (1, 2):
        sys.exit(__doc__)
    work = Path(args[0])
    build = [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path = work / "report" / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    study = json.loads(Path(args[1]).read_text(encoding="utf-8")) if len(args) == 2 else report["data"]["contour_bg_study"].get("open5")
    if not study:
        sys.exit("レポートに結果が入っていません。contour5.json を指定して下さい。")
    lost = [p["img"] for p in study["pictures"] if not (work / "images" / p["img"]).exists()]
    if lost:
        sys.exit(f"画像が有りません：{lost}。何も変更していません。")
    path.write_text(json.dumps(patch(report, study), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("輪郭強調と5モデルの組の検証を差し込みました。")
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
