#!/usr/bin/env python3
"""商用利用出来るデータだけでの再検証（tools/finetune/commercial/）の結果を、「発展検証」タブの⑥に載せる。何度実行しても1つだけになる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_commercial.py <作業フォルダ> [commercial.json] [--no-push]

commercial.json を省くと、レポートに今入っている結果をそのまま使う（表示だけを直す時）。
指定した時は、同じ場所の img/ の写真を assets/commercial/ に入れる。
作業フォルダは公開リポジトリの外に作る。結果の数値と文は commercial.json にだけ書き、このリポジトリに平文では残さない。
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
S, E = "COMMERCIAL:START", "COMMERCIAL:END"
BUTTON = f'\n      <!-- {S} --><button type="button" class="subtab-btn" role="tab" data-subtab-group="advanced" data-subtab="adv-cc">⑥ 商用可データ</button><!-- {E} -->'
JUMP = f'\n      <!-- {S} --><button type="button" class="hero-quick-link emerald" data-jump-tab="advanced" data-jump-sub="adv-cc">★ 商用利用できるデータでの再検証 →</button><!-- {E} -->'
END = "</div><!-- /#pane-advanced -->"
TOP = 8  # 損失の目盛りの上限（全ての図で共通）


def card(d, body):
    caption = f'<span class="figure-caption">{d["caption"]}</span>' if d.get("caption") else ""
    return f'    <div class="figure-card">\n      <div class="figure-head"><h3 class="figure-title">{d["title"]}</h3>{caption}</div>\n      {body}\n    </div>\n'


def table(d, kind):
    side = lambda i: ' class="num"' if i and kind == "num" else ""
    cells = lambda tag, r: "".join(f"<{tag}{side(i)}>{c}</{tag}>" for i, c in enumerate(r))
    body = "".join(f'<tr{" class=highlight-row" if r[0].startswith("<strong>") and kind == "num" else ""}>{cells("td", r)}</tr>' for r in d["rows"])
    return f'<div class="table-wrap"><table class="vlm-table cc-{kind}"><thead><tr>{cells("th", d["head"])}</tr></thead><tbody>{body}</tbody></table></div>'


def notes(d):
    return f'<ul class="cc-list">{"".join(f"<li>{v}</li>" for v in d["notes"])}</ul>' if d["notes"] else ""


def plot(d, width, height, ticks):
    """学習損失と検証損失の図を1つ描く。"""
    left, right, top, bottom = 20, width - 8, 8, height - 20
    last = ticks[-1]
    x = lambda v: round(left + (right - left) * v / last, 1)
    y = lambda v: round(bottom - (bottom - top) * v / TOP, 1)
    line = lambda k: " ".join(f"{x(p[0])},{y(p[k])}" for p in d["points"])
    best = next(p for p in d["points"] if p[0] == d["best"])
    grid = "".join(f'<line x1="{left}" x2="{right}" y1="{y(v)}" y2="{y(v)}" class="g"/><text x="{left - 4}" y="{y(v) + 4}" text-anchor="end">{v}</text>' for v in range(0, TOP + 1, 2))
    grid += "".join(f'<text x="{x(v)}" y="{height - 5}" text-anchor="{"end" if v == last else "middle"}">{v}</text>' for v in ticks)
    stop = ""
    if d["stop"] < d["cap"]:
        stop = f'<line x1="{x(d["stop"])}" x2="{x(d["stop"])}" y1="{top}" y2="{bottom}" class="s"/><text x="{x(d["stop"]) - 5}" y="{y(6.6)}" text-anchor="end">早期停止：{d["stop"]}歩</text>'
    label = f'{d["name"]}：{d["best"]}歩目の検証損失 {best[2]:.2f} が最小'
    return (f'<figure><figcaption>{d["name"]}</figcaption><svg viewBox="0 0 {width} {height}" role="img" aria-label="{label}">{grid}{stop}'
            f'<polyline points="{line(1)}" class="t"/><polyline points="{line(2)}" class="v"/><circle cx="{x(best[0])}" cy="{y(best[2])}" r="4" class="b"/>'
            f'<text x="{x(best[0])}" y="{y(best[2]) - 10}" text-anchor="{"end" if best[0] > last * .8 else "middle"}" class="n">{best[2]:.2f}</text></svg></figure>')


def pane(d):
    legend = '<div class="cc-legend"><span><i class="t"></i>学習損失</span><span><i class="v"></i>検証損失</span><span><i class="b"></i>使った重み（検証損失が最小）</span></div>'
    pair = lambda p: "".join(f'<div><img data-enc-src="{p[k]}" alt="{p["name"]}、輪郭強調{n}" loading="lazy"><small>{n}</small></div>' for k, n in (("raw", "なし"), ("edge", "あり")))
    pics = "".join(f'<figure><div class="cc-pair">{pair(p)}</div><figcaption>{p["name"]}</figcaption></figure>' for p in d["edge"]["pics"])
    groups = "".join(f'<h4 class="cc-h">{g["name"]}</h4><div class="cc-plots">{"".join(plot(i, 200, 160, (0, 50, 100, 150)) for i in g["items"])}</div>' for g in d["curves"]["groups"])
    return (f'  <div id="subpane-adv-cc" class="subtab-pane hidden" data-subpane-group="advanced">\n    <div class="callout" style="margin-bottom:14px;">{d["lead"]}</div>\n'
            + card(d["acc"], table(d["acc"], "num") + notes(d["acc"]) + f'<h4 class="cc-h">{d["tier"]["title"]}</h4>' + table(d["tier"], "num"))
            + card(d["edge"], f'<p class="cc-p">{d["edge"]["text"]}</p><div class="cc-pics">{pics}</div><p class="cc-credit">{d["edge"]["credit"]}</p>')
            + card(d["curves"], legend + groups + notes(d["curves"]))
            + card(d["long"], legend + f'<div class="cc-long">{plot(d["long"]["item"], 460, 200, (0, 50, 100, 150, 200))}</div><p class="cc-p">{d["long"]["text"]}</p>')
            + card(d["lic"], table(d["lic"], "text")) + card(d["method"], notes(d["method"])) + "  </div>\n")


CSS = """
#subtab-bar-advanced .subtab-btn { padding-left: 7px; padding-right: 7px; }
.cc-h { margin: 16px 0 6px; font-size: 0.9rem; }
.cc-p { margin: 0 0 12px; font-size: 0.86rem; line-height: 1.8; color: var(--ink-secondary); }
.cc-list { margin: 10px 0 0; padding-left: 1.2em; font-size: 0.84rem; line-height: 1.8; color: var(--ink-secondary); }
.cc-credit { margin: 10px 0 0; font-size: 0.75rem; line-height: 1.6; color: var(--ink-muted); }
#subpane-adv-cc .table-wrap { margin-bottom: 0; }
.cc-num td small { color: var(--ink-muted); font-weight: 400; }
.cc-num th { vertical-align: bottom; }
.cc-text td { min-width: 170px; white-space: normal; line-height: 1.6; vertical-align: top; }
.cc-pics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }
.cc-pics figure, .cc-plots figure, .cc-long figure { margin: 0; min-width: 0; }
.cc-pair { display: grid; grid-template-columns: 1fr 1fr; gap: 4px; }
.cc-pair img { width: 100%; height: auto; display: block; border: 1px solid var(--border); border-radius: var(--radius-sm); }
.cc-pair small { display: block; text-align: center; font-size: 0.7rem; color: var(--ink-muted); }
.cc-pics figcaption, .cc-plots figcaption, .cc-long figcaption { font-size: 0.78rem; font-weight: 600; color: var(--ink-secondary); }
.cc-plots { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 12px; }
.cc-plots svg, .cc-long svg { width: 100%; height: auto; display: block; }
.cc-long { max-width: 620px; margin-bottom: 12px; }
#subpane-adv-cc svg text { font: 10px var(--font-sans); fill: var(--ink-muted); }
#subpane-adv-cc svg text.n { font-weight: 700; fill: var(--ink); }
#subpane-adv-cc svg .g { stroke: var(--border); stroke-width: 1; }
#subpane-adv-cc svg .s { stroke: var(--ink-muted); stroke-width: 1; stroke-dasharray: 3 3; }
#subpane-adv-cc svg polyline { fill: none; stroke-width: 2; stroke-linejoin: round; }
#subpane-adv-cc svg .t { stroke: #2a78d6; }
#subpane-adv-cc svg .v { stroke: #eb6834; }
#subpane-adv-cc svg .b { fill: #eb6834; stroke: var(--surface); stroke-width: 2; }
.cc-legend { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 0 0 8px; font-size: 0.76rem; color: var(--ink-secondary); }
.cc-legend i { display: inline-block; width: 18px; height: 3px; margin-right: 6px; vertical-align: middle; background: #2a78d6; }
.cc-legend i.v { background: #eb6834; }
.cc-legend i.b { width: 9px; height: 9px; border-radius: 50%; background: #eb6834; }
@media (max-width: 700px) { .cc-pics, .cc-plots { grid-template-columns: repeat(2, minmax(0, 1fr)); } #subpane-adv-cc table.cc-num { min-width: 0; } #subpane-adv-cc .cc-num :is(th, td) { min-width: 0; padding: 8px 4px; white-space: normal; } }
"""


def after(body, pattern, new, label):
    """pattern に合う最後のボタンの直後に new を入れる。"""
    hits = list(re.finditer(pattern, body))
    if not hits:
        sys.exit(f"差し込む場所が見付かりません（{label}）。何も変更していません。")
    return body[: hits[-1].end()] + new + body[hits[-1].end():]


def patch(report, study):
    body = re.sub(rf"\n *<!-- {S} --><button.*?<!-- {E} -->", "", report["body_html"])
    body = re.sub(rf"<!-- {S} -->\n.*?<!-- {E} -->\n", "", body, flags=re.S)
    css = re.sub(rf"\n/\* {S} \*/.*?/\* {E} \*/", "", report["css"], flags=re.S)
    if body.count(END) != 1:
        sys.exit("「発展検証」の終わりが見付かりません。何も変更していません。")
    body = after(body, r'<button[^>]*data-subtab="adv-[a-z0-9]+">[^<]*</button>', BUTTON, "発展検証のタブ")
    body = after(body, r'<button[^>]*class="hero-quick-link[^>]*data-jump-sub="adv-[a-z0-9]+">[^<]*</button>', JUMP, "先頭の頁のボタン")
    body = body.replace(END, f"<!-- {S} -->\n{pane(study)}<!-- {E} -->\n{END}")
    report.update(body_html=body, css=css + f"\n/* {S} */{CSS}/* {E} */")
    report["data"]["commercial_study"] = study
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
    study = json.loads(Path(args[1]).read_text(encoding="utf-8")) if len(args) == 2 else report["data"].get("commercial_study")
    if not study:
        sys.exit("レポートに結果が入っていません。commercial.json を指定して下さい。")
    if len(args) == 2:
        shutil.copytree(Path(args[1]).parent / "img", work / "images" / "assets" / "commercial", dirs_exist_ok=True)
    lost = [p[k] for p in study["edge"]["pics"] for k in ("raw", "edge") if not (work / "images" / p[k]).exists()]
    if lost:
        sys.exit(f"画像が有りません：{lost}。何も変更していません。")
    path.write_text(json.dumps(patch(report, study), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("商用利用出来るデータでの再検証を差し込みました。")
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
