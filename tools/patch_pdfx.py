#!/usr/bin/env python3
"""PDF から図・型番・詳細を手元のモデルだけで取り出す検証（tools/pdf_extract）を、「部品識別」タブの⑦に載せる。
何度実行しても1つだけになる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_pdfx.py <作業フォルダ> [pdfx_study.json] [--images=<フォルダ>] [--video=<フォルダ>] [--no-push]

pdfx_study.json を省くと、レポートに今入っている結果をそのまま使う（表示だけを直す時）。
--images のフォルダの画像は、暗号化される images/assets/pdfx/ に入る。
--video のフォルダには、流れを説明する動画、表紙、video.json（front/data.json の videos に書く1件分）を置く。一度入れれば、次からは付けなくて良い。
作業フォルダは公開リポジトリの外に作る。結果の数値と文は pdfx_study.json にだけ書き、このリポジトリに平文では残さない。
"""
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
S, E = "PDFX:START", "PDFX:END"
SUB = "p-pdf-local"
STATES = (("digital", "そのままの<br>PDF"), ("cmap", "文字化けした<br>PDF"), ("scan", "普通の<br>スキャン"), ("rough", "粗い<br>スキャン"))
BUTTON = f'\n      <button type="button" class="subtab-btn" role="tab" data-subtab-group="parts" data-subtab="{SUB}">⑦ PDF抽出（ローカル）</button>'
JUMP = f'\n      <button type="button" class="hero-quick-link emerald" data-jump-tab="parts" data-jump-sub="{SUB}">★ PDFから図・型番を取り出す（ローカル）→</button>'
VIDEO = "pdf"
VS, VE = "<!-- PDFVIDEO:START -->", "<!-- PDFVIDEO:END -->"
END = "</div><!-- /#pane-parts -->"
t = html.escape


def rate(v):
    return None if not v or not v[1] else 100 * v[0] / v[1]


def show(p):
    """100% は全部正解の時だけ。四捨五入で 100 に見せない"""
    return "–" if p is None else "100" if p == 100 else f"{min(p, 99.9):.1f}" if p > 99 else f"{p:.0f}"


def cell(v, big=False):
    p = v if big else rate(v)
    if p is None:
        return '<td class="num px-none">–</td>'
    a = min(0.62, (100 - p) / 100 * 0.9 + (0.05 if p < 100 else 0))
    return f'<td class="num px-c{" px-big" if big else ""}" style="background:rgba(217,119,6,{a:.2f})" title="{'種類毎の正解率の平均' if big else f'{v[0]} / {v[1]}'}">{show(p)}</td>'


def head(first):
    return f'<thead><tr><th>{first}</th><th class="num">図の数</th>' + "".join(f'<th class="num">{n}</th>' for _, n in STATES) + "</tr></thead>"


def mean(kinds, state, key):
    """種類毎の正解率の平均。図の多い種類に引っ張られない様に、図の数では重み付けしない"""
    v = [rate(k["states"][state][key]) for k in kinds]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def matrix(groups, key):
    out = []
    for g in groups:
        n = lambda ks: sum(k["states"]["digital"]["fig"][1] for k in ks)
        out.append(f'<tr class="px-group"><th scope="rowgroup">{t(g["name"])}<span>{t(g["note"])}</span></th><td class="num">{n(g["kinds"])}</td>' + "".join(cell(mean(g["kinds"], s, key), True) for s, _ in STATES) + "</tr>")
        out += [f'<tr><td>{t(k["name"])}</td><td class="num">{n([k])}</td>' + "".join(cell(k["states"][s][key]) for s, _ in STATES) + "</tr>" for k in g["kinds"]]
    return f'<div class="table-wrap"><table class="vlm-table px-table">{head("頁の並べ方")}<tbody>{"".join(out)}</tbody></table></div>'


def example(x):
    rows = "".join(f'<tr><td class="px-thumb"><img data-enc-src="assets/pdfx/{t(r["img"])}" alt="{t(r["id"] or "型番無し")} の切り出し" loading="lazy"></td><td><strong>{t(r["id"] or "（無し）")}</strong></td>'
                   f'<td>{"<br>".join(f"{t(k)}：{t(v)}" for k, v in r["detail"].items()) or "–"}</td><td>{t(r["flag"]) or "–"}</td></tr>' for r in x["rows"])
    return f"""    <div class="px-ex">
      <figure><img data-enc-src="assets/pdfx/{t(x['page'])}" alt="{t(x['title'])}（枠は取り出した図）" loading="lazy"></figure>
      <div>
        <h4>{t(x['title'])}</h4>
        <p>{x['note']}</p>
        <div class="table-wrap"><table class="vlm-table px-rows"><thead><tr><th>図</th><th>型番</th><th>詳細</th><th>要確認</th></tr></thead><tbody>{rows}</tbody></table></div>
      </div>
    </div>
"""


def table(x):
    """1列目と、left に番号の有る列は左寄せ。他は数字の列"""
    side = lambda i: "" if not i else ' class="px-why"' if i in x.get("left", ()) else ' class="num"'
    return ('<div class="table-wrap"><table class="vlm-table"><thead><tr>' + "".join(f"<th{side(i)}>{h}</th>" for i, h in enumerate(x["head"])) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td{side(i)}>{c}</td>" for i, c in enumerate(r)) + "</tr>" for r in x["rows"]) + "</tbody></table></div>")


def block(x):
    """説明・表・箇条書き。fold が有れば、畳んで出す"""
    b = [f'<p class="px-note">{x["lead"]}</p>' if x.get("lead") else "", table(x) if x.get("rows") else "", '<ul class="px-list">' + "".join(f"<li>{v}</li>" for v in x["items"]) + "</ul>" if x.get("items") else "", f'<p class="px-note px-after">{x["after"]}</p>' if x.get("after") else ""]
    b = "\n".join("      " + v for v in b if v)
    return card(x["title"], x["caption"], f'      <details class="px-more"><summary>{x["fold"]}</summary>\n{b}\n      </details>' if x.get("fold") else b)


def card(title, caption, body):
    return f"""    <div class="figure-card">
      <div class="figure-head"><h3 class="figure-title">{title}</h3><span class="figure-caption">{caption}</span></div>
{body}
    </div>
"""


def movie(v):
    return "" if not v else f"""    <div class="figure-card" id="px-video">
      <div class="figure-head"><h3 class="figure-title">動画：カタログから型番と写真を取り出す流れ（{v["length"]}）</h3><span class="figure-caption">文字を読む、写真を切り出す、型番を見分ける、組にする、成績</span></div>
      <div data-video="{VIDEO}"></div>
      <p class="story-credit">動画の音声: VOICEVOX:九州そら。写真: dalong.net。例の頁は自作のカタログ（型番と価格は架空）</p>
    </div>
"""


def pane(d, video=None):
    kpi = "".join(f'<div class="kpi-card"><div class="kpi-label">{k["label"]}</div><div class="kpi-value {k.get("tone", "")}">{k["value"]}</div><div class="kpi-sub">{k["sub"]}</div></div>' for k in d["kpis"])
    flow = "".join(f"<li><strong>{a}</strong><span>{b}</span></li>" for a, b in d["flow"])
    more = "".join(f'      <details class="px-more"><summary>{n}</summary>{matrix(d["groups"], k)}</details>\n' for k, n in (("fig", "図の切り出しだけの正解率を見る"), ("det", "詳細（名称・個数・材質・価格など）の正解率を見る")))
    return (f"""<!-- {S} -->
  <div id="subpane-{SUB}" class="subtab-pane hidden" data-subpane-group="parts">
    <div class="callout good" style="margin-bottom:16px;">{d["lead"]}</div>
    <div class="kpi-strip">{kpi}</div>
{movie(video)}""" + "".join(block(x) for x in d.get("first", ())) + card("処理の流れ", "外部APIは使わない。全部、公開された重みを手元のCPUで動かす", f'      <ol class="px-flow">{flow}</ol>')
        + card("自作のPDFで、図と型番の両方が正しく取れた割合（%）", "色が濃い程、取りこぼしが多い。無色は全問正解", f'      <p class="px-note">{d["matrix_note"]}</p>\n      {matrix(d["groups"], "id")}\n{more}      <p class="px-note">{d["matrix_after"]}</p>')
        + card("取り出した例", "枠が取り出した図。表はそのまま出力される内容", "".join(example(x) for x in d["examples"]))
        + "".join(block(x) for x in d["tables"])
        + card("取れない物と、まだ言えない事", "", '      <ul class="px-list">' + "".join(f"<li>{v}</li>" for v in d["limits"]) + "</ul>")
        + card("使い方", "リポジトリの tools/pdf_extract", f'      <pre class="px-code">{t(d["usage"])}</pre>') + f"  </div>\n<!-- {E} -->\n")


CSS = """
.px-table .px-group th { text-align: left; font-weight: 700; background: var(--surface-alt); white-space: normal; }
.px-table .px-group th span { display: block; font-weight: 400; font-size: 0.72rem; color: var(--ink-muted); }
.px-table .px-group td { background: var(--surface-alt); font-weight: 700; }
.px-table td.px-c { color: var(--ink); font-variant-numeric: tabular-nums; min-width: 62px; border-left: 2px solid var(--surface); }
.px-table td.px-big { font-weight: 700; }
.px-table td.px-none { color: var(--ink-muted); }
.px-note { font-size: 0.84rem; line-height: 1.75; color: var(--ink-secondary); margin: 0 0 12px; }
.px-after { margin: 12px 0 0; }
.vlm-table td.px-why { min-width: 190px; white-space: normal; font-size: 0.8rem; }
.vlm-table td small { color: var(--ink-muted); }
.px-more { margin: 10px 0; font-size: 0.84rem; }
.px-more summary { cursor: pointer; color: var(--cobalt); font-weight: 600; padding: 4px 0; }
.px-more .table-wrap { margin-top: 8px; }
.px-flow { list-style: none; counter-reset: px; margin: 0; padding: 0; display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; }
.px-flow li { counter-increment: px; background: var(--surface-alt); border-radius: var(--radius-sm); padding: 12px 14px; font-size: 0.8rem; line-height: 1.6; }
.px-flow li::before { content: counter(px); display: block; font-weight: 700; color: var(--cobalt); font-size: 0.95rem; }
.px-flow strong { display: block; color: var(--ink); }
.px-flow span { color: var(--ink-secondary); }
.px-ex { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: 20px; padding: 16px 0; border-top: 1px solid var(--border); }
.px-ex:first-of-type { border-top: 0; padding-top: 0; }
.px-ex figure { margin: 0; }
.px-ex figure img { width: 100%; height: auto; border: 1px solid var(--border); display: block; }
.px-ex h4 { margin: 0 0 6px; font-size: 0.95rem; }
.px-ex p { font-size: 0.82rem; line-height: 1.7; color: var(--ink-secondary); margin: 0 0 10px; }
.px-thumb img { width: 64px; height: 64px; object-fit: contain; background: var(--surface-alt); display: block; }
.px-rows { width: 100%; }
.px-rows td.px-thumb { min-width: 0; width: 76px; }
.px-rows td:nth-child(2) { white-space: nowrap; width: 88px; }
.px-rows td:nth-child(3) { min-width: 130px; overflow-wrap: anywhere; }
.px-rows td:nth-child(4) { min-width: 84px; }
.px-list { margin: 0; padding-left: 1.2em; font-size: 0.84rem; line-height: 1.8; color: var(--ink-secondary); }
.px-code { margin: 0; padding: 14px 16px; background: var(--surface-alt); border-radius: var(--radius-sm); font-family: var(--font-mono); font-size: 0.76rem; line-height: 1.7; overflow-x: auto; }
@media (min-width: 901px) { #subtab-bar-parts { gap: 0; } #subtab-bar-parts .subtab-btn { padding-left: 9px; padding-right: 9px; font-size: 0.77rem; } }
@media (max-width: 900px) { .px-flow { grid-template-columns: 1fr; } .px-ex { grid-template-columns: minmax(0, 1fr); } }
"""


def patch(report, study, video=None):
    body, css = report["body_html"], report["css"]
    body = re.sub(rf" *<!-- {S} -->.*?<!-- {E} -->\n", "", body, flags=re.S)
    body = re.sub(rf'\n *<button[^>]*data-(?:subtab|jump-sub)="{SUB}">[^<]*</button>', "", body)
    body = re.sub(rf"\n *{VS}.*?{VE}", "", body)
    css = re.sub(rf"\n/\* {S} \*/.*?/\* {E} \*/", "", css, flags=re.S)
    tab = re.search(r'<button[^>]*data-subtab="p-pdf-extract">.*?</button>', body, re.S)
    if not tab or body.count(END) != 1:
        sys.exit("「部品識別」の⑥のタブか、差し込む場所が見付かりません。何も変更していません。")
    body = body[: tab.end()] + BUTTON + body[tab.end():]
    body = body.replace(END, pane(study, video) + END, 1)
    jump = re.search(r'<button[^>]*data-jump-sub="adv-ft">★.*?</button>', body, re.S) or re.search(r'<button[^>]*data-jump-sub="adv-swap">.*?</button>', body, re.S)
    if jump:
        body = body[: jump.end()] + JUMP + body[jump.end():]
    label = re.search(r'<span class="hero-quick-label">[^<]*</span>(?:\s*<!-- GUIDE:START --><span[^>]*></span><!-- GUIDE:END -->)?', body)
    if video and label:  # 先頭の頁の、動画のボタンの列。見方の動画の次に置く
        m, n = re.fullmatch(r"(\d+)分(\d+)秒", video["length"]).groups()
        body = body[: label.end()] + f'\n      {VS}<span data-open-deck="{VIDEO}-video" data-label="▶ PDFから型番と写真を取り出す ({m}:{int(n):02d})"></span>{VE}' + body[label.end():]
    report.update(body_html=body, css=css + f"\n/* {S} */{CSS}/* {E} */")
    report["data"]["pdf_local_study"] = study
    return report


def place_video(work, source):
    """動画、表紙、章の一覧を作業フォルダに置き、その1件を返す。source が無ければ、今入っている1件（無ければ None）"""
    path = work / "front" / "data.json"
    front = json.loads(path.read_text(encoding="utf-8"))
    if source:
        entry = json.loads((Path(source) / "video.json").read_text(encoding="utf-8"))
        shutil.copyfile(Path(source) / entry["file"], work / "videos" / entry["file"])
        shutil.copyfile(Path(source) / Path(entry["poster"]).name, work / "images" / entry["poster"])
        rest = [v for v in front["videos"] if v["id"] != VIDEO]
        at = 1 if rest and rest[0]["id"] == "guide" else 0
        front["videos"] = [*rest[:at], entry, *rest[at:]]
        path.write_text(json.dumps(front, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return next((v for v in front["videos"] if v["id"] == VIDEO), None)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) not in (1, 2):
        sys.exit(__doc__)
    work = Path(args[0])
    build = [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path = work / "report" / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    study = json.loads(Path(args[1]).read_text(encoding="utf-8")) if len(args) == 2 else report["data"].get("pdf_local_study")
    if not study:
        sys.exit("レポートに結果が入っていません。pdfx_study.json を指定して下さい。")
    source = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--images=")), None)
    if source:
        to = work / "images" / "assets" / "pdfx"
        shutil.rmtree(to, ignore_errors=True)
        shutil.copytree(source, to)
    report = patch(report, study, place_video(work, next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--video=")), None)))
    lost = [f for f in re.findall(r'data-enc-src="(assets/pdfx/[^"]+)"', report["body_html"]) if not (work / "images" / f).exists()]
    if lost:
        sys.exit(f"画像が有りません：{lost[:3]}。何も変更していません。")
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("PDF の抽出の検証を差し込みました。")
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
