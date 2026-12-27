#!/usr/bin/env python3
"""公開モデルの組と Claude Opus 5.6 の比較の文と表から、カタログに無い製品を見分ける話を外し、登録済みの製品が対象である事を書く。何度実行しても同じ結果になる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_registered_only.py <作業フォルダ> [--no-push]

外すのは、優劣の文、両者を並べた表の行と列、総合比較の先頭の枠1つ、「全モデル最高精度」の札。未登録の製品そのものの検証の節は残す。
patch_finetune.py を実行すると元に戻るので、その後にもう一度実行する。
"""
import json
import re
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SCOPE = "この100問に写っているのは、全てカタログに登録済みの製品。"
# (finetune_study の中の場所, 外す文, 代わりの文)
EDITS = [
    (("lead_html",), r"カタログに無い製品を断る力は、[^。<]*の方が上。", SCOPE),
    (("overview", "card", "body_html"), r"カタログに無い製品の見分けは、[^。<]*の方が上。", ""),
    (("overview", "row", "sub"), r"、未知の見分けは参照棚を使用", ""),
    (("open", "lead_html"), r"カタログに無い製品を断る力は、[^。<]*の方が上。", SCOPE),
    (("open", "lead_html"), r"100問・80問・20件と数が少ない", "100問・80問と数が少ない"),
    (("open", "body_html"), r"<li><strong>型番の未知の見分けは[^<]*の方が上：</strong>[^<]*</li>", ""),
]
# 両者を並べた表の、未知の見分けの行（open.lead_html）と列（legacy.body_html の最初の表）
ROW = re.compile(r"<tr[^>]*><td[^>]*>(?:型番|部品)：未知の見分け。(?:(?!</tr>).)*</tr>", re.S)
HEAD = '<th class="num">未知の<br>見分け(AUC)</th>'
# 総合比較の表の、AUC の列と、先頭の「未登録検知」の枠（元の文, 新しい文）
HTML = [
    ('              <th class="num">型番 AUC<br>(棄却/20)</th>\n', ""),
    ('              <th class="num">部品 AUC<br>(棄却/20)</th>\n', ""),
    ('<div class="kpi-strip" id="ov-kpi-strip">', '<div class="kpi-strip" id="ov-kpi-strip" style="grid-template-columns:repeat(auto-fit,minmax(240px,1fr));">'),
]
KPI = re.compile(r' *<div class="kpi-card">\n *<div class="kpi-label">未登録検知(?:(?!<div class="kpi-card">).)*?id="ov-kpi-auc-best-sub">[^<]*</div>\n *</div>\n', re.S)
JS = [
    ('      <td class="num">0.723<div class="price-sub">単独</div></td>\n', ""),
    ('      <td class="num">0.855<div class="price-sub">単独</div></td>\n', ""),
    ('        <td class="num"><strong>${mr.open_set.auroc.toFixed(3)}</strong><div class="price-sub">棄却 ${mr.open_set.direct_unk_rejected}/20</div></td>\n', ""),
    ('        <td class="num">${pr ? `<strong>${pr.open_set.auroc.toFixed(3)}</strong><div class="price-sub">棄却 ${pr.open_set.direct_unk_rejected}/20</div>` : "—"}</td>\n', ""),
]


def drop_column(html: str) -> str:
    """HEAD の列を、その表だけから外す。"""
    if HEAD not in html:
        return html
    start = html.rindex("<table", 0, html.index(HEAD))
    end = html.index("</table>", start)
    table = html[start:end]
    col = len(re.findall(r"<th\b", table[: table.index(HEAD)]))
    width = len(re.findall(r"<th\b", table))

    def row(m: re.Match) -> str:
        cells = re.findall(r"<td\b.*?</td>", m[0], re.S)
        if len(cells) == 1:  # 見出しの行
            return m[0].replace(f'colspan="{width}"', f'colspan="{width - 1}"')
        if len(cells) != width:
            sys.exit(f"表の欄の数が合いません（{len(cells)}と{width}）。何も変更していません。")
        return m[0].replace("".join(cells), "".join(cells[:col] + cells[col + 1:]))

    head, body = table.split("<tbody>")
    return html[:start] + head.replace(HEAD, "") + "<tbody>" + re.sub(r"<tr\b.*?</tr>", row, body, flags=re.S) + html[end:]


def swap(text: str, pairs: list) -> str:
    """どれも1箇所ずつ書き換える。全て書き換え済みなら、そのまま返す。"""
    if text.count(pairs[0][0]) == 0:
        return text
    for old, new in pairs:
        if text.count(old) != 1:
            sys.exit(f"書き換える場所が1つに決まりません（{text.count(old)}箇所）：{old[:80]}\n何も変更していません。")
        text = text.replace(old, new)
    return text


def patch_overview(report: dict) -> None:
    """総合比較の表と先頭の枠。ローカルNNの行は finetune_addon.js が書くので、今のファイルに差し替える。"""
    for model in report["data"]["vlm_dec23_addendum"]["models"]:  # ローカルNNの行が上に有るので、合わなくなった札
        model["badge_html"] = re.sub(r'<span class="rec-badge top">全モデル最高精度</span>', "", model.get("badge_html") or "")
    for name in ("body_html", "raw_index_html"):
        report[name] = KPI.sub("", swap(report[name], HTML))
    js = swap(report["js"], JS)
    addon = (TOOLS / "finetune_addon.js").read_text(encoding="utf-8")
    pick = lambda text: re.search(r"// 総合比較の表2つに足す行：.*?(?=\nfunction renderFinetuneOverview)", text, re.S)
    js = js.replace(pick(js)[0], pick(addon)[0])
    report["js"] = re.sub(r"function ftPartsAuc\(r\) \{.*?\n\}\n", "", js, flags=re.S)


def patch(study: dict) -> int:
    """外した文と行の数を返す。"""
    done = 0
    for path, pattern, new in EDITS:
        node = study
        for key in path[:-1]:
            node = node[key]
        node[path[-1]], n = re.subn(pattern, new, node[path[-1]])
        if n > 1:
            sys.exit(f"{'.'.join(path)}：外す文が1つに決まりません（{n}箇所）。何も変更していません。")
        done += n
    study["open"]["lead_html"], n = ROW.subn("", study["open"]["lead_html"])
    study["legacy"]["body_html"] = drop_column(study["legacy"]["body_html"])
    return done + n


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    work, build = Path(args[0]), [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path = work / "report" / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    before = json.dumps(report, ensure_ascii=False, separators=(",", ":"))
    done = patch(report["data"]["finetune_study"])
    patch_overview(report)
    after = json.dumps(report, ensure_ascii=False, separators=(",", ":"))
    path.write_text(after, encoding="utf-8")
    print(f"外した文と行：{done}箇所" if after != before else "もう外してあります。")
    if after != before and "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
