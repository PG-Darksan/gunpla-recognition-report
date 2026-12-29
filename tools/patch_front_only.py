#!/usr/bin/env python3
"""カタログの正面1枚だけ（1製品1枚・計100枚）で学習した結果を、HPの「総合比較」と「発展検証」④に足す。何度実行しても1つだけになる。

  python3 tools/build_site.py pull <作業フォルダ>
  python3 tools/patch_front_only.py <作業フォルダ> <成績の JSON>　… 成績は公開しないので、このファイルには書かない
  python3 tools/build_site.py push <作業フォルダ>

JSON の形：
  legacy   {g, rows, note}　「同じ100問」の図と表の一番下に足す段（代表の行だけ）と、総合比較の読み方の1項目
  steps    [{old, new}]　図の段の数を書いた項目の、今の文と新しい文
  open     {g, digits, rows}　④の図に足す段（全モデル）
  body     ④の節（表と箇条書き）"""
import json
import re
import sys
from pathlib import Path

S, E = "<!-- FRONT1:START -->", "<!-- FRONT1:END -->"
TAG = "front1"  # 足した行と段の目印。描画には使われない
OPEN_AFTER = "同じ100問③"  # ④の図で、この段の直後に入れる


def one(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        sys.exit(f"差し込む場所が1つに決まりません（{text.count(old)}箇所）：{old[:60]}\n何も変更していません。")
    return text.replace(old, new)


def table_rows(L: dict) -> str:
    html = f'<tr style="background:var(--surface-alt);"><td colspan="9" style="white-space:normal;font-weight:700;font-size:0.78rem;">{L["g"]}</td></tr>'
    for r in L["rows"]:
        cells = "".join(f'<td class="num">{v}</td>' for v in [*(f"{t}%" for t in r["tiers"]), "—", "—", r["cost"]])
        html += f'<tr class=""><td><strong>{r["name"]}</strong><div class="price-sub">{r["sub"]}</div></td><td class="num"><strong>{r["top1"]}%</strong></td>{cells}</tr>'
    return html


def patch(F: dict, C: dict) -> None:
    wrap = lambda html: f"{S}{html}{E}"
    drop = lambda html: re.sub(re.escape(S) + ".*?" + re.escape(E), "", html, flags=re.S)
    L, O, V = F["legacy"], F["open"], F["overview"]
    for r in [*C["legacy"]["rows"], *C["open"]["rows"]]:  # 4条件は25問ずつなので、平均が正解率と合う
        assert sum(r["tiers"]) / 4 == r["top1"] and r["ci"][0] <= r["top1"] <= r["ci"][1], r["name"]

    keep = ("name", "sub", "kind", "top1", "ci", "tiers")
    rows = [{**{k: r[k] for k in keep}, TAG: True} for r in C["legacy"]["rows"]]
    rows[0]["g"] = C["legacy"]["g"]
    L["rows"] = [r for r in L["rows"] if not r.get(TAG)] + rows
    head, tail = drop(L["body_html"]).split("</tbody>", 1)  # 最初の表が「同じ100問」
    L["body_html"] = head + wrap(table_rows(C["legacy"])) + "</tbody>" + tail

    note = drop(V["note_html"])
    for s in C["steps"]:
        if s["new"] not in note:
            note = one(note, s["old"], s["new"])
    V["note_html"] = one(note, "<li><strong>Claude Opus 5.6：</strong>", wrap(C["legacy"]["note"]) + "<li><strong>Claude Opus 5.6：</strong>")

    O["groups"] = [g for g in O["groups"] if not g.get(TAG)]
    at = [i for i, g in enumerate(O["groups"]) if g["g"].startswith(OPEN_AFTER)]
    if len(at) != 1:
        sys.exit("④の図に、足す場所が見付かりません。何も変更していません。")
    O["groups"].insert(at[0] + 1, {**C["open"], TAG: True})
    O["body_html"] = wrap(C["body"]) + drop(O["body_html"])


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    f = Path(sys.argv[1]) / "report" / "report.json"
    report = json.loads(f.read_text(encoding="utf-8"))
    patch(report["data"]["finetune_study"], json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
    f.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("正面1枚だけの学習の結果を足しました")


if __name__ == "__main__":
    main()
