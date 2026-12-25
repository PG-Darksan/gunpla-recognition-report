#!/usr/bin/env python3
"""数式の資料を、「発展検証」タブの⑤に載せる。何度実行しても1つだけになる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_math.py <作業フォルダ> [math.html] [--no-push]

math.html（数式を図形にした本文）を省くと、レポートに今入っている本文をそのまま使う（見た目だけを直す時）。
作業フォルダは公開リポジトリの外に作る。本文には検証の数値が入るので、math.html もこのリポジトリには置かない。
スライド「数式で見る画像AI」（tools/math_slides/）を開くボタンも、⑤の先頭と、先頭の頁に入る。
④（tools/patch_finetune.py）とは別の印で差し込むので、どちらを先に実行しても良い。
"""
import json
import re
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
S, E = "MATH:START", "MATH:END"
BUTTON = '\n      <button type="button" class="subtab-btn" role="tab" data-subtab-group="advanced" data-subtab="adv-math">⑤ 数式で見る処理</button>'
JUMP = '\n      <button type="button" class="hero-quick-link emerald" data-jump-tab="advanced" data-jump-sub="adv-math">★ 数式で見る処理 →</button>'
DECK = '<span data-open-deck="math" data-label="{}"></span>'
DECK_JUMP = "\n      " + DECK.format("ArcFace・ViT・SigLIP の数式（スライド22枚）")
DECK_PANE = f'    <div class="story-btns" style="margin:0 0 14px;">{DECK.format("ArcFace・ViT・SigLIP の数式をスライドで見る（22枚）")}</div>\n'
PANE_HEAD = '  <div id="subpane-adv-math" class="subtab-pane hidden" data-subpane-group="advanced">\n'
END = "</div><!-- /#pane-advanced -->"


def after(body: str, pattern: str, new: str, label: str) -> str:
    """pattern に合う最後のボタンの直後に new を入れる。"""
    hits = list(re.finditer(pattern, body, re.S))
    if not hits:
        sys.exit(f"差し込む場所が見付かりません（{label}）。何も変更していません。")
    return body[: hits[-1].end()] + new + body[hits[-1].end():]


def patch(report: dict, page: str | None) -> dict:
    body, css = report["body_html"], report["css"]
    old = re.search(rf"<!-- {S} -->\n{re.escape(PANE_HEAD)}(.*?)  </div>\n<!-- {E} -->\n", body, re.S)
    page = page or (old and old.group(1).replace(DECK_PANE, ""))
    if not page:
        sys.exit("レポートに数式の資料が入っていません。math.html を指定して下さい。")
    # 前回の分を外してから入れ直す
    body = re.sub(rf"<!-- {S} -->.*?<!-- {E} -->\n", "", body, flags=re.S)
    body = re.sub(r'\n *<button[^>]*data-(?:subtab|jump-sub)="adv-math">[^<]*</button>', "", body)
    body = re.sub(r'\n *<span data-open-deck="math"[^>]*></span>', "", body)
    css = re.sub(rf"\n/\* {S} \*/.*?/\* {E} \*/", "", css, flags=re.S)
    if body.count(END) != 1:
        sys.exit("「発展検証」の終わりが見付かりません。何も変更していません。")
    body = after(body, r'<button[^>]*data-subtab="adv-[a-z0-9]+">[^<]*</button>', BUTTON, "発展検証のタブ")
    body = after(body, r'<button[^>]*class="hero-quick-link[^>]*data-jump-sub="adv-[a-z0-9]+">[^<]*</button>', JUMP + DECK_JUMP, "先頭の頁のボタン")
    body = body.replace(END, f"<!-- {S} -->\n{PANE_HEAD}{DECK_PANE}{page.rstrip()}\n  </div>\n<!-- {E} -->\n{END}")
    report.update(body_html=body, css=css + f"\n/* {S} */\n{(TOOLS / 'math_addon.css').read_text(encoding='utf-8')}/* {E} */")
    return report


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) not in (1, 2):
        sys.exit(__doc__)
    work = Path(args[0])
    build = [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path = work / "report" / "report.json"
    report = patch(json.loads(path.read_text(encoding="utf-8")), Path(args[1]).read_text(encoding="utf-8") if len(args) == 2 else None)
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("数式の資料を差し込みました。")
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
