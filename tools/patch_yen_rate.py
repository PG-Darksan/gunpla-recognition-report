#!/usr/bin/env python3
"""円の金額を、決めた為替（1ドル＝RATE円）に揃える。計測の条件（規模・原資・費用基準）は総合比較の一番下に置く。何度実行しても同じ結果になる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_yen_rate.py <作業フォルダ> [--no-push]

今の為替は、レポートのデータの usd_to_jpy から読む。為替を変える時は RATE を書き換えて実行する。
表の金額は今の値から換算し、文章の中の金額（丸めた値）は、元になった表の値を探して換算してから丸める。
スライド（downloads/）と動画の中の金額は変わらないので、別に直す。
"""
import json
import re
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
RATE = 160
MONEY_KEY = re.compile(r"(?:^|_)(?:jpy|yen)(?:_|$)")
MONEY = re.compile(r"(¥)([\d,]+(?:\.\d+)?)((?:〜)([\d,]+))?")
RATES = ["1 USD = {} JPY", "1 USD = ¥{}", "$1＝¥{}", "$1 = ¥{}", "1ドル{}円"]
META = re.compile(r'\n*(?:    )?<div class="hero-meta"[^>]*>(\s*<span><strong>計測規模:.*?)</div>\n?', re.S)
# 保存の頁の動画の枠の後に余った閉じタグ。残すと、総合比較の頁がここで終わった扱いになる
EXTRA_CLOSE = ("      </div>\n    </div>\n      </div>\n\n      <!-- Instant In-Memory", "      </div>\n    </div>\n\n      <!-- Instant In-Memory")
PANE_END = "\n</div><!-- /#pane-overview -->"


def half_up(value: float, digits: int = 0) -> float:
    scale = 10 ** digits
    return int(value * scale + 0.5 + 1e-9) / scale


def amounts(value, key="") -> list:
    """データの中の円の金額を全て集める。"""
    if isinstance(value, dict):
        return [a for k, v in value.items() if k != "usd_to_jpy" for a in amounts(v, k)]
    if isinstance(value, list):
        return [a for v in value for a in amounts(v, key)]
    return [value] if MONEY_KEY.search(key) and isinstance(value, (int, float)) else []


class Converter:
    def __init__(self, old: float, known: list):
        self.old, self.ratio, self.known = old, RATE / old, sorted(set(known))

    def shown(self, value: float, digits: int = 0) -> float:
        """丸めて書いてある金額を換算する。元の値が見付かれば、それを換算してから丸める。"""
        scale = 1000 if digits else 1  # まとめページの「1問の円」は、1,000件の金額の千分の一
        found = {half_up(v / scale * self.ratio, digits) for v in self.known if half_up(v / scale, digits) == value}
        plain = half_up(value * self.ratio, digits)
        return plain if not found or plain in found else min(found, key=lambda v: abs(v - plain))

    def text(self, text: str) -> str:
        marks = [(form.format(f"{self.old:g}"), form.format(RATE)) for form in RATES]
        for i, (old, _) in enumerate(marks):
            text = text.replace(old, f"\0{i}\0")
        number = lambda s: f"{int(self.shown(float(s.replace(',', '')))):,}"
        text = MONEY.sub(lambda m: "¥" + number(m[2]) + ("〜" + number(m[4]) if m[4] else ""), text)
        for i, (_, new) in enumerate(marks):
            text = text.replace(f"\0{i}\0", new)
        return text

    def data(self, value, key=""):
        if isinstance(value, dict):
            return {k: float(RATE) if k == "usd_to_jpy" else self.data(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [self.data(v, key) for v in value]
        if isinstance(value, str):
            return self.text(value)
        if not MONEY_KEY.search(key) or not isinstance(value, (int, float)):
            return value
        if key == "yen":
            return self.shown(value, 2)
        return int(half_up(value * self.ratio)) if isinstance(value, int) else half_up(value * self.ratio, 1)


def meta_to_bottom(body: str) -> str:
    """先頭に有る計測の条件を、総合比較の頁の一番下へ移す。"""
    hits = META.findall(body)
    if len(hits) != 1 or body.count(PANE_END) != 1:
        sys.exit("計測の条件か、総合比較の頁の終わりが見付かりません。何も変更していません。")
    body = body.replace(*EXTRA_CLOSE)
    head, tail = META.sub("\n", body).split(PANE_END)
    return f'{head.rstrip()}\n\n    <div class="hero-meta" style="margin:18px 0 26px;">{hits[0]}</div>{PANE_END}{tail}'



def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    work, build = Path(args[0]), [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path, front, front_html = work / "report" / "report.json", work / "front" / "data.json", work / "front" / "front.html"
    report = json.loads(path.read_text(encoding="utf-8"))
    for name in ("body_html", "raw_index_html"):
        report[name] = meta_to_bottom(report[name])
    old = report["data"]["multimodel_vlm"]["usd_to_jpy"]
    if old != RATE:
        convert = Converter(old, amounts(report["data"]))
        for name in ("body_html", "raw_index_html", "readme_md", "codex_guide_md"):
            report[name] = convert.text(report[name])
        # 描画のプログラムの中の ¥ は、図の目盛り（切りの良い数）なので、為替の表記だけを直す
        for form in RATES:
            report["js"] = report["js"].replace(form.format(f"{old:g}"), form.format(RATE))
        report["data"] = convert.data(report["data"])
        front.write_text(json.dumps(convert.data(json.loads(front.read_text(encoding="utf-8"))), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        front_html.write_text(convert.text(front_html.read_text(encoding="utf-8")), encoding="utf-8")
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"円の金額を1ドル{RATE}円に揃えました（元は{old:g}円）。")
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
