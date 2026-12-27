#!/usr/bin/env python3
"""総合比較の表の「公開モデル7つの組」を、解説動画と同じ「公開モデル5つの組」に揃える。何度実行しても同じ結果になる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_five_team.py <作業フォルダ> [--no-push]

7つの組は、カタログに無い製品を断る検証で作った別の組。その検証の節（「発展検証」④）には残し、別の組である事を書く。
型番の正解率は2つの組で同じ。1問の時間は、元から5つの組で測った値なので変えない（どちらも「発展検証」④の記録）。
数値が違うのは未知の見分けだけなので、5つの組の行と枠からは外す。
"""
import json
import re
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
OLD, NEW = "公開モデル7つの組", "公開モデル5つの組"
OLD_MODELS = "ViT-L/16 1つ＋ViT-B/16・SigLIP2 B/16・DINOv2 B/14 各2つ"
MODELS = "ViT-L/16・ViT-B/16・SigLIP2 B/16・SigLIP2 g/16・DINOv2 B/14 の5つ"
UNKNOWN = "カタログに無い製品を断る"
# (finetune_study の中の場所, 元の文, 新しい文)
EDITS = [
    (("overview", "card", "name"), OLD, NEW),
    (("overview", "card", "models"), OLD_MODELS, MODELS),
    (("overview", "row", "name"), OLD, NEW),
    (("overview", "row", "sub"), OLD_MODELS, MODELS),
    (("overview", "note_html"), OLD, NEW),
    (("overview", "note_html"), r"前回の5つの組も同じ成績。今回の検証では同じ100問を3回解いており、", "同じ100問を検証で何度か使っているので、"),
    (("overview", "note_html"), r"<li><strong>未知の製品の見分け（型番[^<]*</strong>[^<]*</li>\n?", ""),
    (("legacy", "body_html"), r"その後、7つの組でも同じ成績（[^）]*）になり、カタログに無い製品の見分けは[^。<]*。", ""),
    (("open", "body_html"), rf"今回①：{UNKNOWN}（型番）</h4><ul([^>]*)>",
     rf"{UNKNOWN}（型番。比較表とは別の組）</h4><ul\1><li><strong>ここだけ別の組：</strong>比較表と動画の5つの組ではなく、{OLD_MODELS}の、7つの組を最終版にした。</li>"),
    (("open", "body_html"), "今回②：部品の識別", "部品の識別"),
    (("open", "body_html"), "参考：前回と同じ計算式", "参考：5つの組と同じ計算式"),
    (("open", "body_html"), "前回：型番の手順", "型番の手順（5つの組）"),
    (("open", "body_html"), r"前回（5つの組）は100問を1回だけ解いた。今回は上の表の通り3回（他に参考の計算が1回）。",
     f"5つの組は100問を1回だけ解いた。その後、{UNKNOWN}検証で、別の組が上の表の通り3回（他に参考の計算が1回）解いた。"),
    (("open", "body_html"), "誤差の幅（5つの組も7つの組も同じ）", "誤差の幅"),
    (("open", "body_html"), "7つの組は、参照棚の写真", f"{UNKNOWN}時に使う参照棚は、写真"),
]


def patch(study: dict) -> int:
    """書き換えた箇所の数を返す。"""
    done = 0
    for path, pattern, new in EDITS:
        node = study
        for key in path[:-1]:
            node = node[key]
        node[path[-1]], n = re.subn(pattern, new, node[path[-1]])
        if n > 1:
            sys.exit(f"{'.'.join(path)}：書き換える所が1つに決まりません（{n}箇所）。何も変更していません。")
        done += n
    over = study["overview"]
    over["card"]["metrics"] = [m for m in over["card"]["metrics"] if not m.startswith("未知の見分け")]
    for key in ("auc", "unk"):  # 7つの組の値。表には出していない
        over["row"].pop(key, None)
    for group in study["open"]["groups"]:
        group["g"] = re.sub("^前回の練習問題", "練習問題", group["g"])
        group["rows"] = [r for r in group["rows"] if not r["name"].startswith(OLD)]
        for row in group["rows"]:
            row["name"] = row["name"].replace(f"{NEW}（前回）", NEW)
    return done


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    work, build = Path(args[0]), [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path = work / "report" / "report.json"
    dump = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    report = json.loads(path.read_text(encoding="utf-8"))
    before = dump(report)
    done = patch(report["data"]["finetune_study"])
    after = dump(report)
    path.write_text(after, encoding="utf-8")
    print(f"書き換えた文：{done}箇所" if after != before else "もう揃えてあります。")
    if after != before and "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
