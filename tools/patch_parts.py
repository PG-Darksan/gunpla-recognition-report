#!/usr/bin/env python3
"""部品の成績（80部品全部から選ぶ条件）を、総合比較の表と、発展検証④に反映する。何度実行しても同じ結果になる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_parts.py <作業フォルダ> <parts.json> [--no-push]

parts.json は公開リポジトリの外に置く。{"set": [[場所, 値]], "swap": [[場所, 元の文, 新しい文]]}。場所は finetune_study の中を / で区切って書く。
部品の欄の描き方（finetune_addon.js の ftPartsCell）と、表の説明文（patch_finetune.py の PARTS_NOTE）も、今の物に揃える。
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import patch_finetune as ft

TOOLS = Path(__file__).resolve().parent
CELL = re.compile(r"// 部品の欄：.*?\n}\n", re.S)


def at(node, path: str):
    """場所の、1つ手前の入れ物と、最後の鍵を返す"""
    *head, last = [int(k) if k.isdigit() else k for k in path.split("/")]
    for key in head:
        node = node[key]
    return node, last


def swap(text: str, old: str, new: str, where: str) -> str:
    if new in text:
        return text
    if text.count(old) != 1:
        sys.exit(f"書き換える場所が1つに決まりません（{where}：{text.count(old)}箇所）：{old[:60]}\n何も変更していません。")
    return text.replace(old, new, 1)


def patch(report: dict, parts: dict) -> dict:
    study = report["data"]["finetune_study"]
    for path, old, new in parts["swap"]:
        node, key = at(study, path)
        node[key] = swap(node[key], old, new, path)
    for path, value in parts["set"]:
        node, key = at(study, path)
        node[key] = value
    cell = CELL.search((TOOLS / "finetune_addon.js").read_text(encoding="utf-8")).group(0)
    report["js"], n = CELL.subn(lambda _: cell, report["js"])
    if n != 1:
        sys.exit(f"部品の欄を描く所が1つに決まりません（{n}箇所）。何も変更していません。")
    report["body_html"] = swap(report["body_html"], ft.PARTS_NOTE_OLD, ft.PARTS_NOTE, "表の説明")
    return report


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        sys.exit(__doc__)
    work, build = Path(args[0]), [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path = work / "report" / "report.json"
    report = patch(json.loads(path.read_text(encoding="utf-8")), json.loads(Path(args[1]).read_text(encoding="utf-8")))
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("部品の成績を差し替えました。")
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
