#!/usr/bin/env python3
"""公開モデルの組と Claude Opus 5.6 の比較の文から、カタログに無い製品を断る力の優劣を述べた文を外し、登録済みの製品が対象である事を書く。何度実行しても同じ結果になる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_registered_only.py <作業フォルダ> [--no-push]

外すのは優劣の文だけで、未登録の製品の検証の節と表の値は残す。patch_finetune.py を実行すると元の文に戻るので、その後にもう一度実行する。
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
    (("open", "lead_html"), r"カタログに無い製品を断る力は、[^。<]*の方が上。", SCOPE),
    (("open", "body_html"), r"<li><strong>型番の未知の見分けは[^<]*の方が上：</strong>[^<]*</li>", ""),
]


def patch(study: dict) -> int:
    """外した文の数を返す。"""
    done = 0
    for path, pattern, new in EDITS:
        node = study
        for key in path[:-1]:
            node = node[key]
        node[path[-1]], n = re.subn(pattern, new, node[path[-1]])
        if n > 1:
            sys.exit(f"{'.'.join(path)}：外す文が1つに決まりません（{n}箇所）。何も変更していません。")
        done += n
    return done


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    work, build = Path(args[0]), [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path = work / "report" / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    done = patch(report["data"]["finetune_study"])
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"外した文：{done}箇所")
    if done and "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
