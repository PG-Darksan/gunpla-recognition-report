#!/usr/bin/env python3
"""公開CNNを再学習して型番を直接分類した結果を、HPの「総合比較」と「発展検証」④に足す（tools/finetune/same100/cnn.py の結果）

  python3 tools/build_site.py pull <作業フォルダ>
  python3 tools/patch_cnn.py <作業フォルダ> <成績の JSON>　… 成績は公開しないので、このファイルには書かない
  python3 tools/build_site.py push <作業フォルダ>

JSON の形：rows（図と表の行。top3 は3位以内）、practice（練習問題の行）、note（読み方の1項目）、body（④の節）"""
import json
import sys
from pathlib import Path

f = Path(sys.argv[1]) / "report" / "report.json"
report = json.loads(f.read_text(encoding="utf-8"))
C = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
S = report["data"]["finetune_study"]
assert "CNN" not in json.dumps([S["legacy"]["rows"], S["overview"]["note_html"], S["open"]["body_html"]]), "既に足してある"


def put(text: str, before: str, add: str) -> str:
    assert text.count(before) == 1, (text.count(before), before[:60])
    return text.replace(before, add + before)


def insert(rows: list, new: dict) -> None:
    """同じ段の中で、正解率の高い順になる所へ入れる（同点なら後ろ）"""
    i = next((i for i, r in enumerate(rows) if i and (r.get("g") or r["top1"] < new["top1"])), len(rows))
    rows.insert(i, new)


for r in C["rows"]:
    row = {k: r[k] for k in ("name", "sub", "kind", "top1", "ci", "tiers")}
    insert(S["legacy"]["rows"], dict(row))
    insert(S["open"]["groups"][0]["rows"], {**row, "delta": None})
    cells = "".join(f'<td class="num">{v}</td>' for v in [*(f"{t}%" for t in r["tiers"]), f'{r["top3"]}%', "—", "0円"])
    S["legacy"]["body_html"] = put(S["legacy"]["body_html"], '<tr class=""><td><strong>再学習した3モデルの組</strong>',
                                   f'<tr class=""><td><strong>{r["name"]}</strong><div class="price-sub">{r["sub"]}</div></td><td class="num"><strong>{r["top1"]}%</strong></td>{cells}</tr>')
assert "754問" in S["open"]["groups"][6]["g"]
S["open"]["groups"].insert(7, C["practice"])
S["overview"]["note_html"] = put(S["overview"]["note_html"], "<li><strong>Claude Opus 5.6：</strong>", C["note"] + "\n")
S["open"]["body_html"] = C["body"] + S["open"]["body_html"]
for t in ("再学習後", "再学習前"):  # 図に直接分類の点も入るので、凡例を「画像検索」から「ローカルNN」へ（④の図と同じ言い方）
    old = f"画像検索・{t}</span>"
    assert sum(isinstance(v, str) and old in v for v in report.values()) == 1, old
    report.update({k: v.replace(old, f"ローカルNN・{t}</span>") for k, v in report.items() if isinstance(v, str)})
f.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print("CNN の結果を足しました")
