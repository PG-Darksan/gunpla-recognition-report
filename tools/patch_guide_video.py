#!/usr/bin/env python3
"""「このHPの見方」の解説動画を、レポートに入れる（差し替える）。何度実行しても同じ結果になる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_guide_video.py <作業フォルダ> [--video=<フォルダ>] [--no-push]

<フォルダ>には guide.mp4、guide_video_poster.jpg、video.json（front/data.json の videos に書く1件分）を置く。一度入れれば、次からは付けなくて良い。
動画は「総合比較」④の一番上に置き、先頭の頁の動画の列の最初に、ボタンを付ける。
他の動画を足す変更と重なった時は、相手の変更を取り込んだ後に、--video を付けてもう一度実行する。
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
VIDEO_ID = "guide"
S, E = "<!-- GUIDE:START -->", "<!-- GUIDE:END -->"
CARD = f"""    {S}
    <div class="figure-card" id="ov-guide-video">
      <div class="figure-head">
        <h3 class="figure-title">動画：このHPの見方（{{length}}）</h3>
        <span class="figure-caption">ページの作り、比較表の項目の意味、図の読み方、保存のしかた</span>
      </div>
      <div data-video="{VIDEO_ID}"></div>
      <p class="story-credit">動画の音声: VOICEVOX:九州そら。写真: dalong.net</p>
    </div>
    {E}
"""
QUICK = f'\n      {S}<span data-open-deck="{VIDEO_ID}-video" data-label="▶ このHPの見方 ({{short}})"></span>{E}'


def after(body: str, pattern: str, add: str, where: str) -> str:
    hits = list(re.finditer(pattern, body))
    if len(hits) != 1:
        sys.exit(f"{where}が1つに決まりません（{len(hits)}箇所）。何も変更していません。")
    return body[: hits[0].end()] + add + body[hits[0].end():]


def patch(body: str, video: dict) -> str:
    body = re.sub(rf" *{S}\n.*?{E}\n", "", body, flags=re.S)  # 動画の枠
    body = re.sub(rf"\n *{S}<.*?{E}", "", body)  # ボタン
    length = video["length"]
    minutes, seconds = re.fullmatch(r"(\d+)分(\d+)秒", length).groups()
    body = after(body, r'<div id="subpane-ov-downloads"[^>]*>\n', CARD.format(length=length), "総合比較④の始まり")
    return after(body, r'<span class="hero-quick-label">[^<]*</span>', QUICK.format(short=f"{minutes}:{int(seconds):02d}"), "先頭の頁の、動画のボタンの列")


def place_video(work: Path, source: str | None) -> dict:
    """動画、表紙、章の一覧を作業フォルダに置き、その1件を返す。source が無ければ、今入っている1件を返す。"""
    path = work / "front" / "data.json"
    front = json.loads(path.read_text(encoding="utf-8"))
    if source:
        entry = json.loads((Path(source) / "video.json").read_text(encoding="utf-8"))
        shutil.copyfile(Path(source) / entry["file"], work / "videos" / entry["file"])
        shutil.copyfile(Path(source) / Path(entry["poster"]).name, work / "images" / entry["poster"])
        front["videos"] = [entry, *(v for v in front["videos"] if v["id"] != VIDEO_ID)]
        path.write_text(json.dumps(front, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    entry = next((v for v in front["videos"] if v["id"] == VIDEO_ID), None)
    if not entry:
        sys.exit("動画がまだ入っていません。--video=<フォルダ> を付けて下さい。何も変更していません。")
    return entry


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    work, build = Path(args[0]), [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    path = work / "report" / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    source = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--video=")), None)
    report["body_html"] = patch(report["body_html"], place_video(work, source))
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print("解説動画を入れました。")
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
