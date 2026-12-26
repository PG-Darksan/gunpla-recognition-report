#!/usr/bin/env python3
"""「5つのモデルの組と、Claude Opus 5.6 の条件」の解説動画を、レポートに入れる（差し替える）。何度実行しても同じ結果になる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_compare_video.py <作業フォルダ> [--video=<フォルダ>] [--no-push]

<フォルダ>には compare.mp4、compare_video_poster.jpg、video.json（front/data.json の videos に書く1件分）を置く。一度入れれば、次からは付けなくて良い。
動画は「発展検証」④の「同じ100問での比較」の下に置き、総合比較の同じ図の下と、先頭の頁の動画の列にボタンを付ける。
他の動画を足す変更と重なった時は、相手の変更を取り込んだ後に、--video を付けてもう一度実行する。
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
VIDEO_ID, AFTER = "compare", "models"
S, E = "<!-- COMPARE:START -->", "<!-- COMPARE:END -->"
CARD = f"""    {S}
    <div class="figure-card" id="ft-compare-video">
      <div class="figure-head">
        <h3 class="figure-title">動画：5つのモデルの組み合わせ方と、Claude Opus 5.6 の以前の条件（{{length}}）</h3>
        <span class="figure-caption">上の図の「公開モデル5つの組」と、下の段の「Claude Opus 5.6」を、どう解かせたか</span>
      </div>
      <div class="callout" style="margin:0 0 12px;font-size:0.8rem;"><strong>この動画の5〜8章は、測り直す前の内容です。</strong>動画の Opus 5.6 は、画像検索が絞った3〜10件から、製品名も見て選んでいます。その後、公開モデルと同じ条件（100製品全部から、写真だけで選ぶ）で測り直しました。今の結果は、上の図の上の段を見て下さい。</div>
      <div data-video="{VIDEO_ID}"></div>
      <p class="story-credit">動画の音声: VOICEVOX:九州そら。写真: dalong.net</p>
    </div>
    {E}
"""
BUTTON = f'{S}<div class="story-btns" style="margin:0 0 12px;"><span data-open-deck="{VIDEO_ID}-video" data-label="▶ 組み合わせ方と、Opus の以前の条件を動画で見る（{{length}}）"></span></div>{E}'
QUICK = f'{S}<span data-open-deck="{VIDEO_ID}-video" data-label="▶ 5モデルの組とOpusの以前の条件 ({{short}})"></span>{E}'


def after(body: str, pattern: str, add: str, where: str) -> str:
    hits = list(re.finditer(pattern, body, re.S))
    if len(hits) != 1:
        sys.exit(f"{where}が1つに決まりません（{len(hits)}箇所）。何も変更していません。")
    return body[: hits[0].end()] + add + body[hits[0].end():]


def patch(body: str, video: dict) -> str:
    body = re.sub(rf" *{S}\n.*?{E}\n", "", body, flags=re.S)  # 動画の枠
    body = re.sub(rf"{S}<.*?{E}", "", body, flags=re.S)  # ボタン
    length = video["length"]
    minutes, seconds = re.fullmatch(r"(\d+)分(\d+)秒", length).groups()
    body = after(body, r'<div id="ft-legacy-body"[^>]*></div>\n *</div>\n', CARD.format(length=length), "「同じ100問での比較」の図")
    body = after(body, r'<div class="ft-plot" id="ov-ft-legacy-plot"></div>', BUTTON.format(length=length), "総合比較の「同じ100問」の図")
    return after(body, rf'<span data-open-deck="{AFTER}-video"[^>]*></span>', QUICK.format(short=f"{minutes}:{int(seconds):02d}"), "先頭の頁の、動画のボタンの列")


def place_video(work: Path, source: str | None) -> dict:
    """動画、表紙、章の一覧を作業フォルダに置き、その1件を返す。source が無ければ、今入っている1件を返す。"""
    path = work / "front" / "data.json"
    front = json.loads(path.read_text(encoding="utf-8"))
    if source:
        entry = json.loads((Path(source) / "video.json").read_text(encoding="utf-8"))
        shutil.copyfile(Path(source) / entry["file"], work / "videos" / entry["file"])
        shutil.copyfile(Path(source) / Path(entry["poster"]).name, work / "images" / entry["poster"])
        others = [v for v in front["videos"] if v["id"] != VIDEO_ID]
        at = next((i + 1 for i, v in enumerate(others) if v["id"] == AFTER), len(others))
        front["videos"] = [*others[:at], entry, *others[at:]]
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
