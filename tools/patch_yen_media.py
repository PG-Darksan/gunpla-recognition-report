#!/usr/bin/env python3
"""動画2本（概要・開発者向け）を差し替え、配布ZIP（Pack A・B）の円の金額を1ドル160円に揃える。何度実行しても同じ結果になる。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/patch_yen_media.py <作業フォルダ> [--video=<フォルダ>] [--no-push]

<フォルダ>には story.mp4 と dev.mp4 を置く（長さと区切りは元の動画と同じ）。一度入れれば、次からは付けなくて良い。
概要動画（story.mp4）は、スライド（accuracy_verification_story_slides.pptx）に入っている物も同じ動画に替える。
為替と換算の仕方は patch_yen_rate.py と同じ。downloads/ は、中身が変わる時だけ書き直す。
他の変更と data/ が重なった時は、相手の変更を取り込んだ後に、--video を付けてもう一度実行する。
"""
import io
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from build_site import seal, unseal
from patch_yen_rate import RATE, RATES, Converter, amounts

TOOLS = Path(__file__).resolve().parent
DOWNLOADS = TOOLS.parent / "downloads"
VIDEOS = ("story.mp4", "dev.mp4")
SLIDES, SLIDES_VIDEO = "accuracy_verification_story_slides.pptx", "ppt/media/media-4-1.mp4"
PACKS = ("pack_codex_report_bundle.zip", "pack_codex_multimodel_sheets.zip")
OLD = 150
# 計算のプログラムの中の為替
CODE = [(re.compile(rf"(USD_TO_JPY = |\* ){OLD}\.0\b"), rf"\g<1>{RATE}.0"), (re.compile(rf"@ {OLD} JPY/USD"), f"@ {RATE} JPY/USD")]


def rezip(raw: bytes, change) -> bytes:
    """ZIPの中の change(名前, 中身) が返した物だけを替える。並び、日時、圧縮の仕方は残す。何も変わらなければ元のまま返す。"""
    out, changed = io.BytesIO(), False
    with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(out, "w") as dst:
        for info in src.infolist():
            data = src.read(info)
            new = change(info.filename, data)
            changed |= new != data
            dst.writestr(info, new)
    return out.getvalue() if changed else raw


def convert_pack(raw: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        known = [a for n in z.namelist() if n.endswith("benchmark_data.json") for a in amounts(json.loads(z.read(n)))]
    converter = Converter(OLD, known)

    def change(name: str, data: bytes) -> bytes:
        if name.endswith(".py"):
            text = data.decode("utf-8")
            for pattern, new in CODE:
                text = pattern.sub(new, text)
        elif name.endswith((".md", ".html")):
            text = data.decode("utf-8")
            if not any(form.format(OLD) in text for form in RATES):  # 為替の表記が無い文書は、換算済みか、金額が無い
                return data
            text = converter.text(text)
        elif name.endswith(("benchmark_data.json", "multimodel_vlm/summary.json")):
            value = json.loads(data)
            if value.get("multimodel_vlm", value)["usd_to_jpy"] != OLD:
                return data
            indent = 1 if data.startswith(b"{\n") else None
            return json.dumps(converter.data(value), ensure_ascii=False, indent=indent).encode("utf-8")
        else:
            return data
        for form in RATES:
            text = text.replace(form.format(OLD), form.format(RATE))
        return text.encode("utf-8")

    return rezip(raw, change)


def rewrite(name: str, password: str, change) -> None:
    path = DOWNLOADS / f"{name}.enc"
    raw = unseal(path.read_bytes(), password)
    new = change(raw)
    if new != raw:
        path.write_bytes(seal(new, password))
    print(f"{name}: {'書き直しました' if new != raw else '変更無し'}")


def label_size(work: Path) -> None:
    """スライドの保存ボタンに書いてある大きさを、今のファイルに合わせる。"""
    path = work / "report" / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    size = f"{(DOWNLOADS / f'{SLIDES}.enc').stat().st_size / 1048576:.1f}"
    pattern = re.compile(rf'(data-enc-url="downloads/{re.escape(SLIDES)}\.enc(?:(?!</button>).)*?PowerPointを保存（)[\d.]+( MB）)', re.S)
    for name in ("body_html", "raw_index_html"):
        report[name] = pattern.sub(rf"\g<1>{size}\g<2>", report[name])
    path.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    password = os.environ.get("REPORT_PASSWORD", "").strip()
    if len(args) != 1 or not password:
        sys.exit(__doc__)
    work, build = Path(args[0]), [sys.executable, str(TOOLS / "build_site.py")]
    subprocess.run([*build, "pull", str(work)], check=True)
    source = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--video=")), None)
    for name in VIDEOS if source else ():
        shutil.copyfile(Path(source) / name, work / "videos" / name)
    story = (work / "videos" / VIDEOS[0]).read_bytes()
    rewrite(SLIDES, password, lambda raw: rezip(raw, lambda name, data: story if name == SLIDES_VIDEO else data))
    for name in PACKS:
        rewrite(name, password, convert_pack)
    label_size(work)
    if "--no-push" not in sys.argv:
        subprocess.run([*build, "push", str(work)], check=True)


if __name__ == "__main__":
    main()
