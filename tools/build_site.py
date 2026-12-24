#!/usr/bin/env python3
"""公開ページの中身（data/）を取り出す・作り直す。

  REPORT_PASSWORD='閲覧パスワード' python3 tools/build_site.py pull <作業フォルダ>
  REPORT_PASSWORD='閲覧パスワード' python3 tools/build_site.py push <作業フォルダ> [--new-key]

pull で開いて書き換え、push で閉じ直す。パスワードは環境変数で渡し、ファイルにも画面にも残さない。
作業フォルダには中身がそのまま置かれるので、公開リポジトリの外に作る事。

作業フォルダの形:
  front/   まとめページ（front.html front.css front.js data.json）。動画の題名と区切りは data.json の videos
  report/  詳しいレポート（report.json）
  images/  画像。フォルダの形がそのままページ内での名前になる
  videos/  動画（mp4）

data/ の形:
  index.bin          パスワードで開く。まとめページと、下のファイルを開く鍵
  report-*.bin       詳しいレポート。開いた時に読む
  images-*.bin       画像を1つに繋いだ物。必要な範囲だけ読む
  video-*.bin        動画。再生に必要な所から読む
中身が同じなら同じファイルになるので、変えていない動画は送り直さずに済む。
パスワードを変えた時は --new-key を付ける（古いパスワードで得た鍵では開けなくなる）。
"""
import argparse
import base64
import gzip
import hashlib
import hmac
import json
import mimetypes
import os
import secrets
import struct
import sys
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

DATA = Path(__file__).resolve().parent.parent / "data"
MAGIC, ITERATIONS = b"GPEN", 600_000
IMAGE_CHUNK, VIDEO_CHUNK = 128 * 1024, 1024 * 1024
b64 = lambda b: base64.b64encode(b).decode()
to_json = lambda v: json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def derive(password: str, salt: bytes, iterations: int) -> bytes:
    return PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=iterations).derive(password.encode("utf-8"))


def seal(plain: bytes, password: str) -> bytes:
    salt, iv = secrets.token_bytes(16), secrets.token_bytes(12)
    return MAGIC + struct.pack(">I", ITERATIONS) + salt + iv + AESGCM(derive(password, salt, ITERATIONS)).encrypt(iv, plain, None)


def unseal(raw: bytes, password: str) -> bytes:
    if raw[:4] != MAGIC:
        sys.exit("ファイルの形式が違います。")
    try:
        return AESGCM(derive(password, raw[8:24], struct.unpack(">I", raw[4:8])[0])).decrypt(raw[24:36], raw[36:], None)
    except InvalidTag:
        sys.exit("パスワードが違います。何も変更していません。")


def ctr(key: bytes, iv: bytes, data: bytes) -> bytes:  # 閉じるのも開くのも同じ計算
    c = Cipher(algorithms.AES(key), modes.CTR(iv + bytes(8))).encryptor()
    return c.update(data) + c.finalize()


def once(key: bytes, name: str, data: bytes, size: int) -> bytes:
    """中身から決まる初期値。中身が変われば必ず変わり、同じなら同じになる"""
    return hmac.new(key, name.encode() + b"\0" + hashlib.sha256(data).digest(), hashlib.sha256).digest()[:size]


def read_index(password: str) -> dict:
    return json.loads(gzip.decompress(unseal((DATA / "index.bin").read_bytes(), password)))


def pull(work: Path, password: str) -> None:
    index = read_index(password)
    key, packs, front = base64.b64decode(index["key"]), index["packs"], index["front"]
    read = lambda p: (DATA.parent / p["url"]).read_bytes()

    def write(rel: str, data: bytes) -> None:
        (work / rel).parent.mkdir(parents=True, exist_ok=True)
        (work / rel).write_bytes(data)

    for name in ("html", "css", "js"):
        write(f"front/front.{name}", front[name].encode("utf-8"))
    write("front/data.json", json.dumps(front["data"], ensure_ascii=False, indent=1).encode("utf-8"))
    report = gzip.decompress(AESGCM(key).decrypt(base64.b64decode(packs["report"]["iv"]), read(packs["report"]), None))
    write("report/report.json", report)
    images = ctr(key, base64.b64decode(packs["images"]["iv"]), read(packs["images"]))
    for path, _, offset, size in index["files"]:
        write(f"images/{path}", images[offset:offset + size])
    for name, p in packs["videos"].items():
        write(f"videos/{name}", ctr(key, base64.b64decode(p["iv"]), read(p)))
    print(f"{work} に取り出しました（画像 {len(index['files'])} 個、動画 {len(packs['videos'])} 本）")


def push(work: Path, password: str, new_key: bool) -> None:
    has_index = (DATA / "index.bin").exists()
    if has_index and not new_key:
        key = base64.b64decode(read_index(password)["key"])
    else:
        key = secrets.token_bytes(32)
    DATA.mkdir(exist_ok=True)
    keep = {"index.bin"}

    def put(name: str, data: bytes) -> str:
        file = f"{name}-{hashlib.sha256(data).hexdigest()[:10]}.bin"
        if not (DATA / file).exists():
            (DATA / file).write_bytes(data)
        keep.add(file)
        return f"data/{file}"

    def stream(name: str, data: bytes, chunk: int) -> dict:
        iv = once(key, name, data, 8)
        closed = ctr(key, iv, data)
        assert ctr(key, iv, closed) == data
        return {"url": put(name, closed), "size": len(data), "iv": b64(iv), "chunk": chunk}

    text = lambda name: (work / "front" / name).read_text(encoding="utf-8")
    front = {"html": text("front.html"), "css": text("front.css"), "js": text("front.js"), "data": json.loads(text("data.json"))}

    report = gzip.compress((work / "report" / "report.json").read_bytes(), 9, mtime=0)
    iv = once(key, "report", report, 12)
    packs = {"report": {"url": put("report", AESGCM(key).encrypt(iv, report, None)), "iv": b64(iv)}}

    files, blobs, offset = [], [], 0
    images = [p for p in (work / "images").rglob("*") if p.is_file()]
    for p in sorted(images, key=lambda p: (not p.relative_to(work / "images").as_posix().startswith("front/"), p.as_posix())):
        blob = p.read_bytes()
        files.append([p.relative_to(work / "images").as_posix(), mimetypes.guess_type(p.name)[0] or "application/octet-stream", offset, len(blob)])
        blobs.append(blob)
        offset += len(blob)
    packs["images"] = stream("images", b"".join(blobs), IMAGE_CHUNK)

    packs["videos"] = {}
    for v in front["data"]["videos"]:
        packs["videos"][v["file"]] = stream(f"video-{v['id']}", (work / "videos" / v["file"]).read_bytes(), VIDEO_CHUNK)
        assert v["poster"] in {f[0] for f in files}, v["poster"]

    index = seal(gzip.compress(to_json({"title": "技術検証レポート", "key": b64(key), "front": front, "files": files, "packs": packs}), 9), password)
    json.loads(gzip.decompress(unseal(index, password)))  # 書き出す前に、開けることを確かめる
    (DATA / "index.bin").write_bytes(index)
    for old in DATA.glob("*.bin"):
        if old.name not in keep:
            old.unlink()
    for f in sorted(DATA.glob("*.bin")):
        print(f"{f.stat().st_size / 1048576:7.2f} MB  {f.name}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["pull", "push"])
    ap.add_argument("work", type=Path)
    ap.add_argument("--new-key", action="store_true")
    args = ap.parse_args()
    password = os.environ.get("REPORT_PASSWORD", "").strip()
    if not password:
        sys.exit("環境変数 REPORT_PASSWORD に閲覧パスワードを入れて下さい。")
    if DATA.parent in [args.work.resolve(), *args.work.resolve().parents]:
        sys.exit("作業フォルダは、公開リポジトリの外に作って下さい。")
    pull(args.work, password) if args.action == "pull" else push(args.work, password, args.new_key)


if __name__ == "__main__":
    main()
