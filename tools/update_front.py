#!/usr/bin/env python3
"""暗号化されたレポートに、新しいトップページを組み込む。

使い方（パスワードは環境変数で渡す。ファイルにも画面にも残さない）:
  REPORT_PASSWORD='閲覧パスワード' python3 tools/update_front.py --front <トップページのフォルダ>

payload.enc を復号し、これまでのレポート本文はそのまま残して、トップページ
（front.html / front.css / front.js / data.json / assets/）だけを差し替え、同じパスワードで
暗号化し直す。何度実行しても同じ結果になる。
"""
import argparse
import json
import mimetypes
import os
import secrets
import struct
import sys
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

SITE = Path(__file__).resolve().parent.parent
MAGIC = b"GPEN"


def derive(password: str, salt: bytes, iterations: int) -> bytes:
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=iterations)
    return kdf.derive(password.encode("utf-8"))


def unpack(raw: bytes, password: str):
    if raw[:4] != MAGIC:
        sys.exit("payload.enc の形式が違います。")
    iterations = struct.unpack(">I", raw[4:8])[0]
    try:
        plain = AESGCM(derive(password, raw[8:24], iterations)).decrypt(raw[24:36], raw[36:], None)
    except InvalidTag:
        sys.exit("パスワードが違います。何も変更していません。")
    size = struct.unpack(">I", plain[:4])[0]
    manifest = json.loads(plain[4:4 + size])
    base = 4 + size
    blobs = {f["path"]: (f["mime"], plain[base + f["offset"]:base + f["offset"] + f["size"]]) for f in manifest["files"]}
    return manifest, blobs, iterations


def pack(manifest: dict, blobs: dict, password: str, iterations: int) -> bytes:
    files, offset = [], 0
    for path, (mime, blob) in blobs.items():
        files.append({"path": path, "mime": mime, "offset": offset, "size": len(blob)})
        offset += len(blob)
    head = json.dumps({**manifest, "files": files}, ensure_ascii=False).encode("utf-8")
    plain = struct.pack(">I", len(head)) + head + b"".join(b for _, b in blobs.values())
    salt, iv = secrets.token_bytes(16), secrets.token_bytes(12)
    return MAGIC + struct.pack(">I", iterations) + salt + iv + AESGCM(derive(password, salt, iterations)).encrypt(iv, plain, None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--front", type=Path, required=True)
    ap.add_argument("--payload", type=Path, default=SITE / "payload.enc")
    args = ap.parse_args()
    password = os.environ.get("REPORT_PASSWORD", "").strip()
    if not password:
        sys.exit("環境変数 REPORT_PASSWORD に閲覧パスワードを入れてください。")

    manifest, blobs, iterations = unpack(args.payload.read_bytes(), password)
    text = lambda name: (args.front / name).read_text(encoding="utf-8")
    manifest["front"] = {"html": text("front.html"), "css": text("front.css"), "js": text("front.js"), "data": json.loads(text("data.json"))}
    blobs = {p: b for p, b in blobs.items() if not p.startswith("front/")}
    kept = len(blobs)
    for p in sorted((args.front / "assets").rglob("*")):
        if p.is_file():
            blobs["front/" + p.relative_to(args.front).as_posix()] = (mimetypes.guess_type(p.name)[0] or "application/octet-stream", p.read_bytes())

    out = pack(manifest, blobs, password, iterations)
    again, check, _ = unpack(out, password)  # 書き出す前に、開けることを確かめる
    assert again["body_html"] == manifest["body_html"] and check == blobs
    tmp = args.payload.with_suffix(".tmp")
    tmp.write_bytes(out)
    tmp.replace(args.payload)
    print(f"更新しました: これまでの画像 {kept} 個はそのまま、トップページの画像 {len(blobs) - kept} 個を追加（{len(out) / 1048576:.1f} MB）")


if __name__ == "__main__":
    main()
