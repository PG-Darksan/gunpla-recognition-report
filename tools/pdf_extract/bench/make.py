"""正解付きの試験用 PDF を作る。 python make.py <素材> <出力> [--seed 1] [--pages 3] [--set dev|new|new2] [--only 種類,…]
素材（公開しない）： products.json・parts.json（id, name, series …）と img/、fonts/（NotoSansJP 等の ttf）
出力： <種類>_<状態>.pdf と <種類>.json（正解。頁、型番、詳細、位置）。状態は digital・cmap（文字化け）・scan（普通のスキャン）・rough（粗いスキャン）"""
import argparse
import io
import json
import random
import re
import zlib
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

A4 = (595, 842)
MAT = ["ABS", "PS", "PE", "POM", "PP"]
BODY = "本製品は関節の可動範囲を広げ、色分けを部品で再現した組立模型です。付属の武器は両手に持たせる事が出来ます。組み立てには市販の工具をお使い下さい。対象年齢は15才以上です。画像は開発中の物で、実際の商品とは異なる場合が有ります。"


class Page:
    """左上を原点として書き込み、正解も一緒に記録する"""

    def __init__(s, c, size, font, bold, page, truth):
        s.c, (s.W, s.H), s.f, s.b, s.n, s.t = c, size, font, bold, page, truth

    def text(s, x, y, t, size=9, bold=False, color="#111111", align="l"):
        s.c.setFont(s.b if bold else s.f, size)
        s.c.setFillColor(HexColor(color))
        {"l": s.c.drawString, "c": s.c.drawCentredString, "r": s.c.drawRightString}[align](x, s.H - y - size * 0.88, t)
        return s.c.stringWidth(t, s.b if bold else s.f, size)

    def body(s, x, y, w, n, size=8.5, start=0):
        k = int(w / size)
        t = BODY * 6
        for i in range(n):
            s.text(x, y + i * size * 1.6, t[start + i * k:start + (i + 1) * k], size)
        return y + n * size * 1.6

    def rect(s, x, y, w, h, fill=None, line=None, lw=0.6):
        if fill:
            s.c.setFillColor(HexColor(fill))
        if line:
            s.c.setStrokeColor(HexColor(line))
        s.c.setLineWidth(lw)
        s.c.rect(x, s.H - y - h, w, h, fill=int(bool(fill)), stroke=int(bool(line)))

    def line(s, x0, y0, x1, y1, lw=0.6, color="#333333"):
        s.c.setStrokeColor(HexColor(color))
        s.c.setLineWidth(lw)
        s.c.line(x0, s.H - y0, x1, s.H - y1)

    def pic(s, path, x, y, w, h, fill=False, pre=None):
        """枠の中央に比率を保って置く。fill なら枠一杯に切り抜く。置いた枠を返す"""
        im = Image.open(path).convert("RGB")
        if fill:
            k = max(w / im.width, h / im.height)
            cw, ch = w / k, h / k
            im = im.crop((round((im.width - cw) / 2), round((im.height - ch) / 2), round((im.width + cw) / 2), round((im.height + ch) / 2)))
        if pre:
            im = pre(im)
        k = min(w / im.width, h / im.height)
        p, q = (w, h) if fill else (im.width * k, im.height * k)
        X, Y = x + (w - p) / 2, y + (h - q) / 2
        b = io.BytesIO()
        im.save(b, "JPEG", quality=93)
        b.seek(0)
        s.c.drawImage(ImageReader(b), X, s.H - Y - q, p, q)
        return [X, Y, X + p, Y + q]

    def lineart(s, path, x, y, w, h):
        """部品の輪郭を写真から取り、線画（ベクタ）として描く"""
        a = np.asarray(Image.open(path).convert("RGB").resize((520, 520), Image.LANCZOS)).astype(np.float32)[24:-24, 24:-24]
        e = np.concatenate([a[:6].reshape(-1, 3), a[-6:].reshape(-1, 3)])
        d = np.abs(cv2.GaussianBlur(a, (0, 0), 2) - np.median(e, 0)).sum(2)
        m = (d > max(35, 0.3 * np.percentile(d, 92))).astype(np.uint8)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9))), cv2.MORPH_OPEN, np.ones((13, 13)))
        cs = [c for c in cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0] if cv2.contourArea(c) > 500]
        if not cs:
            return None
        big = max(cs, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(big)
        k = min(w / bw, h / bh)
        X, Y = x + (w - bw * k) / 2, y + (h - bh * k) / 2
        s.c.setStrokeColor(HexColor("#222222"))
        s.c.setLineWidth(0.9)
        for c in cs:
            q = cv2.approxPolyDP(c, 1.6, True)[:, 0]
            if not all(bx - 1 <= u <= bx + bw + 1 and by - 1 <= v <= by + bh + 1 for u, v in q):
                continue
            p = s.c.beginPath()
            for i, (u, v) in enumerate(q):
                (p.lineTo if i else p.moveTo)(X + (u - bx) * k, s.H - (Y + (v - by) * k))
            p.close()
            s.c.drawPath(p)
        return [X, Y, X + bw * k, Y + bh * k]

    def add(s, box, code, detail, src):
        s.t.append(dict(page=s.n, box=[round(v, 2) for v in box], id=code, detail=detail, src=src))


class Stock:
    def __init__(s, root, seed):
        s.root, s.r = Path(root), random.Random(seed)
        s.prod, s.part = (json.loads((s.root / f"{n}.json").read_text(encoding="utf-8")) for n in ("products", "parts"))
        s.r.shuffle(s.prod)
        s.r.shuffle(s.part)
        s.i = s.j = 0
        s.code = s.r.choice(["HG-{:04d}", "{:07d}", "AB{:02d}-{:04d}-C{:03d}", "MK-{:04d}", "KT{:05d}"])
        s.pcode = s.r.choice(["real", "P-{:04d}", "{:03d}-{:02d}", "real"])
        s.used = set()

    def _fresh(s, form):
        while True:
            n = form.count("{")
            v = [s.r.randint(1, 10 ** int(d) - 1) for d in re.findall(r":0(\d)d", form)]
            t = form.format(*v[:n]) if form != "{:07d}" else str(s.r.randint(2100000, 5999999))
            if t not in s.used:
                s.used.add(t)
                return t

    def product(s):
        p = s.prod[s.i % len(s.prod)]
        s.i += 1
        h = s.r.randint(120, 260)
        return dict(code=s._fresh(s.code), name=p["name"], img=[str(s.root / "img" / f) for f in p["img"]], key=p["id"], price=f"{s.r.randint(8, 98) * 100:,}", height=h, weight=s.r.randint(90, 900), scale=p.get("scale", "1/144"), series=p.get("series", ""))

    def piece(s):
        p = s.part[s.j % len(s.part)]
        s.j += 1
        c = p["code"] if s.pcode == "real" else None
        c = c if c and c not in s.used else s._fresh("Z{:02d}" if s.pcode == "real" else s.pcode)
        s.used.add(c)
        return dict(code=c, name=p["name"], img=str(s.root / "img" / p["img"]), key=p["id"], qty=s.r.randint(1, 12), mat=s.r.choice(MAT), note=s.r.choice(["", "", "左右共通", "予備有り", "塗装済み", "接着不要"]))


def head(p, st, title):
    p.text(45, 34, title, 16, True)
    p.text(p.W - 45, 38, f"2026年{st.r.randint(1, 12)}月版", 8, align="r")
    p.text(p.W / 2, p.H - 34, f"- {p.n + 1} -", 8, align="c")


def below(p, st, above=False):
    """写真の下（上）に、型番・名前・価格"""
    r = st.r
    nc, nr = r.choice([(3, 3), (2, 3), (3, 2), (4, 3)])
    head(p, st, r.choice(["製品カタログ", "商品一覧 2026", "総合カタログ 組立模型"]))
    w, h, sz = (p.W - 90) / nc, (p.H - 170) / nr, 8 if nc > 2 else 9.5
    label = r.choice(["", "型番：", "品番 ", ""])
    if st.code.startswith("{") and not label:
        label = "型番："
    order = r.random() < 0.75
    for i in range(nc * nr):
        g = st.product()
        x, y = 45 + (i % nc) * w, 84 + (i // nc) * h
        lines = [(label + g["code"], True), (g["name"], False)]
        lines = (lines if order else lines[::-1]) + [(f"¥{g['price']}（税込）", False)]
        th = len(lines) * sz * 1.55
        b = p.pic(g["img"][0], x + 6, y + (th + 5 if above else 0), w - 12, h - th - 22)
        for k, (t, bo) in enumerate(lines):
            while p.c.stringWidth(t, p.b if bo else p.f, sz) > w - 8:
                t = t[:-1]
            if t != lines[k][0] and lines[k][0] == g["name"]:
                g["name"] = t
            ty = b[1] - th - 3 + k * sz * 1.55 if above else b[3] + 5 + k * sz * 1.55
            p.text(x + w / 2 if order else b[0], ty, t, sz, bo, align="c" if order else "l")
        p.add(b, g["code"], {"名称": g["name"], "価格": g["price"]}, g["key"])


def spec(p, st):
    """左に写真、右に「項目：値」"""
    r = st.r
    n = r.choice([4, 5])
    head(p, st, "製品仕様一覧")
    h = (p.H - 150) / n
    sep = r.choice(["：", ": ", "　"])
    for i in range(n):
        g = st.product()
        y = 78 + i * h
        b = p.pic(g["img"][0], 50, y, 150, h - 16)
        p.text(225, y + 2, g["name"], 11, True)
        kv = [("型番", g["code"]), ("縮尺", g["scale"]), ("全高", f"{g['height']}mm"), ("重量", f"{g['weight']}g"), ("価格", f"{g['price']}円")]
        for k, (a, v) in enumerate(kv):
            if sep == "　":
                p.text(225, y + 22 + k * 14.5, a, 9)
                p.text(290, y + 22 + k * 14.5, v, 9)
            else:
                p.text(225, y + 22 + k * 14.5, a + sep + v, 9)
        p.line(45, y + h - 6, p.W - 45, y + h - 6, 0.4, "#999999")
        p.add(b, g["code"], {"名称": g["name"], "縮尺": g["scale"], "寸法": f"{g['height']}mm", "重量": f"{g['weight']}g", "価格": g["price"]}, g["key"])


def feature(p, st):
    """大きな写真1枚と仕様表、下に付属品の小さな写真"""
    r, g = st.r, st.product()
    head(p, st, "新製品のご案内")
    b = p.pic(g["img"][0], 45, 76, 290, 360)
    p.text(355, 84, g["name"][:16], 14, True)
    y = 118
    for a, v in [("型番", g["code"]), ("縮尺", g["scale"]), ("全高", f"{g['height']}mm"), ("重量", f"{g['weight']}g"), ("価格", f"{g['price']}円")]:
        p.rect(355, y, 70, 20, "#eeeeee", "#888888")
        p.rect(425, y, 125, 20, None, "#888888")
        p.text(361, y + 5, a, 9)
        p.text(431, y + 5, v, 9)
        y += 20
    p.body(355, y + 14, 195, 9, start=r.randint(0, 40))
    p.add(b, g["code"], {"名称": g["name"][:16], "縮尺": g["scale"], "寸法": f"{g['height']}mm", "重量": f"{g['weight']}g", "価格": g["price"]}, g["key"])
    p.text(45, 470, "付属品", 12, True)
    for i in range(4):
        q = st.piece()
        x = 45 + i * 128
        c = p.pic(q["img"], x, 492, 118, 118)
        p.text(x, 616, q["code"], 9, True)
        p.text(x, 630, q["name"][:12], 8.5)
        p.add(c, q["code"], {"名称": q["name"][:12]}, q["key"])
    p.body(45, 664, p.W - 90, 6)


def collage(p, st):
    """写真を隙間無く並べ、隅に型番の札を重ねる"""
    r = st.r
    nc, nr = r.choice([(3, 3), (2, 3), (3, 4)])
    head(p, st, "製品写真集")
    w, h = (p.W - 90) / nc, (p.H - 150) / nr
    for i in range(nc * nr):
        g = st.product()
        x, y = 45 + (i % nc) * w, 76 + (i // nc) * h
        b = p.pic(g["img"][0], x, y, w, h, fill=True)
        tw = p.c.stringWidth(g["code"], p.b, 9) + 10
        p.rect(x + 5, y + h - 21, tw, 16, "#111111")
        p.text(x + 10, y + h - 18, g["code"], 9, True, "#ffffff")
        p.add(b, g["code"], {}, g["key"])


def table(p, st, ruled=True):
    """部品表。図・部品番号・名称・個数・材質・備考"""
    r = st.r
    head(p, st, "部品表")
    cols = r.choice([[("図", 78), ("部品番号", 85), ("名称", 165), ("個数", 40), ("材質", 50), ("備考", 87)],
                     [("部品番号", 85), ("図", 78), ("品名", 165), ("数量", 40), ("材質", 50), ("備考", 87)],
                     [("No.", 34), ("図", 78), ("品番", 85), ("部品名", 170), ("個数", 46), ("材質", 92)]])
    n = r.choice([8, 9, 10])
    h, y = (p.H - 170) / n, 78
    if ruled:
        p.rect(45, y, 505, 22, r.choice(["#e6ebf2", "#dddddd", "#ffffff"]), "#444444")
    else:
        p.line(45, y + 22, 550, y + 22, 1.2)
    x = 45
    for a, w in cols:
        p.text(x + w / 2 if ruled else x + 5, y + 6, a, 9, True, align="c" if ruled else "l")
        x += w
    for i in range(n):
        q, y0, x = st.piece(), y + 22 + i * h, 45
        if ruled:
            p.rect(45, y0, 505, h, None, "#444444")
        elif i % 2:
            p.rect(45, y0, 505, h, "#f1f3f6")
        val = {"No.": str(i + 1), "部品番号": q["code"], "品番": q["code"], "名称": q["name"], "品名": q["name"], "部品名": q["name"], "個数": str(q["qty"]), "数量": str(q["qty"]), "材質": q["mat"], "備考": q["note"]}
        b = None
        for a, w in cols:
            if a == "図":
                b = p.pic(q["img"], x + 5, y0 + 4, w - 10, h - 8)
            else:
                t = val[a]
                if a in ("名称", "品名", "部品名"):
                    while p.c.stringWidth(t, p.f, 9) > w - 10:
                        t = t[:-1]
                    q["name"] = t
                p.text(x + 5, y0 + h / 2 - 5, t, 9)
            x += w
        if ruled:
            x = 45
            for a, w in cols[:-1]:
                x += w
                p.line(x, y, x, y0 + h)
        d = {"名称": q["name"], "個数": str(q["qty"]), "材質": q["mat"]}
        if q["note"] and "備考" in dict(cols):
            d["備考"] = q["note"]
        p.add(b, q["code"], d, q["key"])


def drawing(p, st):
    """線画の部品図と、その下の番号"""
    r = st.r
    nc, nr = r.choice([(4, 5), (4, 4), (5, 5)])
    head(p, st, "部品図")
    w, h, i = (p.W - 90) / nc, (p.H - 150) / nr, 0
    while i < nc * nr:
        q = st.piece()
        x, y = 45 + (i % nc) * w, 76 + (i // nc) * h
        b = p.lineart(q["img"], x + 12, y + 6, w - 24, h - 36)
        i += 1
        if b is None:
            continue
        p.text(x + w / 2, y + h - 25, q["code"], 10, True, align="c")
        p.add(b, q["code"], {}, q["key"])


def prose(p, st):
    """文章が中心。図は有るが型番は無い（余計な型番を付けないかを見る）"""
    r = st.r
    head(p, st, "組み立ての前に")
    y = p.body(45, 78, p.W - 90, 7, 9.5)
    for k in range(2):
        g = st.product()
        x = 45 if k % 2 == 0 else 320
        b = p.pic(g["img"][0], x, y + 14, 220, 190)
        p.text(b[0], b[3] + 5, f"図{p.n * 2 + k + 1}　{r.choice(['塗装の見本', '完成した状態', '関節の動き', '付属品の取り付け'])}", 8.5)
        p.body(320 if x == 45 else 45, y + 20, 225, 11, 9.5, r.randint(0, 60))
        p.add(b, "", {}, g["key"])
        y += 235
    p.body(45, y + 10, p.W - 90, 5, 9.5)


def english(p, st):
    """英語の2段組み"""
    r = st.r
    head(p, st, "PRODUCT GUIDE")
    h = (p.H - 150) / 4
    for i in range(8):
        g = st.product()
        x, y = 45 + (i % 2) * 258, 78 + (i // 2) * h
        b = p.pic(g["img"][0], x, y, 105, h - 16)
        for k, t in enumerate([f"Model No. {g['code']}", f"Scale: {g['scale']}", f"Height: {g['height']} mm", f"Weight: {g['weight']} g", f"Price: ${int(g['price'].replace(',', '')) // 150}.00"]):
            p.text(x + 114, y + 6 + k * 15, t, 10 if k == 0 else 9, k == 0)
        p.add(b, g["code"], {"縮尺": g["scale"], "寸法": f"{g['height']}mm", "重量": f"{g['weight']}g", "価格": f"{int(g['price'].replace(',', '')) // 150}.00"}, g["key"])


DEV = {"below": (below, A4), "above": (lambda p, s: below(p, s, True), A4), "spec": (spec, A4), "feature": (feature, A4), "collage": (collage, A4), "ruled": (table, A4), "plain": (lambda p, s: table(p, s, False), A4),
       "drawing": (drawing, A4), "prose": (prose, A4), "english": (english, A4)}


# ---------- 状態 ----------
def broken(src, dst):
    """文字コード表（ToUnicode）を壊す。見た目は同じで、取り出した文字だけが別の字になる"""
    import pypdf
    from pypdf.generic import NameObject, StreamObject
    w = pypdf.PdfWriter(clone_from=str(src))
    for o in list(w._objects):
        if isinstance(o, dict) and o.get("/Type") == "/Font" and "/ToUnicode" in o:
            t = o["/ToUnicode"].get_object().get_data().decode("latin-1")
            t = re.sub(r"(<[0-9A-Fa-f]+>\s*(?:<[0-9A-Fa-f]+>\s*)?)<([0-9A-Fa-f]{4})>(?=\s*[\r\n])", lambda m: f"{m[1]}<{(int(m[2], 16) + 0x0123) & 0xFFFF:04X}>", t)
            t = re.sub(r"\[((?:\s*<[0-9A-Fa-f]{4}>)+)\s*\]", lambda m: "[" + " ".join(f"<{(int(v, 16) + 0x0123) & 0xFFFF:04X}>" for v in re.findall(r"<(\w{4})>", m[1])) + "]", t)
            s = StreamObject()
            s.set_data(t.encode("latin-1"))
            o[NameObject("/ToUnicode")] = w._add_object(s)
    w.write(str(dst))


def scanned(src, dst, seed, rough):
    """紙をスキャンした物に似せる：傾き、紙の色、照明のむら、ぼけ、ざらつき、JPEG の劣化"""
    r = np.random.default_rng(seed)
    d = pdfium.PdfDocument(str(src))
    c = canvas.Canvas(str(dst))
    dpi, q = (130, 38) if rough else (200, 72)
    tilts = []
    for page in d:
        a = page.render(scale=dpi / 72).to_numpy()[:, :, :3][:, :, ::-1].astype(np.float32)
        h, w = a.shape[:2]
        t = float(r.choice([-1, 1]) * (r.uniform(1, 2) if rough else r.uniform(0.2, 0.9)))
        tilts.append(round(t, 3))
        a = cv2.warpAffine(a, cv2.getRotationMatrix2D((w / 2, h / 2), t, 1), (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
        if rough:
            a = cv2.GaussianBlur(a, (0, 0), 0.8)
            yy, xx = np.mgrid[0:h, 0:w]
            a *= (1 - 0.22 * np.clip(xx / w * r.uniform(0, 1) + yy / h * r.uniform(0, 1), 0, 1))[..., None]
        a = a * r.uniform((0.95, 0.94, 0.9), (0.99, 0.98, 0.97)) + r.normal(0, 7 if rough else 4, (h, w, 1))
        b = io.BytesIO()
        Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(b, "JPEG", quality=q)
        b.seek(0)
        c.setPageSize(page.get_size())
        c.drawImage(ImageReader(b), 0, 0, *page.get_size())
        c.showPage()
    c.save()
    return tilts


def build(kinds, a):
    out, src = Path(a.out), Path(a.stock)
    out.mkdir(parents=True, exist_ok=True)
    ft = {n: str(f) for n, f in (("sans", src / "fonts/sans.ttf"), ("sansb", src / "fonts/sansb.ttf"), ("serif", src / "fonts/serif.ttf"), ("serifb", src / "fonts/serifb.ttf"), ("maru", src / "fonts/maru.ttf"), ("marub", src / "fonts/marub.ttf"))}
    for n, f in ft.items():
        pdfmetrics.registerFont(TTFont(n, f))
    for name, (fn, size) in kinds.items():
        if a.only and name not in a.only.split(","):
            continue
        seed = zlib.crc32(f"{name}/{a.seed}".encode())
        for v in range(a.docs):
            st = Stock(src, seed + v)
            fam = st.r.choice(["sans", "sans", "serif", "maru"])
            tag, truth = f"{name}{v + 1}", []
            c = canvas.Canvas(str(out / f"{tag}_digital.pdf"), size)
            for n in range(a.pages):
                fn(Page(c, size, fam, fam + "b", n, truth), st)
                c.showPage()
            c.save()
            broken(out / f"{tag}_digital.pdf", out / f"{tag}_cmap.pdf")
            tilt = {k: scanned(out / f"{tag}_digital.pdf", out / f"{tag}_{k}.pdf", seed + v + n, bool(n)) for n, k in enumerate(("scan", "rough"))}
            (out / f"{tag}.json").write_text(json.dumps(dict(kind=name, code=st.code, font=fam, tilt=tilt, items=truth), ensure_ascii=False), encoding="utf-8")
            print(tag, fam, st.code, st.pcode, len(truth), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stock")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--docs", type=int, default=2, help="種類毎の PDF の数（書体・型番の形・割り付けが変わる）")
    ap.add_argument("--pages", type=int, default=2)
    ap.add_argument("--set", default="dev")
    ap.add_argument("--only")
    a = ap.parse_args()
    if a.set == "dev":
        build(DEV, a)
    else:
        import unseen
        build({"new": unseen.NEW, "new2": unseen.NEW2}[a.set], a)
