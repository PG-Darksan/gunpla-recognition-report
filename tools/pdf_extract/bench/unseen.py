"""調整中に一度も本体（extract.py）へ通していない並べ方。結果を見て本体を直さない事"""
from reportlab.lib.colors import Color

from make import A4, Page, Stock, head

WIDE = (842, 595)


def cards(p: Page, st: Stock):
    """色地のカード。写真と文字の左右が、段毎に入れ替わる"""
    r = st.r
    head(p, st, "オススメ商品")
    n, h = 4, 172
    for i in range(n):
        g, y = st.product(), 78 + i * h
        p.rect(45, y, 505, h - 14, r.choice(["#e8f1fb", "#fdf1e3", "#eaf6ea", "#f6eaf3"]))
        left = i % 2 == 0
        b = p.pic(g["img"][0], 55 if left else 400, y + 10, 140, h - 34)
        x = 215 if left else 62
        p.text(x, y + 14, g["name"], 12, True)
        p.text(x, y + 38, f"商品番号　{g['code']}", 9.5)
        p.text(x, y + 56, f"{g['scale']}スケール／全高{g['height']}mm", 9)
        p.text(x, y + 74, f"希望小売価格　{g['price']}円", 9)
        p.body(x, y + 98, 300, 2, 8.5, r.randint(0, 50))
        p.add(b, g["code"], {"名称": g["name"], "価格": g["price"]}, g["key"])


def spread(p: Page, st: Stock):
    """横向きの見開き。4列2段、番号は小さく、写真の大きさが不揃い"""
    r = st.r
    head(p, st, "ラインアップ")
    for i in range(8):
        g = st.product()
        x, y = 40 + (i % 4) * 192, 78 + (i // 4) * 235
        b = p.pic(g["img"][0], x, y, r.choice([120, 150, 176]), r.choice([140, 165, 180]))
        p.text(x, 78 + (i // 4) * 235 + 186, g["name"][:18], 9, True)
        p.text(x, 78 + (i // 4) * 235 + 200, f"{g['code']}  {g['scale']}  {g['price']}円", 7.5)
        p.add(b, g["code"], {"名称": g["name"][:18], "価格": g["price"]}, g["key"])


def twin(p: Page, st: Stock):
    """部品表が左右に2つ並ぶ。字が小さい"""
    head(p, st, "交換部品一覧")
    n, h = 11, 62
    for s in range(2):
        x0, y = 42 + s * 260, 76
        cols = [("図", 56), ("品番", 58), ("品名", 100), ("数量", 32)]
        p.rect(x0, y, 246, 18, "#dfe5ec", "#555555")
        x = x0
        for a, w in cols:
            p.text(x + w / 2, y + 5, a, 7.5, True, align="c")
            x += w
        for i in range(n):
            q, y0 = st.piece(), y + 18 + i * h
            p.rect(x0, y0, 246, h, None, "#555555")
            t = q["name"]
            while p.c.stringWidth(t, p.f, 7.5) > 94:
                t = t[:-1]
            b = p.pic(q["img"], x0 + 4, y0 + 4, 48, h - 8)
            for x, v in ((x0 + 60, q["code"]), (x0 + 118, t), (x0 + 226, str(q["qty"]))):
                p.text(x, y0 + h / 2 - 4, v, 7.5)
            for x in (56, 114, 214):
                p.line(x0 + x, y, x0 + x, y0 + h, color="#555555")
            p.add(b, q["code"], {"名称": t, "個数": str(q["qty"])}, q["key"])


def poster(p: Page, st: Stock):
    """黒地の宣伝頁。写真の下端に半透明の黒い帯を敷き、白い文字で名前と型番を重ねる"""
    r = st.r
    p.rect(0, 0, p.W, p.H, "#15181d")
    p.text(45, 34, "NEW RELEASE", 20, True, "#ffffff")
    y = 80
    for k, h in enumerate((300, 200, 200)):
        for j in range(1 if k == 0 else 2):
            g = st.product()
            w = 505 if k == 0 else 247
            x = 45 + j * 258
            b = p.pic(g["img"][0], x, y, w, h - 12, fill=True)
            p.c.setFillColor(Color(0, 0, 0, alpha=0.6))  # 文字の下に、半透明の黒い帯
            p.c.rect(x, p.H - y - h + 12, w, 54, fill=1, stroke=0)
            p.c.setFillAlpha(1)
            p.text(x + 12, y + h - 58, g["name"][:18], 12, True, "#ffffff")
            p.text(x + 12, y + h - 38, g["code"], 10, False, "#ffffff")
            p.add(b, g["code"], {"名称": g["name"][:18]}, g["key"])
        y += h


NEW = {"card": (cards, A4), "spread": (spread, WIDE), "twin": (twin, A4), "poster": (poster, A4)}
