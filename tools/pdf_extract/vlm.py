"""画像を見る公開モデル（llama.cpp の llama-server で手元に動かす物）に頁を見せ、写真毎の型番と詳細を答えさせて、規則だけの答えと合わせる。

1. extract.py が見付けた写真に番号の札を付けて、頁の画像に描く（写真が多い頁は分ける）
2. モデルは、札毎に「商品名 | 型番 | 価格 | 仕様」を1行で書く。形は文法で固定する
3. 番号は、頁の文字（PDF の文字か OCR）に有る書き方へ揃える
4. モデルの答え、その番号を位置で写真に結んだ答え、規則だけの答えを比べて決める。割れた物には「要確認」の印を付ける
5. 割れた写真だけ、周りを大きく切り出してもう一度見せ、そこに書いて有る番号の中から選ばせる
"""
import base64
import itertools
import json
import os
import re
import statistics
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter

import cv2
import numpy as np

import catalog

ASK = """This is a page of a product catalogue. The pictures are framed in red, and each frame has a number tag (white digits on red, at a corner of the frame): 1 to {n}.
For every tag, say what the picture shows, then give the product number (model No. / part No. / item code / Ref. / 品番 / 型番 / 注文番号 / 商品コード) printed for that product.
First write one line "Numbers:" with two or three example product numbers of this page and where they are printed (caption below, text beside, heading above, table column ...).
Then write exactly one line per tag: product name as printed (or what the picture shows) | product numbers | price | size or main specification. For example:
#1 CORDLESS DRILL 18V | XX-100, XX-101 | €99.00 | 1.5 kg
#2 QR code | - | - | -
Rules:
- Copy product numbers exactly as printed, without words such as "Ref." in front, including any suffix. If several variants (sizes, colours) share one picture, list all of their numbers.
- The number may stand below, beside or above the picture, in the text block of the product, or in a table of the same section. If the caption is only a part name (such as "lid"), a colour or a pattern, look the number up in the table of that section.
- Several pictures can belong to the same product: give each of them the number, also when another tag already has it. Every photo or drawing of a product needs its number.
- Sizes, dimensions, prices, ratings, dates, JAN codes, image reference codes and page numbers are not product numbers.
- Write "-" for the number only if the frame is a logo, icon, chart, colour sample or decoration, or if the page has no number for that product."""
AGAIN = """This is a part of a product catalogue page. {n} picture(s) are framed in red with a number tag (white digits on red, at a corner of the frame).
For every tag write one line: what thing the picture shows (kind of object, colour, shape - not the text printed around it) | the product name or heading printed for exactly this thing | the product number(s) of that product.
Choose the product numbers only from this list of numbers printed here: {codes}.
Follow the layout of the page: the text block of a product stands next to its picture, usually on the same side for all products of the page. If numbered marks such as (1) or colours tell the pictures apart, use them to pick the right row of the table. If several variants share the picture, list their numbers, but never the numbers of other products. Write "-" for the number if the picture is not a product."""
MOST, TOP, LOW = 36, 2.2e6, 0.8e6  # 1枚に付ける札の数、1枚の画素数の上限と下限
DASH = "‐‑‒–—―−ー－-"
ALIKE = str.maketrans("OQIL|SBZ", "00111582")


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def lap(p, q):
    return max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))


def key(t):
    return re.sub(rf"[\s{DASH}]", "", unicodedata.normalize("NFKC", str(t))).upper()


def grammar(n):
    return ('root ::= "Numbers: " [^\\n]{1,160} "\\n" ' + " ".join(f'"#{i} " l' for i in range(1, n + 1))
            + '\nl ::= [^ |\\n-] [^|\\n]{0,59} " | " ("-" | w (", " w){0,59}) " | " [^|\\n]{1,20} " | " [^|\\n]{1,40} "\\n"\nw ::= [^ ,|\\n-] [^,|\\n]{0,34}')


def choice(n, codes):
    return ("root ::= " + " ".join(f'"#{i} " l' for i in range(1, n + 1)) + '\nl ::= [A-Za-z] [^|#0-9\\n]{2,79} " | " [^|#\\n]{1,80} " | " ("-" | w (", " w){0,11}) "\\n"\nw ::= '
            + " | ".join(json.dumps(c, ensure_ascii=False) for c in codes))


# ---- 頁に札を付ける -------------------------------------------------------

def dropped(p):
    """札を付けない図。大きい写真の近くに有る小さい写真は、埋め込み画像なら残す（番号が無ければ、モデルが「-」と答える）"""
    W, H = p["size"]
    full, base = catalog.minor(p), catalog.minor(p, near=False)
    tiny = lambda b: area(b) < 0.0012 * W * H or min(b[2] - b[0], b[3] - b[1]) < 0.022 * H
    return base | {i for i in full - base if p["figs"][i][2] != "埋め込み" or tiny(p["figs"][i][0])}


def order(p, ids):
    """読む順（上の段から、段の中は左から）"""
    box = lambda i: p["figs"][i][0]
    mid = lambda i: (box(i)[1] + box(i)[3]) / 2
    high = lambda i: box(i)[3] - box(i)[1]
    rows = []
    for i in sorted(ids, key=mid):
        r = next((r for r in rows if abs(statistics.mean(map(mid, r)) - mid(i)) < 0.35 * min(high(i), min(map(high, r)))), None)
        r.append(i) if r else rows.append([i])
    return [i for r in rows for i in sorted(r, key=lambda i: tuple(box(i)))]


def digits(lines):
    """数字の有る行の、小さい方の文字の高さ"""
    h = sorted(r["box"][3] - r["box"][1] for r in lines if re.search(r"\d", r["text"]))
    return max(1, h[len(h) // 4]) if h else 16


def tiles(p, ids):
    """[(切り出す範囲, 図の番号)]。写真も文字の行も切らない所で分ける"""
    W, H = p["size"]
    need = min(1, 10 / digits(p["lines"])) ** 2

    def go(box, ids):
        w, t = box[2] - box[0], box[3] - box[1]
        if len(ids) < 2 or len(ids) <= MOST and need * w * t <= 1.6 * TOP:
            return [(box, ids)]
        a = 0 if w > 1.15 * t else 1
        lo, hi, best = box[a], box[a + 2], None
        f = {i: p["figs"][i][0] for i in ids}
        for i in range(30, 71, 2):
            c = lo + (hi - lo) * i / 100
            cut = 8 * sum(b[a] < c < b[a + 2] for b in f.values()) + sum(r["box"][a] < c < r["box"][a + 2] for r in p["lines"] if lap(r["box"], box))
            n = sum((b[a] + b[a + 2]) / 2 < c for b in f.values())
            v = (cut + 12 * abs(n / len(ids) - 0.5) + 0.05 * abs(i - 50), c)
            if 0 < n < len(ids) and (best is None or v < best):
                best = v
        if not best:
            return [(box, ids)]
        c, m = best[1], 0.03 * (hi - lo)
        one = [i for i in ids if (f[i][a] + f[i][a + 2]) / 2 < c]
        two = [i for i in ids if i not in one]
        p1, p2 = list(box), list(box)
        p1[a + 2] = min(hi, max([c + m] + [f[i][a + 2] + 4 for i in one]))
        p2[a] = max(lo, min([c - m] + [f[i][a] - 4 for i in two]))
        return go(p1, one) + go(p2, two)
    return go([0, 0, W, H], ids)


def draw(p, box, ids):
    """切り出した範囲に、赤い枠と番号の札を描く"""
    x0, y0, x1, y1 = [int(max(0, v)) for v in box]
    im = p["im"][y0:y1, x0:x1]
    lines = [r for r in p["lines"] if lap(r["box"], box)]
    px = max(LOW, min(TOP, area(box) * min(1, 10 / digits(lines)) ** 2))
    s = min(1, (px / (im.shape[0] * im.shape[1])) ** 0.5)
    a = np.ascontiguousarray(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else im.copy())
    put = lambda b: [(b[0] - x0) * s, (b[1] - y0) * s, (b[2] - x0) * s, (b[3] - y0) * s]
    text, figs, used = [put(r["box"]) for r in lines], [put(p["figs"][i][0]) for i in ids], []
    for n, f in enumerate(figs, 1):
        q = [int(v) for v in f]
        cv2.rectangle(a, (q[0], q[1]), (q[2], q[3]), (230, 0, 0), 2)
        (w, h), _ = cv2.getTextSize(str(n), cv2.FONT_HERSHEY_DUPLEX, 0.7, 1)
        w, h = w + 8, h + 9
        spots = [(q[0], q[1]), (q[2] - w, q[1]), (q[0], q[3] - h), (q[2] - w, q[3] - h)]
        small = w * h > 0.12 * area(q)
        if small:  # 小さい写真は、札を枠の外へ
            spots += [(q[0], q[1] - h), (q[2] - w, q[1] - h), (q[0] - w, q[1]), (q[2], q[1]), (q[0], q[3]), (q[2] - w, q[3])]

        def bad(c):  # 文字も隣の写真も、なるべく隠さない
            z = (c[0], c[1], c[0] + w, c[1] + h)
            out = c[0] < 0 or c[1] < 0 or z[2] > a.shape[1] or z[3] > a.shape[0]
            return sum(lap(z, t) for t in text) + (0.7 * lap(z, q) if small else 0) + 1.5 * sum(lap(z, g) for i, g in enumerate(figs, 1) if i != n) + 1.5 * sum(lap(z, u) for u in used) + 1e6 * out
        x, y = min(spots, key=bad)
        used.append((x, y, x + w, y + h))
        cv2.rectangle(a, (x, y), (x + w, y + h), (230, 0, 0), -1)
        cv2.putText(a, str(n), (x + 4, y + h - 5), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    return a


# ---- モデルに聞く ---------------------------------------------------------

def ask(url, im, n, codes=None):
    """codes を渡すと、その中から選ばせる（2度目の質問）"""
    png = base64.b64encode(cv2.imencode(".png", im[:, :, ::-1])[1].tobytes()).decode()
    text, rule, room = (AGAIN.format(n=n, codes=", ".join(codes)), choice(n, codes), 160 * n + 100) if codes else (ASK.format(n=n), grammar(n), 150 * n + 900)
    body = dict(messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/png;base64," + png)), dict(type="text", text=text)])],
                temperature=0, max_tokens=room, grammar=rule)
    q = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for left in range(120, -1, -1):
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(q, timeout=3600) as r:  # 手元のサーバーなので、プロキシを通さない
                return json.load(r)["choices"][0]["message"].get("content") or ""
        except urllib.error.HTTPError as e:
            if e.code != 503 or not left:
                raise
            time.sleep(5)  # 重みを読み込んでいる間は待つ


def parse(text):
    """{札の番号: 答え}"""
    out, tidy = {}, lambda v: v.strip(" -|")
    for m in re.finditer(r"^#(\d+) (.*)$", text, re.M):
        q = [v.strip() for v in m[2].split(" | ")]
        if len(q) >= 4:
            out[int(m[1])] = dict(codes=[] if q[1] == "-" else [c.strip() for c in q[1].split(",")], name=tidy(q[0]), price=tidy(q[2]), spec=tidy(q[3]))
    return out


def see(p, url):
    """{図の番号: 答え}"""
    ids = [i for i in range(len(p["figs"])) if i not in dropped(p)]
    out = {}
    for box, part in tiles(p, ids) if ids else []:
        part = order(p, part)
        a = parse(ask(url, draw(p, box, part), len(part)))
        out.update({i: a[n] for n, i in enumerate(part, 1) if n in a})
    return out


# ---- 答えを合わせる -------------------------------------------------------

LABEL = re.compile(r"^(?:(?:SKU|R[ée]f|Art|Artikel|Article|Bestell|Cat|Catalog|Item|Part|Model|Order|Product|Stock|Style|P/N)\b\.?(?:[\s-]*(?:No|Nr|Nummer|Number|Code)\b)?|No|Nr|Nummer|Number|Code|#)(?:\s*[#:.]+\s*|\s+)(?=\S*\d)|^(?:品番|型番|商品コード|注文番号)[\s:]*(?=\S*\d)|^#(?=\d)", re.I)


def tidy(c):
    """「Réf. 6010」「SKU# 400128」「Art.-Nr. 290058」「JS-JF-20-T（3個入り）」→ 番号だけ"""
    c = unicodedata.normalize("NFKC", str(c)).strip(" ★☆※◆◇▲△▼▽●")
    c = LABEL.sub("", c)
    return re.sub(r"\s*\([^()]*(?:個|入|本|枚|組|セット|pcs|pack|set)[^()]*\)$", "", c, flags=re.I).strip(" ,;")


def form(t):
    """番号の書き方（英字・数字・記号の並び）"""
    return re.sub(r"9+", "9", catalog.kind(t))


def width(t):
    """桁数まで見た、番号の書き方（RP15070OAK → A99999A）"""
    return re.sub(r"[A-Z]+", "A", re.sub(r"\d", "9", key(t)))


def writing(p):
    """文字認識で読んだ頁の、番号の書き方の数。PDF の文字を使った頁は None（字は必ず正しい）"""
    return Counter(width(q[4]) for q in cells(p) if re.search(r"\d", q[4])) if p["how"].startswith("OCR") else None


def snap(code, lines, taken=(), ocr=None):
    """頁の文字の中に同じ番号が有れば、そのまま。1字違いなら頁の書き方に直す。(番号, 頁に有ったか)
    ocr = writing()。文字認識の読み違い（RP15O81、RP15550Pe）と、モデルの読み違いのどちらかは、頁に多い書き方で決める"""
    def pick(w):
        return code if ocr is not None and (ocr[width(code)], code.upper() == code) > (ocr[width(w)] - (width(w) != width(code)), w.upper() == w) else w
    k, words = key(code), []
    if not k:
        return "", False
    part = re.compile(r"(?<![A-Za-z0-9])" + rf"[\s{DASH}]*".join(map(re.escape, k)) + r"([A-Za-z0-9]*)", re.I)
    tail = [m for r in lines for m in part.finditer(unicodedata.normalize("NFKC", r["text"]))]
    longer = {m[0] for m in tail}
    if len(k) >= 6 and len(longer) == 1 and all(0 < len(m[1]) < 3 for m in tail):  # 頁には、終わりに1〜2字付いた物しか無い（BR → BRS）
        return longer.pop(), True
    cut = lambda m: bool(m[1]) and (m[1][0].isalpha() and k[-1].isalpha() or m[1][0].isdigit() and k[-1].isdigit())
    inner = bool(tail) and all(map(cut, tail))  # 頁に有るのは、もっと長い番号の途中まで（KCSBKM の KCSB）
    alike = {m[0] for m in tail if not m[1] and m[0].upper() == code.upper()}
    if ocr is None and len(alike) == 1:  # 大文字と小文字は、頁の書き方に揃える
        code = alike.pop()
    for r in lines:
        t = unicodedata.normalize("NFKC", r["text"])
        if k in key(t) and not inner:
            return code, True
        words += re.findall(r"[A-Za-z0-9][A-Za-z0-9./_()+□○◯-]*", t)
    words = [w for w in dict.fromkeys(words) if key(w) not in taken]
    same = [w for w in words if len(key(w)) == len(k) and re.search(r"\d", w)]
    e = [w for w in same if key(w).translate(ALIKE) == k.translate(ALIKE)]
    if e:
        return pick(e[0]), True
    e = [w for w in same if sum(a != b for a, b in zip(key(w), k)) == 1] if len(k) >= 5 else []
    if not e and len(k) >= 5:  # 1字の抜けや余り
        less = lambda a, b: any(b[:i] + b[i + 1:] == a for i in range(len(b)))
        e = [w for w in words if re.search(r"\d", w) and (len(key(w)) == len(k) + 1 and less(k, key(w)) or len(key(w)) == len(k) - 1 and less(key(w), k))]
    if not e and len(k) >= 6:  # 隣の字の入れ替わりなど、2字違い。候補が1つの時だけ
        e = [w for w in same if form(w) == form(code) and sum(a != b for a, b in zip(key(w), k)) == 2]
        e = [w for w in e if sorted(key(w)) == sorted(k)] or e
    return (pick(e[0]), True) if len(e) == 1 else (code, False)


def codelike(c):
    if re.fullmatch(r"AC/?DC|DC/?AC|LED|USB|QR|NEW|SALE|N/A|TBD|PVC|ABS|NPT|SAE|ANSI|OSHA", c, re.I):  # 電気や材料の略語
        return False
    if re.search(r"登録|特許|実用新案|[Pp]at(?:ent|\.)|[xX]{3}|\d\s*[~〜～].*\d|^[£$€¥￥]|\d円|^(?:Seite|page|pg\.?|p\.|S\.|頁|P)\s*\d{1,3}$", c):  # 権利の番号、「AE32008-xxx」の様な見本の書き方、「1~9」の様な範囲、値段
        return False
    return bool(re.search(r"\d", c) or re.fullmatch(r"[A-Z][A-Z0-9/-]{1,11}", c))


PAPER = re.compile(r"(?:認定|認証|登録|届出|承認|許可|特許)(?:番号|No\.?)|\b(?:patent|certificate|approval|file) (?:no\.?|number)", re.I)


def papers(lines):
    """認定番号や特許の番号（「不燃認定番号」の見出しの右に並ぶ物、同じ行に書いて有る物）"""
    out, mid = set(), lambda r: (r["box"][1] + r["box"][3]) / 2
    for r in lines:
        if not PAPER.search(r["text"]):
            continue
        h, x = r["box"][3] - r["box"][1], r["box"][2]
        near = [r["text"]]
        for q in sorted((q for q in lines if q is not r and abs(mid(q) - mid(r)) < 0.7 * h and q["box"][0] >= r["box"][2] - 2), key=lambda q: q["box"][0]):
            if q["box"][0] - x > 12 * h:
                break
            near.append(q["text"])
            x = q["box"][2]
        out |= {key(w) for t in near for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9./_-]*", t) if re.search(r"\d{3}", w)}
    return out


def pieces(c, lines):
    """隣に並んだ別の番号や印までつなげて答えた物を分ける。「MHER-91 AE14085」→ 2つの番号、「820243096 A C D」→ 番号だけ"""
    w = c.split()
    if len(w) < 2:
        return [c]
    has = lambda v: any(re.search(rf"(?<![A-Z0-9]){re.escape(key(v))}(?![A-Z0-9])", key(t)) for r in lines for t in [r["text"], *r["text"].split()])
    good = lambda v: bool(re.search(r"\d", v)) and len(key(v)) > (2 if re.search(r"[A-Z]", v) else 3) and codelike(v) and not catalog.MEASURE.match(v) and has(v)
    whole = [r["text"] for r in lines if key(c) in key(r["text"])]
    if all(re.fullmatch(r"[A-Z]\*?", v) for v in w[1:]) and good(w[0]):  # 後ろの1字は、対応機種などの印。同じ書き方の番号が、印無しでも書いて有る頁に限る
        if not whole or any(form(r["text"].strip()) == form(w[0]) for r in lines):
            return [w[0]]
    if not whole and re.search(r"\d", w[0]) and any(map(good, w[1:])):
        return [v for v in w if good(v) or re.search(r"[A-Z].*\d", v) and codelike(v) and not catalog.MEASURE.match(v)]
    return [c]


def shifted(j, lines):
    """商品名の中の区切り（Navata | 16 W DC）で欄が1つずれ、番号が価格の欄に入った答えを戻す"""
    word = lambda t: [c.strip() for c in t.split(",") if c.strip()]
    solid = lambda c: " " not in c and len(key(c)) > 3 and bool(re.search(r"\d", c)) and codelike(c) and not re.search(r"[£$€¥￥円]|\d[.]\d\d$", c) and any(key(c) in map(key, r["text"].split()) for r in lines)
    c = word(j["price"])
    if c and all(map(solid, c)) and not any(solid(tidy(v)) for v in j["codes"]):
        return {**j, "name": " ".join([j["name"], *j["codes"]]), "codes": c, "price": ""}
    return j


def item(j, lines, taken=(), ocr=None):
    """モデルの1行を、番号の表記を揃えた形にする"""
    ban, j = papers(lines), shifted(j, lines)
    split = [w for c in j["codes"] for w in ([c] if not re.search(r"\s[/／・]\s", c) or not all(re.search(r"\d", w) for w in re.split(r"\s[/／・]\s", c)) else re.split(r"\s[/／・]\s", c))]  # 「52436 / 52437」
    split = [c for c in split if not re.fullmatch(r"0?\.\d+|\d{1,2}\.\d{3}", tidy(c))]  # 寸法（0.625、1.125）
    split = [v for c in split for v in pieces(tidy(c), lines)]
    z = [snap(tidy(c), lines, taken, ocr) for c in split]
    z = [c if codelike(c[0]) else snap(re.match(r"[A-Z0-9/-]*", c[0])[0], lines, taken, ocr) for c in z if c[0]]  # 「DF/DH(大容量)」→ DF/DH
    z = [c for c in z if c[0] and codelike(c[0]) and key(c[0]) not in ban]
    cs = list(dict.fromkeys(c for c, _ in z))
    k = key(j["name"])
    first = [c for c in cs if re.search(rf"(?<![A-Z0-9]){re.escape(key(c))}(?![A-Z0-9])", k)] or [c for c in cs if len(key(c)) > 3 and re.sub(r"\(.*?\)", "", key(c)) in k]
    if len(cs) > 1 and first:  # 商品名の中に番号が書いて有る物を先頭に
        cs = first[:1] + [c for c in cs if c != first[0]]
    return dict(codes=cs, read={c for c, ok in z if ok}, exact=[c for c, (d, ok) in zip(map(tidy, split), [snap(tidy(c), lines, taken, ocr) for c in split]) if ok and key(c) == key(d)], name=j["name"], price=j["price"], spec=j["spec"], lost=bool(j["codes"]) and not cs)


def same(a, b):
    """同じ番号か（括弧書きや、間に入った色名だけの違いは同じと見る）"""
    a, b, s = key(a), key(b), lambda t: re.sub(r"\(.*?\)|[^\x00-\x7f]", "", t)
    return a == b or (len(s(a)) > 2 and s(a) == s(b))


def headed(p):
    """「品番」「Part No.」等の見出しが付いた番号"""
    out = {}
    for i in catalog.labelled(p["lines"]):
        v = catalog.value(p["lines"][i])
        if v and (re.search(r"\d", v[0]) and (len(v[0]) > 3 or not v[0].isdigit()) or re.fullmatch(r"[A-Z][A-Z0-9/-]{2,}", v[0])):
            out[key(v[0])] = (v[0], v[1], i)
    return out


DIM = re.compile(r"\b(?:lengths?|widths?|heights?|depths?|thickness|span|size|dia|diameter|weight|qty|quantity|pack|kpa|psig?|p\.s\.i(?:\.g)?|bar|volts?|amps?|watts?|mm|cm|inch(?:es)?|lbs?|kgs?|oz|rpm|capacity|range|pressure|opening|travel|price|länge|breite|höhe|gewicht|largeur|hauteur|longueur|poids|peso|medida|largo|ancho|alto)\b|長さ|高さ|奥行|直径|厚さ|重量|質量|入数|価格|寸法", re.I)


def sizes(p):
    """「Length」「KPA」等の見出しの下に並ぶ数（番号ではない）"""
    out, num = set(), re.compile(r"[\d.,/-]{1,7}")
    for i, r in enumerate(p["lines"]):
        t, b = r["text"].strip(), r["box"]
        if num.fullmatch(t):
            up = [q for q in p["lines"] if q["box"][0] < b[2] and q["box"][2] > b[0] and 0 < b[1] - q["box"][1] < 14 * (b[3] - b[1]) and not num.fullmatch(q["text"].strip())]
            top = max(up, key=lambda q: q["box"][1], default=None)
            if top and DIM.search(top["text"]) and not catalog.is_head(top["text"]):
                out.add(i)
    return out


def caption(p, box, cs):
    """幾つも番号が有る時、写真のすぐ下（上）に1つだけ書いて有る番号（メーカーの略号が前に付いた物も）を先頭にする"""
    H, know = p["size"][1], {key(c): c for c in cs if len(key(c)) > 3}
    hit = []
    for r in p["lines"]:
        b, k = r["box"], key(r["text"])
        gap = b[1] - box[3] if b[1] >= box[3] - 4 else box[1] - b[3]
        if -4 <= gap < 0.035 * H and b[0] < box[2] and b[2] > box[0] and " " not in r["text"].strip():
            c = next((c for n, c in sorted(know.items(), key=lambda q: -len(q[0])) if k == n or re.fullmatch(r"[A-Z]{2,6}" + re.escape(n), k)), None)
            if c:
                hit.append(c)
    return [hit[0]] + [c for c in cs if c != hit[0]] if len(set(hit)) == 1 and cs[0] != hit[0] else cs


def spots(p, codes, kinds):
    """番号が頁のどこに書いて有るか：モデルが挙げた番号と、同じ書き方の語"""
    out, want, no = [], {key(c): c for c in codes}, sizes(p)
    for i, r in enumerate(p["lines"]):
        if i in no:
            continue
        b, t, done = r["box"], r["text"], []
        n = max(1, len(t))
        for k, c in sorted(want.items(), key=lambda q: -len(q[0])):
            m = re.search(r"(?<![A-Za-z0-9])" + rf"[\s{DASH}]*".join(map(re.escape, k)) + r"(?![A-Za-z0-9])", t, re.I)
            if m and not any(a < m.end() and m.start() < e for a, e in done):
                done.append(m.span())
                out.append(dict(t=c, b=[b[0] + (b[2] - b[0]) * m.start() / n, b[1], b[0] + (b[2] - b[0]) * m.end() / n, b[3]], i=i, whole=len(m[0]) > 0.6 * n, head=None, inside=False, k=catalog.kind(c), w=1.0))
        for w, q, whole in catalog.words(r):
            if catalog.kind(w) in kinds and not catalog.MEASURE.match(w) and key(w) not in want and not any(o["i"] == i for o in out):
                out.append(dict(t=w, b=q, i=i, whole=whole, head=None, inside=False, k=catalog.kind(w), w=0.7))
    return out


def table_row(p, code):
    """番号が表に載っていれば、同じ行の他の欄（列の見出しが読めれば「見出し=値」）"""
    k, W, best = key(code), p["size"][0], []
    for r in p["lines"]:
        t = r["text"].split()
        own = next((i for i, w in enumerate(t) if key(w).lstrip("(■●▲◆") == k), None)
        if own is None:
            continue
        b, h = r["box"], r["box"][3] - r["box"][1]
        level = [q for q in p["lines"] if q is not r and min(q["box"][3], b[3]) - max(q["box"][1], b[1]) > 0.55 * min(h, q["box"][3] - q["box"][1]) and 0.5 < (q["box"][3] - q["box"][1]) / h < 2]
        n = max(1, len(r["text"]))
        cells, x = [dict(text=w, box=[b[0] + (b[2] - b[0]) * r["text"].find(w) / n, b[1], b[0] + (b[2] - b[0]) * (r["text"].find(w) + len(w)) / n, b[3]]) for w in t[own + 1:]], b[2]
        for q in sorted((q for q in level if q["box"][0] >= b[2] - 2), key=lambda q: q["box"][0]):
            if q["box"][0] - x > 0.13 * W or re.search(r"[A-Za-z-]", code) and any(catalog.kind(w) == catalog.kind(code) for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9./-]*", q["text"])):  # 離れ過ぎた物、隣の番号の手前まで
                break
            cells.append(q)
            x = q["box"][2]
        if len(cells) > len(best) and sum(bool(re.search(r"\d", q["text"])) for q in cells) >= 1:
            best = cells
    out = []
    for q in best if len(best) >= 2 else []:
        x = (q["box"][0] + q["box"][2]) / 2
        up = [u for u in p["lines"] if u["box"][0] - 6 <= x <= u["box"][2] + 6 and 0 < q["box"][1] - u["box"][1] < 0.35 * p["size"][1]]
        t = min((u for u in up if catalog.is_other(u["text"])), key=lambda u: q["box"][1] - u["box"][1], default=None)
        out.append((t["text"].strip() + "=" if t else "") + q["text"].strip())
    return " / ".join(out)


def words_near(p, box, code, others, most=14):
    """写真に一番近い所に書いて有る番号から、上下に続く文章（説明や仕様）を集める"""
    k = key(code)
    has = lambda r, c: re.search(rf"(?<![A-Z0-9]){re.escape(c)}(?![A-Z0-9])", unicodedata.normalize("NFKC", re.sub(rf"[{DASH}]", "", r["text"])).upper())
    at = [r for r in p["lines"] if has(r, k)]
    if not at:
        return []
    far = lambda r: max(r["box"][0] - box[2], box[0] - r["box"][2], 0) + max(r["box"][1] - box[3], box[1] - r["box"][3], 0)
    got = [min(at, key=far)]
    rest = [r for r in p["lines"] if r is not got[0] and not any(has(r, c) for c in others)]
    while len(got) < most:
        def gap(r):
            q = min(got, key=lambda g: max(r["box"][1] - g["box"][3], g["box"][1] - r["box"][3], 0) + 1e3 * (min(r["box"][2], g["box"][2]) <= max(r["box"][0], g["box"][0])))
            wide = min(r["box"][2], q["box"][2]) - max(r["box"][0], q["box"][0])
            return max(r["box"][1] - q["box"][3], q["box"][1] - r["box"][3], 0) if wide > 0.3 * min(r["box"][2] - r["box"][0], q["box"][2] - q["box"][0]) else 1e9
        r = min(rest, key=gap, default=None)
        if r is None or gap(r) > 1.6 * (got[0]["box"][3] - got[0]["box"][1]):
            break
        got.append(r)
        rest = [q for q in rest if q is not r]
    return [r["text"] for r in sorted(got, key=lambda r: (r["box"][1], r["box"][0])) if re.search(r"\w", re.sub(rf"[{DASH}]", "", r["text"]))]


def by_name(p, box, name, codes):
    """写真の下に部品の呼び名（共のせ蓋）しか無い時に、表の「番号＋呼び名」（NU-230共蓋）を探す"""
    plain = lambda t: re.sub(r"[\s・、。()]", "", unicodedata.normalize("NFKC", t)).upper()
    n, hit = plain(name), []
    known = sorted({key(c) for c in codes}, key=len, reverse=True)
    fits = lambda t: t in n if t.isascii() else set(t) <= set(n)  # 日本語は語順が変わるので、字が揃っているかで見る（蓋（透明） = 透明蓋）
    for r in p["lines"]:
        for w in r["text"].split():
            k = key(w)
            c = next((c for c in known if len(c) > 2 and k.startswith(re.sub(r"\(.*?\)", "", c))), None)
            rest = plain(re.sub(r"\(.*?\)", "", k[len(re.sub(r"\(.*?\)", "", c)):])) if c else ""
            if len(rest) >= 2 and re.fullmatch(r"[^\W\d_]+", rest) and fits(rest):
                hit.append((r["box"][1], r["box"][3], w))
    runs = []
    for y0, y1, w in sorted(hit):  # 同じ表の中の続きを1まとまりにして、写真に一番近い物を採る
        if runs and y0 - runs[-1][-1][1] < 3.5 * (y1 - y0) and w[-2:] == runs[-1][0][2][-2:]:
            runs[-1].append((y0, y1, w))
        else:
            runs.append([(y0, y1, w)])
    best = min(runs, key=lambda g: max(g[0][0] - box[3], box[1] - g[-1][1], 0), default=[])
    return [w for *_, w in best]


def variants(p, cs, others):
    """「NUB35W」の色違い「NUB35W-S」の様に、後ろに枝番が付いただけの番号が頁に有れば足す"""
    block, out = {key(c) for c in others}, list(cs)
    for c in cs:
        if len(key(c)) < 4:
            continue
        for r in p["lines"]:
            for m in re.finditer(rf"(?<![A-Za-z0-9.-]){re.escape(c)}-[A-Za-z0-9]{{1,3}}(?![A-Za-z0-9-])", r["text"]):
                if key(m[0]) not in block and m[0] not in out:
                    out.append(m[0])
    return out


CELL = re.compile(r"(?:[A-Z]{2,6} (?=\d))?[A-Za-z0-9□○◯][A-Za-z0-9□○◯./_-]*(?:\([A-Za-z0-9]+\))?")


def cells(p):
    """頁の番号らしい語と位置 [(左, 上, 右, 下, 語)]"""
    out = []
    for r in p["lines"]:
        t, b = r["text"], r["box"]
        n = max(1, len(t))
        for m in CELL.finditer(t):
            if len(m[0]) > 2:
                out.append((b[0] + (b[2] - b[0]) * m.start() / n, b[1], b[0] + (b[2] - b[0]) * m.end() / n, b[3], m[0]))
    return out


def extend(p, cs, others):
    """番号が縦に並ぶ表なら、同じ列で途切れずに続く番号も足す（長い一覧は、モデルが途中で書くのをやめる）。
    1つしか挙げていない時は、前半が同じ字の番号だけで続いていて、別の図の番号が混ざらない列に限る"""
    plain = lambda t: re.sub(r"[□○◯]", "9", t).replace(" ", "")
    shape = lambda t: (form(plain(t)), len(re.split(r"[./_-]", plain(t))[0]))
    bare = lambda t: key(t).rstrip("\"”″'’")
    mine, block = {bare(c) for c in cs}, {bare(c) for c in others}
    word = any(not re.search(r"\d", c) for c in cs)  # 数字の無い番号（LPB、LPS）
    c = [q for q in cells(p) if re.search(r"\d", q[4]) or word and re.fullmatch(r"[A-Z][A-Z0-9/-]{1,15}", q[4])]
    head = {i for i in catalog.labelled(p["lines"])}
    top = [p["lines"][i]["box"] for i in head]
    under = lambda q: any(b[1] == q[1] and b[0] - 1 <= q[0] <= b[2] + 1 for b in top)  # 「Part Number」等の見出しの下
    kin = lambda t: any(shape(t) == shape(x) or word and under_any(t) for x in cs)
    under_any = lambda t: any(q[4] == t and under(q) for q in c)
    near = lambda a, b: min(abs(a[0] - b[0]), abs(a[2] - b[2]), abs(a[0] + a[2] - b[0] - b[2]) / 2) < 0.45 * (a[3] - a[1])
    head_of = lambda a, b: len(os.path.commonprefix([bare(a), bare(b)]))
    root = lambda t: any(head_of(t, x) >= max(2, 0.45 * min(len(bare(t)), len(bare(x)))) for x in cs)
    start = [q for q in c if bare(q[4]) in mine]
    if not start:
        return cs
    c = [q for q in c if bare(q[4]) in mine or kin(q[4])]
    many = sum(any(bare(q[4]) == k for q in c) for k in mine) > 1
    out = list(cs)
    for a in start:
        gaps = [abs(b[1] - a[1]) for b in c if near(a, b) and 0.6 * (a[3] - a[1]) < abs(b[1] - a[1]) < 4 * (a[3] - a[1])]
        if not gaps:
            continue
        step, run, todo = min(gaps), [a], [a]
        while todo:
            q = todo.pop()
            more = [b for b in c if b not in run and near(q, b) and 0 < abs(b[1] - q[1]) < 1.6 * step and (bare(b[4]) not in block or not many)]
            run += more
            todo += more
        got = {bare(q[4]) for q in run}
        if not many and (len(got) < 2 or got & block or step > 2.8 * (a[3] - a[1]) or not all(root(q[4]) for q in run) or not (under(a) or priced(p, run))):
            continue
        for q in sorted(run, key=lambda q: q[1]):
            if bare(q[4]) not in mine and bare(q[4]) not in block:
                mine.add(bare(q[4]))
                out.append(q[4])
    return out


def whole_table(p, rows):
    """「品番」等の見出しの下に並ぶ番号が、どれも1つの図の物か、まだどの図の物でもない時は、残りもその図の物とする（表の途中に小見出しが挟まって、列が途切れる物）"""
    by, out = {}, {}
    for i, h in catalog.labelled(p["lines"]).items():
        v = catalog.value(p["lines"][i])
        if v and i != h:
            by.setdefault(h, []).append(v[0])
    has = {i: {key(c) for c in v["codes"]} for i, v in rows.items()}
    for h, col in by.items():
        own = [i for i, k in has.items() if k & {key(c) for c in col}]
        free = [c for c in dict.fromkeys(col) if not any(key(c) in k for k in has.values())]
        if not free or len(free) > 2 or not own or any(has[i] != has[own[0]] for i in own):
            continue
        kin = [c for c in col if key(c) in has[own[0]]]
        if all(any(len(os.path.commonprefix([key(c), key(k)])) >= 2 and re.sub(r"9", "", form(c)) == re.sub(r"9", "", form(k)) and abs(len(key(c)) - len(key(k))) < 4 for k in kin) for c in free):
            for i in own:
                out.setdefault(i, []).extend(free)
    return out


def priced(p, run):
    """番号の列の右に、行毎に値（価格や寸法）が並んでいるか"""
    hit = sum(any(r["box"][0] >= q[2] - 2 and abs(r["box"][1] + r["box"][3] - q[1] - q[3]) < q[3] - q[1] and re.search(r"\d", r["text"]) for r in p["lines"]) for q in run)
    return hit >= 0.8 * len(run)


def beside(p, codes):
    """写真と番号が1対1に決まる物 → {図の番号: 番号}。写真の枠の中に番号が1つだけ書いて有る物と、一覧表の行（縦に並んだ写真の、どれにも同じ列の番号が1つずつ有る）"""
    want = {key(c): c for c in codes if len(key(c)) > 2}
    figs, out = [f[0] for f in p["figs"]], {}
    use = [i for i in range(len(figs)) if i not in dropped(p)]
    c = []
    for r in p["lines"]:
        k = key(tidy(r["text"]))
        hit = k if k in want else next((key(w) for w in r["text"].split() if key(w) in want), None)
        if hit:
            c.append((r["box"], want[hit], k == hit))
    mid = lambda b, a: (b[a] + b[a + 2]) / 2
    for i in use:
        f = figs[i]
        own = {t for b, t, whole in c if whole and f[0] < mid(b, 0) < f[2] and f[1] < mid(b, 1) < f[3]}
        if len(own) == 1 and sum(t in own for _, t, _ in c) > 1 and not any(j != i and lap(figs[j], f) > 0.3 * min(area(f), area(figs[j])) for j in use):
            out[i] = own.pop()
    left = set(use)
    while left:
        i = left.pop()
        team = [i] + [j for j in left if abs(mid(figs[j], 0) - mid(figs[i], 0)) < 0.02 * p["size"][0]]
        left -= set(team)
        if len(team) < 4:
            continue
        for x in {round(b[0] / 8) for b, *_ in c}:
            col = [(b, t) for b, t, _ in c if abs(b[0] - 8 * x) < 9]
            got = {j: [t for b, t in col if figs[j][1] - 0.3 * (b[3] - b[1]) < mid(b, 1) < figs[j][3] + 0.3 * (b[3] - b[1])] for j in team}
            one = {j: v[0] for j, v in got.items() if len(v) == 1}
            if len(one) >= max(4, 0.8 * len(team)) and len(set(one.values())) == len(one) and not any(len(v) > 1 for v in got.values()):
                out.update(one)
    return out


def by_row(p, m):
    """幾つもの図に同じ番号の並びが付いた時に、図の呼び名（PH7型）と同じ字で始まる表の行から、その図の番号だけを選ぶ → {図の番号: [番号]}"""
    plain = lambda t: re.sub(r"\s", "", unicodedata.normalize("NFKC", t)).upper()
    mid, out, done = lambda r: (r["box"][1] + r["box"][3]) / 2, {}, set()
    for i, v in m.items():
        ks = {key(c) for c in v["codes"]}
        team = [j for j, w in m.items() if len(ks) > 1 and len(ks & {key(c) for c in w["codes"]}) > 1 and w["codes"][0] == v["codes"][0]]
        if i in done or len(team) < 2:
            continue
        done |= set(team)
        cells = [(r, w) for r in p["lines"] for w in r["text"].split()[:1] if key(w) in ks]
        for r0, _ in cells[:1]:
            h = r0["box"][3] - r0["box"][1]
            line = lambda r: abs(r["box"][0] - r0["box"][0]) < h or abs(r["box"][0] + r["box"][2] - r0["box"][0] - r0["box"][2]) < 2 * h
            col = [r for r in p["lines"] if line(r) and codelike(r["text"].split()[0]) and re.search(r"\d", r["text"].split()[0]) and form(r["text"].split()[0])[:2] == form(r0["text"].split()[0])[:2]]
            top, end = min(mid(r) for r, _ in cells) - h, max(mid(r) for r, _ in cells) + h
            names = {}
            for j in team:
                q = [r for r in p["lines"] if len(plain(r["text"])) > 1 and plain(m[j]["name"]).startswith(plain(r["text"])) and r["box"][2] < r0["box"][0] and top - 8 * h < mid(r) < end + 8 * h]
                if q:
                    names[j] = max(q, key=lambda r: len(plain(r["text"])))
            if len({plain(r["text"]) for r in names.values()}) < 2:
                continue
            x = statistics.median((r["box"][0] + r["box"][2]) / 2 for r in names.values())
            heads = [r for r in p["lines"] if r["box"][0] < x < r["box"][2] and min(map(mid, names.values())) - 1 <= mid(r) and r["box"][2] < r0["box"][0]]
            for j, r in names.items():
                got = [c["text"].split()[0] for c in sorted(col, key=mid) if heads and min(heads, key=lambda g: abs(mid(g) - mid(c))) is r and abs(mid(c) - mid(r)) < 6 * h]
                if got:
                    out[j] = got
    return out


MARK = re.compile(r"[1-9]|[①-⑳]|[A-H]")


def by_mark(p, m):
    """同じ番号の並びが付いた図の傍と、表の行の左に、同じ目印（1、2、①、A）が有る時は、目印の合う行の番号だけにする → {図の番号: [番号]}"""
    out, W = {}, p["size"][0]
    mid = lambda r: (r["box"][1] + r["box"][3]) / 2
    marks = [r for r in p["lines"] if MARK.fullmatch(r["text"].strip())]
    name = lambda r: unicodedata.normalize("NFKC", r["text"].strip())
    for i, v in m.items():
        ks = {key(c): c for c in v["codes"]}
        team = [j for j, w in m.items() if {key(c) for c in w["codes"]} == set(ks)]
        if i in out or not 1 < len(team) <= len(ks) or len(marks) < 2 * len(team):
            continue
        own = {}
        for j in team:
            b = p["figs"][j][0]
            near = [(max(b[0] - r["box"][2], r["box"][0] - b[2], 0) + max(b[1] - r["box"][3], r["box"][1] - b[3], 0), name(r)) for r in marks if r["box"][0] < (b[0] + b[2]) / 2 or lap(r["box"], b) > 0.5 * area(r["box"])]
            d, n = min(near, default=(W, ""))
            if d < 0.03 * W:
                own[j] = n
        rows = {}
        for r in p["lines"]:
            k = next((k for k in sorted(ks, key=len, reverse=True) if k in key(r["text"])), None)
            left = [q for q in marks if k and q["box"][2] < r["box"][0] and abs(mid(q) - mid(r)) < 0.5 * (r["box"][3] - r["box"][1])]
            if left:
                n = name(max(left, key=lambda q: q["box"][0]))
                if ks[k] not in rows.setdefault(n, []):
                    rows[n].append(ks[k])
        if len(own) == len(team) and len(set(own.values())) == len(team) and set(own.values()) <= set(rows) and len({c for v in rows.values() for c in v}) == sum(map(len, rows.values())):
            out.update({j: rows[n] for j, n in own.items()})
    return out


ENTRY = re.compile(r"[(（]?([1-9]\d?|[A-H])\s?[)）.:：]\s*\S")


def by_list(p, m):
    """「1) … 番号」の様な番号付きの一覧と、写真の傍に1つずつ書かれた「1」「2」を、近い順に1対1で結ぶ → {図の番号: [番号]}"""
    codes, rows, marks = {key(c): c for v in m.values() for c in v["read"]}, {}, {}
    for r in p["lines"]:
        t = unicodedata.normalize("NFKC", r["text"]).strip()
        n, k = ENTRY.match(t), next((k for k in sorted(codes, key=len, reverse=True) if k in key(t)), None)
        if n and k:
            rows.setdefault(n[1], []).append(codes[k])
        elif MARK.fullmatch(t):
            marks.setdefault(t, []).append(r["box"])
    figs = [i for i, v in m.items() if v["codes"]]
    if not 3 <= len(rows) == len(figs) <= 7 or any(len(v) > 1 or len(marks.get(n, [])) != 1 for n, v in rows.items()):
        return {}
    gap = lambda a, b: max(a[0] - b[2], b[0] - a[2], 0) + max(a[1] - b[3], b[1] - a[3], 0)
    cost = [[gap(p["figs"][i][0], marks[n][0]) for n in rows] for i in figs]
    best = min(itertools.permutations(range(len(figs))), key=lambda q: sum(cost[j][n] for j, n in enumerate(q)))
    if max(cost[j][n] for j, n in enumerate(best)) > 0.15 * max(p["size"]):
        return {}
    return {i: list(rows[list(rows)[n]]) for i, n in zip(figs, best)}


def sole(p, m, drop):
    """頁に商品が1つだけの時（見出しの付いた番号の並びが、どの図にも付いていない）は、番号の無い一番大きい図に付ける → {図の番号: [番号]}"""
    by, used = {}, {key(c) for v in m.values() for c in v["codes"]}
    for i, h in catalog.labelled(p["lines"]).items():
        v = catalog.value(p["lines"][i])
        if v and i != h and re.search(r"\d", v[0]):
            by.setdefault(h, []).append(v[0])
    free = [c for c in by.values() if len(c) > 1 and not any(key(x) in used for x in c)]
    if not by or not free and len(by) == 1:
        top = max((r for r in p["lines"] if r["box"][3] < 0.15 * p["size"][1]), key=lambda r: r["box"][3] - r["box"][1], default=None)
        t = re.match(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*", top["text"].strip()) if top else None  # 頁の題名の型番（KE-LED-DW 63..）と、同じ字で始まる番号
        cs = list(dict.fromkeys(r["text"].strip() for r in p["lines"] if t and r is not top and re.fullmatch(re.escape(t[0]) + r"[ -]?[A-Z0-9][A-Z0-9-]{0,9}", r["text"].strip()) and re.search(r"\d", r["text"]))) if t and ("-" in t[0] or re.search(r"\d", t[0])) else []
        by, free = ({0: cs}, [cs]) if cs and not any(key(c) in used for c in cs) else ({}, [])
    left = sorted((i for i, v in m.items() if i not in drop and not v["codes"] and not v["lost"] and not re.search(r"logo|icon|label|table|chart|graph|\bQR\b|class|表|ロゴ", v["name"], re.I)), key=lambda i: -area(p["figs"][i][0]))
    big = max((area(p["figs"][i][0]) for i in m if m[i]["codes"]), default=0)
    if len(by) == 1 and free and left and area(p["figs"][left[0]][0]) > max(1.5 * big, 0.02 * p["size"][0] * p["size"][1]) and (len(left) < 2 or area(p["figs"][left[0]][0]) > 1.3 * area(p["figs"][left[1]][0])):
        return {left[0]: list(dict.fromkeys(free[0]))}
    return {}


def divide(p, i, codes):
    """1つの枠に番号の付いた図が幾つも入っている時に、離れて描かれた図毎に分ける → [(番号, 枠)]"""
    x0, y0, x1, y1 = [int(v) for v in p["figs"][i][0]]
    W, H = p["size"]
    known, tags = {key(c): c for c in codes}, []
    text = [r for r in p["lines"] if lap(r["box"], (x0, y0, x1, y1)) > 0.5 * area(r["box"])]
    for r in text:
        k = key(re.sub(r"^[^\x00-\x7f]+\s*", "", unicodedata.normalize("NFKC", r["text"]).strip()))
        if k in known:
            tags.append((known[k], r["box"]))
    if len({c for c, _ in tags}) < 2:
        return []
    a = p["im"][y0:y1, x0:x1].min(axis=2)
    a = (a < 200).astype(np.uint8)
    for r in text:
        b = [int(v) for v in r["box"]]
        a[max(0, b[1] - y0 - 2):max(0, b[3] - y0 + 2), max(0, b[0] - x0 - 2):max(0, b[2] - x0 + 2)] = 0
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(a, np.ones((5, 5), np.uint8)), connectivity=8)
    part = [[x + x0 + 2, y + y0 + 2, x + x0 + w - 2, y + y0 + h - 2] for x, y, w, h, _ in st[1:] if min(w, h) > 0.02 * H and w * h > 0.01 * (x1 - x0) * (y1 - y0)]
    part = [b for b in part if not any(b is not c and lap(b, c) > 0.8 * area(b) and area(c) > area(b) for c in part)]
    far = lambda t, b: (max(t[0] - b[2], b[0] - t[2], 0) ** 2 + max(t[1] - b[3], b[1] - t[3], 0) ** 2) ** 0.5 + 0.1 * abs(t[0] + t[2] - b[0] - b[2])
    out, left = [], sorted(((far(t, b), n, c, b) for n, (c, t) in enumerate(tags) for b in part), key=lambda q: q[0])
    seen, used = set(), []
    for d, n, c, b in left:  # 近い組から順に結ぶ
        if n not in seen and b not in used and d < 0.12 * H:
            seen.add(n)
            used.append(b)
            out.append((c, b))
    return out if len(seen) == len(tags) else []


def merge(pages, seen, old):
    """pages = analyze の結果、seen = [{図の番号: モデルの答え}]、old = 規則だけの答え [{(図の番号): dict(codes, check, detail)}]
    → [{図の番号: dict(codes, check, detail, votes)}]"""
    form_of = [writing(p) for p in pages]
    M = [{i: item(j, p["lines"], (), w) for i, j in s.items()} for p, s, w in zip(pages, seen, form_of)]
    M = [{i: item(j, p["lines"], {key(c) for v in m.values() for c in v["exact"]}, w) for i, j in s.items()} for p, s, m, w in zip(pages, seen, M, form_of)]
    count = Counter(catalog.kind(c) for m in M for v in m.values() for c in v["read"])
    kinds = {k for k, c in count.items() if c >= 0.25 * sum(count.values()) and c >= 3}
    out = []
    for p, m, o in zip(pages, M, old):
        drop, rows = dropped(p), {}
        codes, hd = list(dict.fromkeys(c for v in m.values() for c in v["codes"] if c in v["read"])), headed(p)
        sure = len(hd) >= max(2, 0.35 * sum(bool(v["codes"]) for v in m.values()))  # 見出しの付いた番号が揃っている頁
        style = {catalog.kind(v[0]) for v in hd.values()}  # 見出しの付いた番号の書き方
        full = lambda c: any(h.startswith(key(c)) or key(c).startswith(h) for h in hd)
        high = lambda r: r["box"][3] - r["box"][1]
        level = statistics.median([high(p["lines"][i]) for *_, i in hd.values()]) if hd else 0
        tall = lambda c: any(key(c) in key(r["text"]) and high(r) > 1.15 * level for r in p["lines"])  # 見出しとして大きく書いた番号（写真の整理番号は小さい）
        look = kinds
        if sure and {catalog.kind(c) for c in codes if not full(c)} - {catalog.kind(c) for c in codes if full(c)}:  # 見出しの有る番号と違う物も拾っている
            codes, look = [c for c in codes if full(c)], set()
        sp = spots(p, codes, look)
        if sure:
            sp += [dict(t=c, b=b, i=i, whole=True, head=i, inside=False, k=catalog.kind(c), w=0.9) for c, b, i in hd.values() if not any(q["i"] == i for q in sp)]
        geo = {i: (dict(codes=[t, *more], check=why), x) for i, t, more, d, x, _, why in catalog.relink(p, sp, drop) if t} if sp else {}
        only = sole(p, m, drop)
        table = {**by_row(p, m), **by_mark(p, m), **by_list(p, m), **only}
        lead = lambda q, i: q[i]["codes"][0] if q.get(i, {}).get("codes") else ""
        pin = beside(p, codes + [v[0] for v in map(catalog.value, (p["lines"][i] for i in catalog.labelled(p["lines"]))) if v] + [q["t"] for q in sp if q["w"] >= 0.7])
        place = {i: v[0] for i, v in geo.items()}

        def doubt(i):  # モデルと位置の答えが違い、しかもモデルの番号が、位置では別の図の物
            c = lead(m, i)
            return bool(c and lead(place, i)) and not same(c, lead(place, i)) and any(j != i and same(c, lead(place, j)) for j in place)
        for i in range(len(p["figs"])):
            if i in drop:
                continue
            z = {}
            if i in table:
                m[i] = {**m[i], "codes": table[i], "read": set(table[i])}
            c, g = lead(m, i), lead(place, i)
            if c and g and c not in m[i]["read"] and len(c) == len(g) > 3 and sum(a != b for a, b in zip(c.upper(), g.upper())) == 1:  # モデルの番号は頁に無く、位置で結んだ番号と1字だけ違う
                m[i] = {**m[i], "codes": [g, *m[i]["codes"][1:]], "read": m[i]["read"] | {g}}
            if m.get(i, {}).get("codes"):
                z["M"] = (1.6 if m[i]["codes"][0] in m[i]["read"] else 0.9, m[i]["codes"])  # モデルの答えが一番当たる。頁の文字に無い番号は、割り引く
            if i in geo:
                z["G"] = (0.45 if geo[i][0]["check"] else 0.8, geo[i][0]["codes"])
            if i in o and o[i]["codes"]:
                z["R"] = (0.25 if o[i]["check"] else 0.5, o[i]["codes"])
            if sure:
                z = {a: (w * (1 if full(c[0]) or a == "M" and (tall(c[0]) or catalog.kind(c[0]) in style) else 0.5), c) for a, (w, c) in z.items()}
            called = key(m[i]["name"]) if i in m and "M" not in z else ""
            told = next((c for a in "GR" if a in z for c in z[a][1][:3] if len(re.sub(r"\D", "", c)) > 3 and re.search(rf"(?<![A-Z0-9]){re.escape(key(c))}(?![0-9])", called)), None)
            if told:  # 番号の欄は「-」でも、呼び名の中に書いて有る（#11547 Pin）
                z["M"] = (1.2, [told])
            if i in pin:
                near = next((c for a in "MGR" if a in z for c in [z[a][1]] if same(c[0], pin[i])), None)
                z["T"] = (2.0, near or [pin[i]])
            none = 1.0 if i in m and "M" not in z and "T" not in z and not m[i]["lost"] else 0.0  # モデルが「番号は無い」と答えた
            vote = {a: sum(w * (1 if same(c[0], v[0]) else 0.5 if any(same(c[0], x) for x in v) else 0) for w, v in z.values()) for a, (_, c) in z.items()}
            best = max(vote, key=lambda a: (vote[a], z[a][0]), default=None)
            cs, why = (z[best][1], []) if best and vote[best] > none else ([], ["型番が見付からない"])
            if cs:
                alone = len(z) > 2 and not any(a != best and (same(c[0], cs[0]) or any(same(c[0], x) for x in cs)) for a, (_, c) in z.items())  # 3つの答えが全部違う
                if best == "T":
                    if vote[best] < 2.4:
                        why.append("答えが割れた")
                elif vote[best] < 1 or sum(w for w, _ in z.values()) + none - vote[best] >= 1 or alone and i not in table or best == "M" and i not in table and doubt(i):
                    why.append("答えが割れた")
                if best == "M" and cs[0] not in m[i]["read"]:
                    why.append("頁の文字に無い番号")
            if i in m and m[i]["name"] and not (cs and any(same(c, x) for c in cs for x in m[i]["name"].split())):
                t = by_name(p, p["figs"][i][0], m[i]["name"], codes)
                if t:
                    cs, best, why = t, "N", ["番号は呼び名から表で選んだ"]
            if i in only and cs:
                why = why + ["頁の表の番号を付けた"]
            for a in "GR" if best == "M" else "":  # 位置や規則の答えも同じ番号から始まる時は、そちらにだけ有る続きも足す
                if a in z and same(z[a][1][0], cs[0]):
                    forms = {form(c) for c in cs}
                    cs = cs + [c for c in z[a][1] if c not in cs and (form(c) in forms or all(b in z and same(z[b][1][0], cs[0]) and c in z[b][1] for b in "GR")) and not any(c in v["codes"] for j, v in m.items() if j != i)]
            if best == "M" and sure and not full(cs[0]) and "G" in z and "R" in z and full(z["G"][1][0]) and same(z["G"][1][0], z["R"][1][0]):  # 見出しの番号と、表の番号の両方が有る商品
                cs = cs + [c for c in z["G"][1] if c not in cs]
            others = {c for j, v in m.items() if j != i for c in v["codes"]} - set(cs)
            cs = variants(p, cs, others)
            if cs and i not in table and i not in pin:
                cs = extend(p, cs, others)
            if len(cs) > 1 and best == "M" and i not in table:
                cs = caption(p, p["figs"][i][0], cs)
            det = {}
            if cs and i in m:
                det = {n: m[i][k] for n, k in (("名称", "name"), ("価格", "price"), ("仕様", "spec")) if m[i][k]}
            if cs and "R" in z and same(z["R"][1][0], cs[0]):  # 規則で読んだ詳細も残す
                det = {**{k: v for k, v in o[i]["detail"].items() if k != "他の型番"}, **det}
            if cs:
                t = table_row(p, cs[0])
                if t:
                    det["表の行"] = t
            if len(cs) > 1:
                det["他の型番"] = "、".join(cs[1:])
            rows[i] = dict(codes=cs, check=why, detail=det, by=best if cs else "", text=words_near(p, p["figs"][i][0], cs[0], {key(c) for v in m.values() for c in v["codes"]} - {key(c) for c in cs}) if cs else [], votes={a: c[:3] for a, (_, c) in z.items()}, none=none, score=round(min(1.0, vote.get(best, 0) / max(1.0, sum(w for w, _ in z.values()) + none)), 3) if cs else 0.0)
            for c, b in divide(p, i, cs) if len(cs) > 1 else []:  # 1枠に幾つも入っていた図を、番号毎の図にする
                p["figs"].append((b, None, p["figs"][i][2]))
                rows[len(p["figs"]) - 1] = {**rows[i], "codes": [c], "detail": {k: v for k, v in det.items() if k in ("仕様", "価格")}, "text": words_near(p, b, c, {key(x) for x in cs} - {key(c)}), "part": i}
            if any(v.get("part") == i for v in rows.values()):
                rows.pop(i)
        for i, c in [*partners(p, rows).items(), *whole_table(p, rows).items()]:
            c = [w for w in c if w not in rows[i]["codes"]]
            rows[i]["codes"] = rows[i]["codes"] + c
            rows[i]["detail"]["他の型番"] = "、".join(rows[i]["codes"][1:])
        out.append(rows)
    return out


def partners(p, rows):
    """「540-4073-1L」と「540-4073-1R」の様に1字だけ違う番号が、すぐ上か下に有って、どの図にも付いていない時は、同じ図に足す → {図の番号: [番号]}"""
    word = [(r["box"], w) for r in p["lines"] for w in re.findall(r"[A-Za-z0-9](?:[A-Za-z0-9./_-]*[A-Za-z0-9])?", r["text"])[:1] if len(key(w)) > 5 and re.search(r"\d", w)]
    used, out = {key(c) for v in rows.values() for c in v["codes"]}, {}
    for b, w in word:
        k = key(w)
        if k in used:
            continue
        near = [(abs(b[1] - q[1]), i) for q, c in word for i, v in rows.items() if v["codes"] and key(c) == key(v["codes"][0]) and len(key(c)) == len(k) and sum(x != y for x, y in zip(key(c), k)) == 1 and abs(b[0] - q[0]) < 12 and abs(b[1] - q[1]) < 9 * (b[3] - b[1])]
        if near:
            used.add(k)
            out.setdefault(min(near)[1], []).append(w)
    return out


# ---- 割れた図だけ、もう一度見せる -----------------------------------------

def groups(p, rows, most=6):
    """答えが割れた図を、番号の書いて有る所まで含めて切り出す → [(範囲, [図の番号])]。近い図は、まとめて聞く"""
    W, H = p["size"]
    gap = lambda q, b: (max(0, q[0] - b[2], b[0] - q[2]), max(0, q[1] - b[3], b[1] - q[3]))
    wide = lambda a, b: [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
    out = []
    for i, v in rows.items():
        if not v["check"] or not v["votes"] or "part" in v:
            continue
        b = p["figs"][i][0]
        m = max(0.05 * max(W, H), 0.35 * max(b[2] - b[0], b[3] - b[1]))
        box = [max(0, b[0] - m), max(0, b[1] - m), min(W, b[2] + m), min(H, b[3] + m)]
        for c in {c for q in v["votes"].values() for c in q}:
            q = min((r["box"] for r in p["lines"] if key(c) in key(r["text"])), key=lambda q: sum(gap(q, b)), default=None)
            if q and gap(q, b)[0] < 0.3 * W and gap(q, b)[1] < 0.3 * H:
                box = wide(box, [max(0, q[0] - 20), max(0, q[1] - 20), min(W, q[2] + 20), min(H, q[3] + 20)])
        out.append((box, [i]))
    while True:
        best = None
        for a in range(len(out)):
            for b in range(a + 1, len(out)):
                (p1, i1), (p2, i2) = out[a], out[b]
                u = wide(p1, p2)
                if len(i1) + len(i2) <= most and area(u) <= max(1.15 * (area(p1) + area(p2) - lap(p1, p2)), 0.1 * W * H) and area(u) <= max(0.3 * W * H, 1.02 * max(area(p1), area(p2))):
                    best = min(best or (1e18,), (area(u) - max(area(p1), area(p2)), a, b, u))
        if not best:
            return out
        _, a, b, u = best
        out[a] = (u, out[a][1] + out[b][1])
        out.pop(b)


def offered(p, rows, box):
    """切り出した範囲に書いて有る番号（候補）"""
    known = list(dict.fromkeys(c for v in rows.values() for c in v["codes"] + [x for z in v["votes"].values() for x in z]))
    no = sizes(p)
    inside = [r for i, r in enumerate(p["lines"]) if i not in no and lap(r["box"], box) > 0.5 * area(r["box"])]
    here = [c for c in known if any(re.search(rf"(?<![A-Z0-9]){re.escape(key(c))}(?![A-Z0-9])", key(w)) for r in inside for w in [r["text"], *r["text"].split()])]
    kinds = {k for k, n in Counter(catalog.kind(c) for c in known).items() if n >= 2 and (len(k) > 4 or re.search(r"[^9]", k))}
    more = [w for r in inside for w, *_ in catalog.words(r) if catalog.kind(w) in kinds and not catalog.MEASURE.match(w) and codelike(w)]
    have = {key(c) for c in here}
    ban = papers(p["lines"])
    here = [c for c in here if key(c) not in ban]
    more = [w for w in dict.fromkeys(more) if key(w) not in have | ban]
    return here + (more if len(here) + len(more) <= 60 else [])


def again(p, rows, url):
    """{図の番号: dict(codes, name)}"""
    out = {}
    for box, ids in groups(p, rows):
        ids, codes = order(p, ids), offered(p, rows, box)
        if not codes:
            continue
        for n, line in re.findall(r"^#(\d+) (.*)$", ask(url, draw(p, box, ids), len(ids), codes), re.M):
            q = [v.strip() for v in line.split(" | ")]
            if len(q) == 3 and 0 < int(n) <= len(ids):
                out[ids[int(n) - 1]] = dict(codes=[] if q[2] == "-" else list(dict.fromkeys(c.strip() for c in q[2].split(",") if c.strip() in codes)), name=q[1].strip(" -"), list=codes)
    return out


def settle(p, rows, looks, old):
    """2度目の答えで決める。1度目と同じ番号を含むなら、1度目のままで印を外す。違う番号だけなら、選択肢が少なく大きく見せた2度目を採る"""
    agree = lambda v, cs: bool(v["codes"]) and any(same(v["codes"][0], c) or len(key(c)) > 3 and key(v["codes"][0]).startswith(key(c)) for c in cs)  # 「FZ55」は「FZ55BK」と同じと見る
    move = {i for i, a in looks.items() if a["codes"] and len(a["codes"]) <= 8 and not agree(rows[i], a["codes"])}
    far = lambda i: "M" in rows[i]["votes"] and not rows[i]["check"].count("頁の文字に無い番号") and not any(same(c, w) for c in rows[i]["votes"]["M"] for w in looks[i].get("list", rows[i]["votes"]["M"]))
    move = {i for i in move if not far(i) or any(same(looks[i]["codes"][0], c[0]) for a, c in rows[i]["votes"].items() if a != "M")}  # 1度目の番号が、切り出した範囲の外に有って選べなかった時は、移さない
    last = {i: looks[i]["codes"] if i in move else v["codes"] for i, v in rows.items()}
    has = lambda i, c: any(same(c, w) for j, q in last.items() if j != i for w in q)
    move -= {i for i in move if rows[i]["codes"] and not any(has(i, c) for c in rows[i]["codes"]) and has(i, last[i][0])}  # 移すと、1度目の番号がどの図の物でもなくなり、別の図の番号が重なる時は、移さない
    was = [rows[i]["codes"] for i in move if len(rows[i]["codes"]) > 1]  # 別の図へ移す事になった、番号の並び
    for i, a in looks.items():
        v, cs = rows[i], a["codes"]
        if i not in move:
            if len(cs) <= 8 and agree(v, cs) and (len(cs) <= 4 or same(v["codes"][0], cs[0])):
                v["check"] = [w for w in v["check"] if w != "答えが割れた"]
            continue
        rest = {c for j, w in rows.items() if j != i for c in w["codes"]} - set(cs)
        cs = next((w for w in was if len(cs) == 1 and same(w[0], cs[0])), cs)
        cs = variants(p, cs, rest)
        cs = extend(p, cs, rest)
        det = {"名称": a["name"]} if a["name"] and not (catalog.is_head(a["name"]) or catalog.is_other(a["name"]) or re.fullmatch(r"products?|parts?|items?|商品|製品", a["name"], re.I)) else {}
        o = old.get(i)
        if o and o["codes"] and same(o["codes"][0], cs[0]):
            det = {**{k: w for k, w in o["detail"].items() if k != "他の型番"}, **det}
        t = table_row(p, cs[0])
        if t:
            det["表の行"] = t
        if len(cs) > 1:
            det["他の型番"] = "、".join(cs[1:])
        rows[i] = {**v, "codes": cs, "check": ["見直して選んだ"], "detail": det, "by": "L", "text": words_near(p, p["figs"][i][0], cs[0], {key(c) for c in rest} - {key(c) for c in cs}), "score": 0.5}
    return rows


def apply(pages, items, url):
    """extract.py の答え（items）を、モデルに見せた結果で書き直す"""
    seen = [see(p, url) for p in pages]
    by = [{it["fig"]: it for it in items if it["page"] == n and it["box"]} for n in range(len(pages))]
    old = [{i: dict(codes=[c for c in [it["id"], *it["detail"].get("他の型番", "").split("、")] if c], check=it["check"], detail=it["detail"]) for i, it in b.items()} for b in by]
    out = []
    for n, (p, rows) in enumerate(zip(pages, merge(pages, seen, old))):
        rows = settle(p, rows, again(p, rows, url), old[n])
        for i, v in rows.items():
            box, _, src = p["figs"][i]
            was = by[n].get(i) or dict(page=n, fig=i, box=box, source=src, how=p["how"], text=[])
            out.append({**was, "id": v["codes"][0] if v["codes"] else "", "detail": v["detail"], "side": was.get("side", ""), "text": v["text"] or was["text"], "score": v["score"], "check": "、".join(v["check"])})
    return out
