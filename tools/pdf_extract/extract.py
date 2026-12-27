"""PDF から「型番・画像・詳細」を組で取り出す。公開モデルだけを使い、手元の CPU で動く。

  python engine.py get                                  # 最初に1回。重みを取得する
  python extract.py カタログ.pdf [他.pdf …] -o 出力先 [--id-pattern '正規表現'] [--ocr auto|always] [--pages 1-5] [--vlm http://127.0.0.1:8080]

出力先/<PDFの名前>/
  items.json / items.csv   1行＝1点。型番、名前、詳細、画像、頁、位置、要確認の理由
  img/*.png                切り出した画像
頁毎の流れ： 描画 → 文字（PDF内の文字。無い・壊れている時は OCR）→ 図の位置 → 図と文字の対応付け。型番の形は文書全体から決める
"""
import argparse
import csv
import ctypes
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as raw

import catalog
import vlm
from engine import Engine

DPI = 200
K = DPI / 72
KEYS = {  # 見出しの書き方 → 出力の項目名
    "型番": "型番 品番 製品番号 商品番号 商品コード 製品コード 部品番号 部番 部品コード 図番 パーツ番号 modelno model partno partnumber p/n itemno item code sku no",
    "名称": "名称 品名 製品名 商品名 部品名 部品名称 name description productname partname",
    "個数": "個数 数量 員数 入数 qty quantity pcs",
    "材質": "材質 素材 material",
    "色": "色 カラー color colour",
    "価格": "価格 定価 希望小売価格 税込価格 単価 price",
    "寸法": "寸法 サイズ 全高 大きさ size dimensions height",
    "重量": "重量 質量 重さ weight",
    "縮尺": "縮尺 スケール scale",
    "備考": "備考 摘要 注記 remarks note notes",
    "図": "図 写真 画像 外観 figure image photo picture fig",
}
KEYMAP = {k: name for name, ks in KEYS.items() for k in ks.split()}
UNIT = re.compile(r"^(?:[¥￥$€]\s*[\d,.]+(?:\s*\(.{1,6}\))?|[\d,.]+\s*(?:円|mm|cm|g|kg|個|点|枚|本|頁|%|v|w|a|年|月|日).*|\d+/\d+|[x×]\s*\d+|\d{4}[-/.]\d{1,2}(?:[-/.]\d{1,2})?)$", re.I)
AMOUNT = re.compile(r"[¥￥$€]\s*[\d,.]+|\d{1,3}(?:,\d{3})+(?:\s*円)?|(?<![\w-])\d+(?:\.\d+)?\s*(?:円|mm|cm|kg|g|個|点|枚|本|頁|%|年|月|日|才|歳)|(?<![\w-])\d+/\d+(?![\w-])")  # 文の中の金額・寸法・縮尺
TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9./_-]*")


def norm(s):
    s = unicodedata.normalize("NFKC", s)
    return re.sub(r"\s+", " ", re.sub(r"[‐‑‒–—―−]", "-", s)).strip()


# OCR が日本語の頁で返す、中国語の字形を直す
KANJI = str.maketrans("侧戰价格质备个數图号称稱裝內對臺圖驅關節顏編碼單雙號廣變體點濟藝獨軸銃齒", "側戦価格質備個数図号称称装内対台図駆関節顔編碼単双号広変体点済芸独軸銃歯")


def clean(lines):
    """OCR の結果を整える。線画を文字と読み違えた物（周りより大きくて短い、確からしさが低い）は捨てる"""
    if not lines:
        return []
    kana = any("ぁ" <= c <= "ヿ" for r in lines for c in r["text"])
    med = statistics.median(r["box"][3] - r["box"][1] for r in lines)
    out = []
    for r in lines:
        t, h = norm(r["text"]), r["box"][3] - r["box"][1]
        if not t or (r["score"] < 0.8 and len(t) <= 3) or (h > 1.8 * med and (len(t) <= 3 or r["score"] < 0.85)) or re.fullmatch(r"[\W_]+", t):
            continue
        t = re.sub(r"(\d{1,3}(?:,\d{3})+)\s*[PpF丹田内]$", r"\1円", t)  # 「円」の読み違え
        t = re.sub(r"(?<!\d)1/(144|100|72|60|48|35)(?=\d{1,3},\d{3})", r"1/\1 ", t)  # 縮尺と価格の間の、抜けた空白
        t = re.sub(r"(?<=\d)(1/(?:144|100|72|60|48|35))(?=\s|$)", r" \1", t)  # 型番と縮尺の間も同じ
        out.append(dict(r, text=t.translate(KANJI) if kana else t))
    return out


def key_of(s):
    return KEYMAP.get(re.sub(r"[\s.:：()（）]", "", norm(s)).lower())


JA = sorted((k for k in KEYMAP if not k.isascii()), key=len, reverse=True)


def split_key(t):
    """「型番：A1」「Model No. A1」「型番 A1」「型番A1」を (項目名, 値) に分ける。違えば (None, None)"""
    for p in (r"^(.{1,14}?)\s*[:：]\s*(.+)$", r"^((?:Part|Model|Item|Product) (?:No\.?|Number)|P/N)\s*(.+)$", r"^(\S{1,14})\s+(.+)$"):
        m = re.match(p, t, re.I)
        if m and key_of(m[1]):
            return key_of(m[1]), m[2].strip()
    k = next((k for k in JA if t.startswith(k) and re.match(r"[A-Za-z0-9¥￥]", t[len(k):])), None)
    return (KEYMAP[k], t[len(k):]) if k else (None, None)


def iou(p, q):
    i = inter(p, q)
    return i / (area(p) + area(q) - i + 1e-9)


def inter(p, q):
    return max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1]))


def area(p):
    return max(0, p[2] - p[0]) * max(0, p[3] - p[1])


def union(bs):
    return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]


def placer(page):
    """PDF の座標の枠 (左, 下, 右, 上) を、描いた画像の枠に直す関数。頁の切り抜き範囲と回転も見る"""
    m, c = page.get_mediabox(), page.get_cropbox()
    l, b, r, t = max(m[0], c[0]), max(m[1], c[1]), min(m[2], c[2]), min(m[3], c[3])
    if r - l < 1 or t - b < 1:
        l, b, r, t = m
    spin = page.get_rotation()

    def go(x0, y0, x1, y1):
        q = {0: (x0 - l, t - y1, x1 - l, t - y0), 90: (y0 - b, x0 - l, y1 - b, x1 - l), 180: (r - x1, y0 - b, r - x0, y1 - b), 270: (t - y1, r - x1, t - y0, r - x0)}[spin]
        return [v * K for v in q]
    return go


# ---------- 文字 ----------
def layer_lines(page, H, W=None):
    """PDF に入っている文字を、行の断片毎に取り出す。1字ずつ読み、同じ行で続いている間をつなぐ"""
    tp, out, cur, put = page.get_textpage(), [], None, placer(page)
    c = [ctypes.c_double() for _ in range(4)]
    text, gap, em, em_, lo, end = "", False, raw.FS_RECTF(), [0, 0, 0, 0], (0, 0), 0
    n = tp.count_chars()
    hi = 0
    for i in range(n + 1):
        u = raw.FPDFText_GetUnicode(tp, i) if i < n else 0
        if hi:  # 2つに分かれた字（サロゲートペア）
            u, hi = (0x10000 + ((hi - 0xD800) << 10) + (u - 0xDC00) if 0xDC00 <= u < 0xE000 else u), 0
        elif 0xD800 <= u < 0xDC00:
            hi = u
            continue
        ch = chr(u) if u else ""
        b = None
        if raw.FPDFText_GetLooseCharBox(tp, i, ctypes.byref(em)) if ch.strip() else False:
            em_ = put(em.left, em.bottom, em.right, em.top)
            lo = (em_[0], em_[2])
        else:
            em_ = [0, 0, 0, 0]
        if ch.strip() and raw.FPDFText_GetCharBox(tp, i, *(ctypes.byref(v) for v in c)):  # 左、右、下、上
            b = put(c[0].value, c[2].value, c[1].value, c[3].value)
        if b is None and i < n and ch in " \u00a0\u3000":
            gap = True
            continue
        if cur and b:
            h, k = max(cur[3] - cur[1], 1), b[3] - b[1]
            size = max(h, k)
            top, low = em_[1], em_[3]  # 字の升。「,」「_」等の小さい記号は、升の高さで同じ行かを見る
            mark = ch in ",._、。，．-'’\"/" and k < 0.6 * h and min(cur[3], low) - max(cur[1], top) > 0.8 * h and low - top < 2.2 * h
            if (mark or min(cur[3], b[3]) - max(cur[1], b[1]) > 0.45 * min(h, k)) and -0.6 * size < min(b[0] - last[2], max(0, lo[0] - end)) < (0.75 if gap else 0.6) * size and (mark or k > 0.55 * h or k < 0.35 * h or h < 0.4 * k or min(cur[3], b[3]) - max(cur[1], b[1]) > 0.8 * k):
                text += (" " if gap else "") + ch
                cur, last, gap, end = union([cur, b]), b, False, lo[1]
                continue
        if cur and (b or i == n or ch in "\r\n"):
            t = norm(text)
            if t and (W is None or (-4 < (cur[0] + cur[2]) / 2 < W + 4 and -4 < (cur[1] + cur[3]) / 2 < H + 4)):
                out.append(dict(text=t, score=1.0, box=cur))
            cur = None
        if b:
            cur, last, text, gap, end = b, b, ch, False, lo[1]
    return out


def layer_ok(lines, im, eng):
    """PDF 内の文字が見た目と合っているか。長い行を数本だけ OCR して比べる（文字化けした PDF を見抜く）"""
    s = sorted(lines, key=lambda r: -len(r["text"]))[:6]
    crops = [im[max(0, int(r["box"][1]) - 3):int(r["box"][3]) + 4, max(0, int(r["box"][0]) - 3):int(r["box"][2]) + 4] for r in s]
    pair = [(r, c) for r, c in zip(s, crops) if min(c.shape[:2]) > 3]
    if not pair:
        return False
    got = eng.recognize([c for _, c in pair])
    sim = [SequenceMatcher(None, r["text"].replace(" ", ""), norm(g[0]).replace(" ", "")).ratio() for (r, _), g in zip(pair, got)]
    return statistics.median(sim) > 0.6


def merge_lines(lines):
    """同じ行で隣り合う断片をつなぐ。間が空いている物は別の欄として残す"""
    out = []
    for r in sorted(lines, key=lambda r: (r["box"][0])):
        h = r["box"][3] - r["box"][1]
        for o in out:
            b = o["box"]
            ov = min(b[3], r["box"][3]) - max(b[1], r["box"][1])
            if ov > 0.6 * min(h, b[3] - b[1]) and -0.5 * h < r["box"][0] - b[2] < 0.7 * h:
                o["text"] += (" " if r["box"][0] - b[2] > 0.15 * h else "") + r["text"]
                o["box"], o["score"] = union([b, r["box"]]), min(o["score"], r["score"])
                break
        else:
            out.append(dict(r))
    return sorted(out, key=lambda r: (r["box"][1], r["box"][0]))


def mark_labels(lines):
    """「型番」とだけ書かれた欄の、右隣の値に印を付ける"""
    for r in lines:
        if key_of(re.sub(r"[:：]$", "", r["text"])) == "型番":
            h = r["box"][3] - r["box"][1]
            c = [(q["box"][0], i) for i, q in enumerate(lines) if q is not r and q["box"][0] >= r["box"][2] - 4 and q["box"][0] - r["box"][2] < 12 * h
                 and abs(q["box"][1] + q["box"][3] - r["box"][1] - r["box"][3]) < h]
            if c and not key_of(lines[min(c)[1]]["text"]) and TOKEN.search(lines[min(c)[1]]["text"]):
                lines[min(c)[1]]["label"] = True


# ---------- 図 ----------
def clip_box(o):
    """画像に掛かっている切り抜き（クリップ）の枠。無ければ None"""
    c = raw.FPDFPageObj_GetClipPath(o.raw)
    n = raw.FPDFClipPath_CountPaths(c) if c else 0
    out, x, y = None, ctypes.c_float(), ctypes.c_float()
    for i in range(max(0, n)):
        pts = []
        for j in range(raw.FPDFClipPath_CountPathSegments(c, i)):
            s = raw.FPDFClipPath_GetPathSegment(c, i, j)
            if s and raw.FPDFPathSegment_GetPoint(s, ctypes.byref(x), ctypes.byref(y)):
                pts.append((x.value, y.value))
        if len(pts) > 2:
            q = (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
            out = q if out is None else (max(out[0], q[0]), max(out[1], q[1]), min(out[2], q[2]), min(out[3], q[3]))
    return out


def trim(im, b):
    """枠の中の、縁と同じ色の余白を落とす。[枠] か、中が一色なら None"""
    x0, y0, x1, y1 = (int(round(v)) for v in b)
    a = im[y0:y1, x0:x1].astype(np.int16)
    if min(a.shape[:2]) < 8:
        return None
    e = np.concatenate([a[:3].reshape(-1, 3), a[-3:].reshape(-1, 3), a[:, :3].reshape(-1, 3), a[:, -3:].reshape(-1, 3)])
    bg = np.median(e, 0)
    if (np.abs(e - bg).max(1) < 14).mean() < 0.6:
        return b
    m = (np.abs(a - bg).max(2) > 22).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ys, xs = np.where(m.sum(1) > 1)[0], np.where(m.sum(0) > 1)[0]
    if not len(ys) or not len(xs):
        return None
    return [x0 + int(xs[0]), y0 + int(ys[0]), x0 + int(xs[-1]) + 1, y0 + int(ys[-1]) + 1]


def runs_on(im, p, q):
    """上下（左右）に接した2枚の画像が、1枚の写真を切った物か。境目をまたいで絵が続いているかで見る"""
    for a in (1, 0):  # 1 = 上下に接する、0 = 左右
        c = 1 - a
        p, q = sorted((p, q), key=lambda b: b[a])
        if abs(p[c] - q[c]) > 3 or abs(p[c + 2] - q[c + 2]) > 3 or abs(p[a + 2] - q[a]) > 3 or p[c + 2] - p[c] < 20:
            continue
        m, lo, hi = int(round((p[a + 2] + q[a]) / 2)), int(p[c]) + 1, int(p[c + 2]) - 1
        if 2 <= m <= im.shape[1 - a] - 2:  # 境目から1画素ずつ離れた、両側の列が、ほぼ同じ模様か（境目の画素は、両方の色が混ざっている）
            u, v = ((im[m - 2, lo:hi], im[m + 1, lo:hi]) if a else (im[lo:hi, m - 2], im[lo:hi, m + 1]))
            u, v = u.astype(np.float32), v.astype(np.float32)
            x, y = u.mean(1), v.mean(1)
            far, thick = np.abs(u - v).max(1), sorted((p[a + 2] - p[a], q[a + 2] - q[a]))
            if min(x.std(), y.std()) > 3 and np.corrcoef(x, y)[0, 1] > 0.8 and (np.median(far) <= 1 and np.percentile(far, 90) <= 4 or thick[0] < 0.9 * thick[1] and np.median(far) < 12):  # 同じ大きさの写真が隙間無く並ぶ頁は、地の色が似ているだけの事が有る
                return True
    return False


def embedded(page, W, H, im=None):
    """PDF に入っている画像と、頁の上で実際に見えている枠"""
    out, put, spin = [], placer(page), page.get_rotation()
    for o in page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE], max_depth=6):
        try:
            b = put(*o.get_bounds())
        except Exception:
            continue
        b = [max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])]
        whole, full = area(b), b
        if im is not None and whole:
            c = clip_box(o)
            if c:
                c = put(*c)
                q = [max(b[0], c[0]), max(b[1], c[1]), min(b[2], c[2]), min(b[3], c[3])]
                b = q if q[2] - q[0] > 4 and q[3] - q[1] > 4 else b
                full = b
            t = trim(im, b) if area(b) < 0.6 * W * H else b  # 頁全体の画像（スキャンの1枚絵、背景）は、そのままの枠で見分ける
            if t is None:
                continue
            b = t
        if min(b[2] - b[0], b[3] - b[1]) > 14 and max(b[2] - b[0], b[3] - b[1]) > 44:
            out.append((b, o if area(b) > 0.9 * whole and not spin else None, full))
    i = 0
    while im is not None and i < len(out):  # 1枚の写真が、上下や左右に切れて入っている物をつなぐ
        j = next((j for j in range(i + 1, min(len(out), i + 400)) if runs_on(im, out[i][2], out[j][2])), None)
        if j is None:
            i += 1
        else:
            out[i] = (union([out[i][0], out[j][0]]), None, union([out[i][2], out[j][2]]))
            out.pop(j)
    return [q[:2] for q in out]


def strips(emb):
    """1枚の写真が帯に刻まれて入っている時は、つないで1枚と見なす"""
    out, used = [], set()
    for i, (b, o) in enumerate(emb):
        if i in used:
            continue
        g = [i]
        while True:
            u = union([emb[j][0] for j in g])
            j = next((j for j, (c, _) in enumerate(emb) if j not in g and j not in used and abs(c[0] - u[0]) < 2 and abs(c[2] - u[2]) < 2
                      and min(abs(c[1] - u[3]), abs(c[3] - u[1])) < 2 and (c[2] - c[0]) > 4 * (c[3] - c[1])), None)
            if j is None:
                break
            g.append(j)
        used.update(g)
        out.append((union([emb[j][0] for j in g]), o if len(g) == 1 else None))
    return out


def seams(im, b, depth=0):
    """隙間無く並んだ写真を、端から端まで通る境目で分ける"""
    x0, y0, x1, y1 = (int(round(v)) for v in b)
    a = cv2.GaussianBlur(im[y0:y1, x0:x1], (0, 0), 1.2).astype(np.float32)
    h, w = a.shape[:2]
    if depth > 4 or min(h, w) < 160:
        return [b]
    best = None
    for ax, n in ((1, w), (0, h)):
        d = np.abs(np.roll(a, -3, ax) - np.roll(a, 3, ax)).max(2)
        q = (d > 12).mean(1 - ax)  # 端から端までの内、色が変わる割合
        lo = max(60, int(0.12 * n))
        if n < 2 * lo + 4:
            continue
        side = np.stack([np.roll(q, v) for v in (-22, -16, -11, 11, 16, 22)]).mean(0)  # 写真の中の模様なら、両隣も同じ位高い
        v = np.where(q > 0.62, q - side, 0)
        c = int(v[lo:n - lo].argmax()) + lo
        if v[c] > 0.3 and (best is None or v[c] > best[0]):
            best = (v[c], ax, c)
    if not best:
        return [b]
    _, ax, c = best
    p, q = ([x0, y0, x0 + c, y1], [x0 + c, y0, x1, y1]) if ax else ([x0, y0, x1, y0 + c], [x0, y0 + c, x1, y1])
    return seams(im, p, depth + 1) + seams(im, q, depth + 1)


def lattice(b, marks):
    """型番の札が格子状に並んでいて、間隔 × 数が枠の大きさに合えば、等分した枠を返す"""
    if len(marks) < 2:
        return None
    cut = []
    for lo, hi, v in ((b[0], b[2], [m[0] for m in marks]), (b[1], b[3], [m[1] for m in marks])):
        g = []
        for x in sorted(v):
            if g and x - g[-1][-1] < 0.05 * (hi - lo) + 8:
                g[-1].append(x)
            else:
                g.append([x])
        c = [statistics.mean(x) for x in g]
        step = np.diff(c)
        if len(c) > 1 and (np.ptp(step) > 0.15 * step.mean() or abs(step.mean() * len(c) - (hi - lo)) > 0.15 * (hi - lo)):
            return None
        cut.append([lo + (hi - lo) * i / len(c) for i in range(len(c) + 1)])
    n = (len(cut[0]) - 1) * (len(cut[1]) - 1)
    if n < 2 or len(marks) < 0.8 * n or len(marks) > n:
        return None
    return [[x0, y0, x1, y1] for y0, y1 in zip(cut[1], cut[1][1:]) for x0, x1 in zip(cut[0], cut[0][1:])]


def ink(im, lines, rules):
    """文字と罫線を消して残った、まとまった絵。線画や、配置のモデルが見落とした図を拾う"""
    g = im.min(2)
    bg = cv2.medianBlur(cv2.resize(im.max(2), None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA), 31)
    bg = cv2.resize(bg, (im.shape[1], im.shape[0]))
    d = cv2.GaussianBlur(bg.astype(np.float32) - g, (0, 0), 1)
    m = (d > max(32, min(45, np.median(d) + 5 * np.median(np.abs(d - np.median(d)))))).astype(np.uint8)  # 紙のざらつきより濃い所
    for r in lines:
        x0, y0, x1, y1 = (int(v) for v in r["box"])
        m[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3] = 0
    m[rules > 0] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, np.ones((15, 15), np.uint8)))
    return [[int(x) + 7, int(y) + 7, int(x + w) - 7, int(y + h) - 7] for x, y, w, h, c in st[1:n] if min(w, h) > 60 and max(w, h) > 80 and c > 1200], m


def find_rules(im):
    """罫線。(横線の画像, 縦線の画像)"""
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    e = cv2.adaptiveThreshold(255 - g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 25, -12)
    n = im.shape[1] // 14
    return cv2.morphologyEx(e, cv2.MORPH_OPEN, np.ones((1, n), np.uint8)), cv2.morphologyEx(e, cv2.MORPH_OPEN, np.ones((n // 2, 1), np.uint8))


def grid(hv, box):
    """罫線で囲まれた表の、行の境目と列の境目"""
    x0, y0, x1, y1 = (int(v) for v in box)
    out = []
    for m, ax, n in ((hv[0], 1, x1 - x0), (hv[1], 0, y1 - y0)):
        p = (cv2.dilate(m, np.ones((5, 5), np.uint8))[y0:y1, x0:x1] > 0).mean(ax)
        ix = np.where(p > 0.55)[0]
        g = np.split(ix, np.where(np.diff(ix) > 6)[0] + 1) if len(ix) else []
        out.append([float(v.mean()) + (y0 if ax else x0) for v in g])
    return out


def on_paper(im, b):
    """枠の縁が紙の地と同じ色なら True（線画や切り抜き）。写真なら False"""
    x0, y0, x1, y1 = (int(v) for v in b)
    H, W = im.shape[:2]

    def edge(p):  # 枠から p だけ内側（負なら外側）の一周。向かい合う所どうしで比べるので、照明のむらに影響されない
        r = [im[np.clip(y, 0, H - 1), max(0, x0):x1] for y in (y0 + p, y1 - p)] + [im[max(0, y0):y1, np.clip(x, 0, W - 1)] for x in (x0 + p, x1 - p)]
        return np.concatenate([cv2.blur(v[None].astype(np.float32), (15, 1))[0] for v in r])

    q, o = (np.median([edge(p) for p in r], 0) for r in ((5, 7, 9), (-13, -11, -9)))
    return bool((np.abs(q - o).max(1) < 9).mean() > 0.75)


def gutters(m, b, least=16):
    """何も描かれていない帯で分ける。b の中の絵（m=1）を、離れた塊毎の枠にして返す"""
    x0, y0, x1, y1 = (int(v) for v in b)
    a = m[y0:y1, x0:x1]
    if not a.any():
        return []
    ys, xs = np.where(a.any(1))[0], np.where(a.any(0))[0]
    x0, x1, y0, y1 = x0 + int(xs[0]), x0 + int(xs[-1]) + 1, y0 + int(ys[0]), y0 + int(ys[-1]) + 1
    a = m[y0:y1, x0:x1]
    for ax in (0, 1):
        on = np.where(a.any(ax))[0]
        g = np.diff(on)
        if len(g) and g.max() > least:
            c = int(g.argmax())
            c = (int(on[c]) + int(on[c + 1])) // 2
            return sum((gutters(m, r, least) for r in (([x0, y0, x0 + c, y1], [x0 + c, y0, x1, y1]) if ax == 0 else ([x0, y0, x1, y0 + c], [x0, y0 + c, x1, y1]))), [])
    return [[x0, y0, x1, y1]]


def swatches(im, lines, figs):
    """塗りだけの色見本や、紙に近い淡い色の板。すぐ上か下に文字が付いた、角の揃った四角だけを採る → [枠]"""
    H, W = im.shape[:2]
    few = im.reshape(-1, 3)[::97]
    paper = np.array([np.bincount(few[:, c], minlength=256).argmax() for c in range(3)])
    if paper.min() < 200:
        return []
    _, _, st, _ = cv2.connectedComponentsWithStats((np.abs(im.astype(np.int16) - paper).max(axis=2) >= 4).astype(np.uint8), connectivity=4)
    out = []
    for x, y, w, h, n in st[1:]:
        if min(w, h) < 0.02 * H or max(w, h) > min(0.4 * max(W, H), 8 * min(w, h)) or n < 0.97 * w * h:
            continue
        b = [float(x), float(y), float(x + w), float(y + h)]
        if any(inter(r["box"], b) > 0.3 * area(r["box"]) for r in lines) or any(inter(f[0], b) > 0.5 * area(b) for f in figs):
            continue
        if any(min(r["box"][2], b[2]) > max(r["box"][0], b[0]) and (0 <= r["box"][1] - b[3] < 0.02 * H or 0 <= b[1] - r["box"][3] < 0.02 * H) for r in lines):
            out.append(b)
    return out


def heads(m, figs, tabs, W, H):
    """表の左上に小さな絵が付いた頁で、他の表と同じ所に有るのに見落とした絵"""
    near = lambda t: [t[0] - 14, t[1] - 0.06 * H, t[0] + 0.14 * W, t[1] - 3]
    has = {i for i, t in enumerate(tabs) if any(inter(f[0], near(t)) > 0.9 * area(f[0]) for f in figs)}
    out = []
    for i, t in enumerate(tabs if has else []):
        a = [max(0, v) for v in near(t)]
        got = gutters(m, a, 12) if i not in has and a[3] - a[1] > 30 and a[2] - a[0] > 30 else []
        if len(got) == 1 and min(got[0][2] - got[0][0], got[0][3] - got[0][1]) > 14 and max(got[0][2] - got[0][0], got[0][3] - got[0][1]) > 50 and not any(inter(got[0], f[0]) > 0 for f in figs):
            out.append([float(v) for v in got[0]])
    return out


def figures(im, lines, lay, emb, hv, native):
    """図の枠。[(枠, 埋め込み画像 or None, 出所)]"""
    H, W = im.shape[:2]
    text = [r["box"] for r in lines]
    photo = [b for n, s, b in lay if n == "image" and s >= 0.5]

    def backdrop(b):
        """上に文章と別の写真が載っている、背景の画像"""
        own = [q for q in photo if inter(q, b) > 0.5 * area(q)]
        return area(b) > 0.08 * W * H and own and sum(inter(t, b) > 0.6 * area(t) for t in text) >= 3 and max(iou(q, b) for q in photo) < 0.45
    def lined(b):  # 一覧表の写真の欄に、他の写真と縦に並ぶ小さい写真
        return min(b[2] - b[0], b[3] - b[1]) > 22 and sum(abs(q[0] + q[2] - b[0] - b[2]) < 0.03 * W and (q[3] - q[1]) < 3 * (b[3] - b[1]) for q in photo) > 4
    emb = [(b, o) for b, o in emb if not (native and backdrop(b))]
    figs = [(list(b), o, "埋め込み") for b, o in emb]
    rules = np.zeros((H, W), np.uint8)
    for m, ax in ((hv[0], 2), (hv[1], 3)):  # 罫線として消すのは、表の中と、頁を横切る長い線だけ
        n, lb, st, _ = cv2.connectedComponentsWithStats(m)
        for k in range(1, n):
            b = [st[k][0], st[k][1], st[k][0] + st[k][2], st[k][1] + st[k][3]]
            if st[k][ax] > (0.6 * W if ax == 2 else 0.6 * H) or any(t == "table" and v > 0.4 and inter(b, r) > 0.7 * area(b) for t, v, r in lay):
                rules[lb == k] = 1
    blobs, mask = ink(im, lines, rules)
    for name, s, b in sorted(lay, key=lambda r: -r[1]):
        faint = name == "image" and 0.28 <= s < 0.35 and on_paper(im, b) and [q for q in gutters(mask, [max(0, b[0] - 12), max(0, b[1] - 12), min(W, b[2] + 12), min(H, b[3] + 12)], 40) if iou(q, b) > 0.6]  # 自信は低いが、紙の上に1つだけ離れて描かれた絵と合う物
        if name not in ("image", "chart", "header_image", "footer_image") or s < 0.35 and not faint or min(b[2] - b[0], b[3] - b[1]) < 40 and not (name == "image" and s >= 0.5 and lined(b)):
            continue
        b = [max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])]
        if any(inter(f[0], b) > 0.6 * min(area(f[0]), area(b)) for f in figs):  # 既に有る図と同じか、図をまとめて囲んだ枠
            continue
        if on_paper(im, b):  # 線画：文字を除いた絵の範囲に締め、離れていれば分ける
            parts = gutters(mask, b)
            big = max((area(p) for p in parts), default=0)
            main = [p for p in parts if area(p) > 0.12 * big]
            sizes = sorted(area(p) for p in main)
            if len(main) > 1 and (sum(sizes) > 0.75 * area(b) or sizes[0] < 0.3 * sizes[-1]) and area(union(main)) < 0.25 * W * H:
                main = [union(main)]  # 1つの図の中の隙間
            figs += [(p, None, "配置モデル") for p in main if min(p[2] - p[0], p[3] - p[1]) > 12]
        else:
            ids = [r["box"] for r in lines if inter(r["box"], b) > 0.7 * area(r["box"]) and any(w >= 1 for _, w in tokens(r))]
            many = not native and (len(ids) >= 2 or area(b) > 0.45 * W * H)  # 何枚もの写真がまとまっていそうな時だけ、分け方を探す
            figs += [(p, None, "配置モデル") for p in ((lattice(b, ids) or seams(im, b)) if many else [b])]
    band = [union([r["box"] for r in g]) for g in header_rows(lines)]
    for b in blobs:
        if any(b[1] > t[1] - 30 and b[3] < t[3] + 30 for t in band):  # 表の見出しの帯
            continue
        if (sum(inter(b, f[0]) for f in figs) < 0.3 * area(b) and not any(inter(b, f[0]) > 0.5 * area(f[0]) for f in figs) and area(b) < 0.5 * W * H
                and sum(inter(b, t) for t in text) < 0.35 * area(b) and sum(inter(b, t) > 0.7 * area(t) for t in text) < 3):  # 文字が3行以上入っている物は、仕様表等の枠
            figs.append((b, None, "塊"))
    size = [area(f[0]) for f in figs if f[2] != "塊"]
    if len(size) > 1:  # 写真の切れ端
        figs = [f for f in figs if f[2] != "塊" or area(f[0]) > 0.1 * statistics.median(size)]
    for f in list(figs):  # 写真の下端に敷かれた、文字の帯。すぐ上の写真と1つにする
        a = f[0]
        up = next((g for g in figs if g is not f and not g[1] and not f[1] and -30 < a[1] - g[0][3] < 14 and abs(a[0] - g[0][0]) < 14 and abs(a[2] - g[0][2]) < 14 and a[3] - a[1] < 0.35 * (g[0][3] - g[0][1])), None)
        if up and any(inter(a, t) > 0.7 * area(t) for t in text):
            figs = [(union([a, up[0]]), None, up[2]) if g is up else g for g in figs if g is not f]
    figs += [(b, None, "塊") for b in heads(mask, figs, [b for n, v, b in lay if n == "table" and v >= 0.5], W, H)]
    for b in swatches(im, lines, figs):  # 見本の一部だけを囲んでいた枠とは置き換える
        figs = [f for f in figs if inter(f[0], b) < 0.7 * area(f[0])] + [(b, None, "色見本")]
    return figs


# ---------- 図と文字の対応付け ----------
def tokens(r):
    """型番らしい語。[(語, 重み)]。「型番」等の見出しが付いた値＝1.6、1行がその語だけ＝1、文の中＝0.3"""
    t = norm(r["text"])
    if r.get("label"):
        v = TOKEN.search(t)
        return [(v[0].rstrip("./"), 1.6)] if v else []
    k, val = split_key(t)
    if k:
        v = TOKEN.match(val) if k == "型番" else None
        return [(v[0].rstrip("./"), 1.6)] if v else []
    c = re.match(r"^[^A-Za-z0-9]{1,8}[:：]\s*(\S+)$", t)  # 見出しを読み違えていても、「何々：値」の形なら値だけを見る
    t = c[1] if c else t
    t = re.sub(r"^[(\[【<〔]\s*|\s*[)\]】>〕]$", "", t)
    if UNIT.match(t):
        return []
    whole = TOKEN.fullmatch(t)
    if whole:
        return [(t.rstrip("./"), 1.0)] if re.search(r"\d", t) else []
    return [(w.rstrip("./"), 0.3) for w in TOKEN.findall(AMOUNT.sub(" ", t)) if re.search(r"\d", w) and not UNIT.match(w) and len(w) > 1]


def shape(t):
    return re.sub(r"[0-9]+", "9", re.sub(r"[A-Za-z]+", "A", t))


def cluster(f, d, figs, lines, W, H, taken=()):
    """図 f の d 側にある文字。隣の図との中間迄を範囲とし、間が大きく空いたら打ち切る"""
    x0, y0, x1, y1 = f
    w, h = x1 - x0, y1 - y0
    row = [g for g in figs if g is not f and min(g[3], y1) - max(g[1], y0) > 0.3 * min(h, g[3] - g[1])]
    col = [g for g in figs if g is not f and min(g[2], x1) - max(g[0], x0) > 0.3 * min(w, g[2] - g[0])]
    L = max([(g[2] + x0) / 2 for g in row if g[2] <= x0 + 9] + [x0 - 0.6 * w])
    R = min([(g[0] + x1) / 2 for g in row if g[0] >= x1 - 9] + [x1 + 0.6 * w])
    if d == "内":
        return [r for r in lines if inter(r["box"], f) > 0.6 * area(r["box"])]
    if d in "上下":
        lim = min([g[1] for g in col if g[1] >= y1 - 9] + [H, y1 + max(h, 260)]) if d == "下" else max([g[3] for g in col if g[3] <= y0 + 9] + [0, y0 - max(h, 260)])
        c = []
        for r in lines:
            b = r["box"]
            m = (b[0] + b[2]) / 2
            if L <= m <= R and b[0] >= L - 0.15 * w and b[2] <= R + 0.15 * w:
                if (d == "下" and y1 - 8 <= b[1] and b[3] <= lim + 8) or (d == "上" and b[3] <= y0 + 8 and b[1] >= lim - 8):
                    c.append(r)
        c.sort(key=lambda r: r["box"][1], reverse=d == "上")
        out, edge = [], max([y1] + [g[3] for g in row if g[3] < lim]) if d == "下" else min([y0] + [g[1] for g in row if g[1] > lim])  # 高さの違う写真が並ぶ段では、段の端から数える
        near = y1 if d == "下" else y0
        for r in c:
            b, lh = r["box"], r["box"][3] - r["box"][1]
            if not out and (b[1] < edge if d == "下" else b[3] > edge):  # 段の端より手前に文字が有れば、自分の端から数える
                edge = near
            if (b[1] - edge if d == "下" else edge - b[3]) > (max(4.5 * lh, 130) if not out else 1.5 * lh + 6):
                break
            out.append(r)
            edge = max(edge, b[3]) if d == "下" else min(edge, b[1])
        return sorted(out, key=lambda r: (r["box"][1], r["box"][0]))
    if d == "右":
        lim = min([g[0] for g in row if g[0] >= x1 - 9] + [W])
        c = [r for r in lines if r["box"][0] >= x1 - 8 and r["box"][2] <= lim + 8]
    else:
        lim = max([g[2] for g in row if g[2] <= x0 + 9] + [0])
        c = [r for r in lines if r["box"][2] <= x0 + 8 and r["box"][0] >= lim - 8]
    T = max([(g[3] + y0) / 2 for g in col if g[3] <= y0 + 9] + [y0 - 0.6 * h - 40])  # 上下の図との中間迄
    B = min([(g[1] + y1) / 2 for g in col if g[1] >= y1 - 9] + [y1 + 0.6 * h + 40])
    mid = lambda r: (r["box"][1] + r["box"][3]) / 2
    out = [r for r in c if y0 - 8 <= mid(r) <= y1 + 8]
    rest = [r for r in c if r not in out and T < mid(r) < B]
    while out:  # 図の高さの中に有る行から、同じ左端で続いている行へ広げる
        r = next((r for r in rest if any(abs(r["box"][0] - q["box"][0]) < 14 and max(r["box"][1] - q["box"][3], q["box"][1] - r["box"][3]) < 1.3 * (q["box"][3] - q["box"][1]) for q in out)), None)
        if r is None:
            break
        out.append(r)
        rest.remove(r)
    return out


def table_rows(figs, lines, hv, lay, W, H):
    """縦に並んだ図を持つ表。図1つ＝1行とし、見出しの位置から列の名前を決める。{図の番号: {項目: 値}}"""
    out, used, orphan = {}, set(), []
    regions = [list(b) for n, s, b in lay if n == "table" and s > 0.4]
    heads = [r for r in lines if key_of(r["text"])]
    for reg in regions or ([[0, 0, W, H]] if len(heads) >= 3 else []):
        reg = [reg[0] - 12, reg[1] - 12, reg[2] + 12, reg[3] + 12]
        ix = [i for i, f in enumerate(figs) if inter(f[0], reg) > 0.7 * area(f[0]) and i not in used]
        cols = []
        for i in sorted(ix, key=lambda i: figs[i][0][0]):  # 左右に2つ並んだ表は、図の列毎に分ける
            c = (figs[i][0][0] + figs[i][0][2]) / 2
            g = next((g for g in cols if abs(statistics.mean((figs[j][0][0] + figs[j][0][2]) / 2 for j in g) - c) < 0.07 * W), None)
            g.append(i) if g else cols.append([i])
        cols = [sorted(g, key=lambda i: figs[i][0][1]) for g in cols if len(g) >= 2]
        for n, g in enumerate(cols):
            top = figs[g[0]][0][1]
            hd = [r for r in heads if r["box"][3] < top + 12 and r["box"][1] > top - 0.13 * H and reg[0] - 20 <= r["box"][0] <= reg[2] + 20]
            if not hd:
                continue
            y = max(r["box"][1] for r in hd)
            hd = sorted([r for r in hd if abs(r["box"][1] - y) < 30], key=lambda r: r["box"][0])
            span = None
            if len(cols) > 1 and max(Counter(key_of(r["text"]) for r in hd).values()) > 1:  # 同じ見出しが繰り返す＝表が左右に並んでいる。図の列の間隔で区切る
                cx = [statistics.mean((figs[j][0][0] + figs[j][0][2]) / 2 for j in q) for q in cols]
                left = min([figs[i][0][0] for i in cols[0]] + [r["box"][0] for r in hd]) - 12
                step = (cx[-1] - cx[0]) / (len(cx) - 1)
                span = (left + n * step, left + (n + 1) * step)
                hd = [r for r in hd if span[0] < (r["box"][0] + r["box"][2]) / 2 < span[1]]
            if len(hd) < 2:
                continue
            lo, hi = span or (min([hd[0]["box"][0] - 60, *([reg[0]] if regions else []), *(figs[i][0][0] - 12 for i in g)]), max([hd[-1]["box"][2] + 90, *([reg[2]] if regions and len(cols) == 1 else [])]))
            rules, cv = grid(hv, reg)
            ctr = [((r["box"][0] + r["box"][2]) / 2, key_of(r["text"])) for r in hd]
            no = [i for i, r in enumerate(hd) if re.fullmatch(r"(?:No|№|#)\.?", r["text"].strip(), re.I)]
            if no and sum(k == "型番" for _, k in ctr) > len(no):  # 「品番」等の列が別に有れば、「No.」は行の通し番号
                ctr = [(x, "通し番号" if i in no else k) for i, (x, k) in enumerate(ctr)]

            def column(r):
                c = (r["box"][0] + r["box"][2]) / 2
                same = [q for q in ctr if not any(min(q[0], c) < v < max(q[0], c) for v in cv)] if len(cv) >= 3 else []
                left = min((abs(h["box"][0] - r["box"][0]), i) for i, h in enumerate(hd))
                return same[0][1] if len(same) == 1 else ctr[left[1]][1] if left[0] < 14 else min(ctr, key=lambda q: abs(q[0] - c))[1]

            bottom = min(reg[3], figs[g[-1]][0][3] + (figs[g[-1]][0][3] - figs[g[-1]][0][1]))
            body = [(r, column(r)) for r in lines if hd[0]["box"][3] < (r["box"][1] + r["box"][3]) / 2 < bottom and lo <= (r["box"][0] + r["box"][2]) / 2 <= hi
                    and not any(inter(r["box"], figs[i][0]) > 0.5 * area(r["box"]) for i in g)]
            num = [int(r["text"]) for r, k in sorted(body, key=lambda q: q[0]["box"][1]) if k == "型番" and re.fullmatch(r"\d{1,3}", r["text"])]
            serial = len(num) >= max(3, 0.8 * len(g)) and all(b - a == 1 for a, b in zip(num, num[1:]))  # 「No.」の列しか無くても、値が1つずつ増えるなら通し番号
            if serial:
                body = [(r, "通し番号" if k == "型番" else k) for r, k in body]
            if serial or not any(k == "型番" for _, k in ctr):  # 見出しから型番の列が分からない時は、中身で決める
                code = [r for r, k in body if any(w >= 1 and re.search(r"[A-Za-z].*\d|\d.*[A-Za-z]|\d{4}", t) for t, w in tokens(r))]
                if len(code) >= 0.6 * len(g) and len({r["text"] for r in code}) > 0.8 * len(code):
                    x = statistics.median(r["box"][0] for r in code)
                    body = [(r, "型番" if r in code and abs(r["box"][0] - x) < 25 else k) for r, k in body]
            if not any(k == "個数" for _, k in ctr):  # 個数の見出しだけが読めず、隣の列に数字が混ざった時
                for name in sorted({k for _, k in body} - {"型番", "図", "個数", "価格", "寸法", "重量", "縮尺"}):
                    num, oth = ([r for r, k in body if k == name and bool(re.fullmatch(r"\d{1,4}", r["text"])) == v] for v in (True, False))
                    if len(num) >= 0.6 * len(g) and len(oth) >= 0.6 * len(g) and abs(statistics.median(r["box"][0] for r in num) - statistics.median(r["box"][0] for r in oth)) > 40:
                        body = [(r, "個数" if r in num else k) for r, k in body]
            mid = lambda b: (b[1] + b[3]) / 2
            ys = sorted(mid(r["box"]) for r, k in body if k == "型番")
            ys = [y for i, y in enumerate(ys) if i == 0 or y - ys[i - 1] > 14] or [mid(figs[i][0]) for i in g]
            edge = [hd[0]["box"][3], *((a + b) / 2 for a, b in zip(ys, ys[1:])), bottom]
            for k in range(1, len(edge) - 1):  # 罫線が有れば、それを行の境目にする
                near = [v for v in rules if ys[k - 1] < v < ys[k]]
                edge[k] = min(near, key=lambda v: abs(v - edge[k])) if near else edge[k]
            for a, b in zip(edge, edge[1:]):
                d = defaultdict(list)
                for r, k in body:
                    if a < mid(r["box"]) < b and k not in ("図", "通し番号"):
                        d[k].append(r)
                own = [i for i in g if a < mid(figs[i][0]) < b]
                if own:
                    for i in own:
                        out[i] = dict(d)
                elif d.get("型番"):
                    orphan.append(dict(d))  # 図の無い行（見落とし、又は元から図が無い）
            used.update(g)
    return out, orphan


def header_rows(lines):
    """項目名が2つ以上、横に並んでいる行（表の見出し）。[見出しの行の list]"""
    out = []
    for r in sorted((r for r in lines if key_of(r["text"])), key=lambda r: r["box"][1]):
        if out and abs(out[-1][0]["box"][1] - r["box"][1]) < 20:
            out[-1].append(r)
        else:
            out.append([r])
    return [g for g in out if len(g) > 1]


def mend_headers(lines):
    """表の見出しの1字違い（「品番」→「品香」）を直す。候補が複数なら、その表にまだ無い項目を選ぶ"""
    for g in header_rows(lines):
        y = statistics.mean(r["box"][1] for r in g)
        have = {key_of(r["text"]) for r in g}
        for r in lines:
            t = re.sub(r"\s", "", r["text"])
            if abs(r["box"][1] - y) < 20 and not key_of(t) and 2 <= len(t) <= 6 and not re.search(r"[A-Za-z0-9]", t):
                c = {KEYMAP[k]: k for k in JA if len(k) == len(t) and sum(a != b for a, b in zip(k, t)) == 1}
                new = [n for n in c if n not in have] or list(c)
                if len(new) == 1:
                    r["text"] = c[new[0]]


def reread_header(im, lines, eng):
    """表の見出しの帯を2倍に拡大して読み直す。抜けていた項目名だけを足す"""
    H, W = im.shape[:2]
    for g in header_rows(lines):
        b = union([r["box"] for r in g])
        y0, y1 = int(max(0, b[1] - 12)), int(min(H, b[3] + 12))
        for r in eng.read(cv2.resize(im[y0:y1], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), 2 * W):
            q = [r["box"][0] / 2, r["box"][1] / 2 + y0, r["box"][2] / 2, r["box"][3] / 2 + y0]
            if key_of(r["text"]) and not any(inter(q, t["box"]) > 0.3 * area(q) for t in lines):
                lines.append(dict(text=norm(r["text"]), score=r["score"], box=q))


def look(im, b):
    """絵の見た目の要約（同じ絵が何度も出る「印」を見分ける）"""
    a = im[int(b[1]):int(b[3]), int(b[0]):int(b[2])]
    return hash((round((b[2] - b[0]) / 8), round((b[3] - b[1]) / 8), (cv2.resize(a, (6, 6), interpolation=cv2.INTER_AREA) // 40).tobytes())) if min(a.shape[:2]) > 5 else 0


def hidden(page):
    """文字がどれも見えない設定か（スキャンした紙に、読み取りソフトが付けた文字。読み違いが多い）"""
    mode = [raw.FPDFTextObj_GetTextRenderMode(o.raw) for o in page.get_objects(filter=[raw.FPDF_PAGEOBJ_TEXT], max_depth=6)]
    return bool(mode) and mode.count(3) > 0.8 * len(mode)


def hole(im, b, lines):
    """スキャンの端に写った、穴や綴じ目の影（文字の並びより外に有る、むらの無い黒い塊）"""
    x, m = [r["box"][0] for r in lines] + [r["box"][2] for r in lines], 0.01 * im.shape[1]
    if len(x) < 10 or min(x) + m < (b[0] + b[2]) / 2 < max(x) - m:
        return False
    a = im[int(b[1]):int(b[3]), int(b[0]):int(b[2])].max(2)
    dark = cv2.erode((a < 90).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return bool(dark.mean() > 0.25 and a[dark].std() < 12)


def analyze(page, eng, ocr="auto"):
    """1頁 → 図と、図毎の文字の候補"""
    W, H = (round(v * K) for v in page.get_size())
    im = page.render(scale=K).to_numpy()[:, :, :3][:, :, ::-1].copy()
    H, W = im.shape[:2]
    lines = layer_lines(page, H, W)
    emb = embedded(page, W, H, im)
    scan = any(area(b) > 0.8 * W * H for b, _ in emb) and (len(emb) <= 2 or hidden(page))
    native = ocr != "always" and not scan and sum(len(r["text"]) for r in lines) > 20
    how = "PDF内の文字"
    if native and not layer_ok(lines, im, eng):
        native, how = False, "OCR（PDF内の文字が壊れている）"
    ang = 0.0
    if not native:
        how = how if "壊" in how else "OCR"
        ang = eng.tilt(im) if scan or not emb else 0.0
        if 0.15 < abs(ang) < 12:
            im = cv2.warpAffine(im, cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        else:
            ang = 0.0
        lines = clean(eng.read(im))
        reread_header(im, lines, eng)
    emb = [] if scan else strips([(b, o) for b, o in emb if area(b) < 0.8 * W * H])
    lines = [r for r in merge_lines(lines) if not (re.fullmatch(r"[-–—]\s*\d{1,4}\s*[-–—]", r["text"]) and r["box"][1] > 0.9 * H)]  # 頁番号
    if not native:
        mend_headers(lines)
    lay = eng.layout(im)
    hv = find_rules(im)
    figs = figures(im, lines, lay, emb, hv, native or bool(emb))
    if scan:
        figs = [f for f in figs if not hole(im, f[0], lines)]
    figs.sort(key=lambda f: (round(f[0][1] / 60), f[0][0]))
    boxes = [f[0] for f in figs]
    if native:  # 写真に焼き込まれた文字は PDF 内の文字に無いので、図の中だけ OCR する
        seen = [r["box"] for r in lines]
        extra = [r for r in clean(eng.read(im)) if any(inter(r["box"], b) > 0.6 * area(r["box"]) for b in boxes)]
        lines += [r for r in extra if not any(inter(r["box"], b) > 0.3 * area(r["box"]) for b in seen)]
    mark_labels(lines)
    tab, orphan = table_rows(figs, lines, hv, lay, W, H)
    cl = [{d: cluster(b, d, boxes, lines, W, H) for d in "下上右左内"} for b in boxes]
    return dict(im=im, orphan=orphan, figs=figs, lines=lines, table=tab, clusters=cl, how=how, angle=ang, size=(W, H), hv=hv, prints=[look(im, b) for b in boxes])


def decide_shapes(pages, pattern):
    """文書全体で「図毎に1つずつ、違う値で現れる語の形」を探し、型番の形とする"""
    hit = defaultdict(lambda: defaultdict(dict))
    total = sum(len(p["figs"]) for p in pages)
    for n, p in enumerate(pages):
        for i, c in enumerate(p["clusters"]):
            row = p["table"].get(i)
            if row:
                for r in row.get("型番", []):
                    for t, w in tokens(r):
                        hit[shape(t)][(n, i)][t] = max(hit[shape(t)][(n, i)].get(t, 0), 1.6)
                continue
            for d in "下上右左内":
                for r in c[d]:
                    for t, w in tokens(r):
                        w *= 0.8 if d == "左" else 1
                        hit[shape(t)][(n, i)][t] = max(hit[shape(t)][(n, i)].get(t, 0), w)
    one = defaultdict(lambda: defaultdict(list))  # 向き毎に、図の側にその形の語が1つだけ有る図の、語
    for p in pages:
        for i, c in enumerate(p["clusters"]):
            for d in "下上右左内":
                g = defaultdict(set)
                for r in c[d]:
                    for t, w in tokens(r):
                        g[shape(t)].add(t)
                for s, v in g.items():
                    if len(v) == 1:
                        one[s][d] += v
    out = {}
    for s, h in hit.items():
        if max(max(f.values()) for f in h.values()) < 0.8 and not pattern:  # 文の中にしか出て来ない語は、殆どの図に違う値が1つずつ有る、長い物だけ（「15才」等を除く）
            if not any(len(v) >= max(4, 0.6 * total) and len(set(v)) > 0.9 * len(v) and statistics.median(len(t) for t in v) >= 4 for v in one[s].values()):
                continue
        vals = Counter(t for f in h.values() for t in f)
        uniq = len(vals) / max(1, sum(vals.values()))
        best = [max(f.values()) for f in h.values()]
        out[s] = sum(best) * (0.25 + 0.75 * min(1, uniq * 1.5)) * (0.55 if s in ("9", "A") and max(best) < 1.5 else 1)
    return out


FIX = str.maketrans("OoIlSBZ", "0011582")
XIF = str.maketrans("0158", "OISB")


def repair(t, form):
    """読み違えやすい字（O と 0 等）を、文書で一番多い型番の形に合わせて直す"""
    if len(t) != len(form):
        return t
    r = "".join(c.translate(FIX) if f == "9" and not c.isdigit() else c.translate(XIF) if f == "A" and c.isdigit() else c for c, f in zip(t, form))
    return r if exact(r) == form else t


def exact(t):
    return re.sub(r"[0-9]", "9", re.sub(r"[A-Za-z]", "A", t))


def details(rows):
    """文字の行 → {項目: 値}, 残りの行"""
    d, rest, skip = {}, [], set()
    rows = sorted(rows, key=lambda r: (r["box"][1], r["box"][0]))
    for i, r in enumerate(rows):
        if i in skip:
            continue
        t = r["text"]
        k, val = split_key(t)
        if k:
            d.setdefault(k, val)
            continue
        k = key_of(re.sub(r"[:：]$", "", t))
        if k and k != "図":  # 見出しと値が別の欄に分かれている時は、右隣を値とする
            h = r["box"][3] - r["box"][1]
            c = [(q["box"][0], j) for j, q in enumerate(rows) if j != i and j not in skip and q["box"][0] >= r["box"][2] - 4
                 and abs(q["box"][1] + q["box"][3] - r["box"][1] - r["box"][3]) < h and not key_of(q["text"])]
            if c:
                j = min(c)[1]
                d.setdefault(k, rows[j]["text"])
                skip.add(j)
                rest = [q for q in rest if q is not rows[j]]
                continue
        rest.append(r)
    out = []
    for r in rest:
        t = r["text"]
        p = re.search(r"[¥￥]\s*[\d,]+(?:\s*\(.{1,6}\))?|[\d,]{3,}\s*円(?:\s*\(.{1,6}\))?|[$€]\s*[\d,.]+", t)
        if p and "価格" not in d:
            d["価格"] = p[0]
            t = (t[:p.start()] + t[p.end():]).strip(" /|・")
        if not t:
            continue
        s = re.fullmatch(r"(?:Scale\s*)?(1/\d{2,4})", t, re.I)
        q = re.fullmatch(r"[x×]\s*(\d+)|(\d+)\s*(?:個|pcs)", t, re.I)
        if s and "縮尺" not in d:
            d["縮尺"] = s[1]
        elif q and "個数" not in d:
            d["個数"] = q[1] or q[2]
        else:
            out.append(dict(r, text=t))
    return d, out


def pick(rows, shapes, pattern):
    """文字の行から型番を1つ選ぶ。(点, 語, 行)"""
    best = (0.0, "", None)
    for r in rows:
        for t, w in ([(m[0], 1.6) for m in re.finditer(pattern, norm(r["text"]))] if pattern else tokens(r)):
            k = shapes.get(shape(t), 0)
            if w >= 1.6:
                k = max(k, 0.5)
            elif w >= 1 and (re.search(r"[A-Za-z]", t) or (t[0] == "0" and len(t) <= 3 and "A9" in shapes)):  # 「O4」を「04」と読んだ物も候補に残す
                k = max(k, 0.15)
            s = w * (1 if pattern else k) * (1.1 if exact(t) == shapes.get("書き方") else 1)
            if s > best[0]:
                best = (s, t, r)
    return best


def better(n, p, old, cand, pattern=None):
    """1頁の組み合わせを、塊毎の対応付け（catalog.py）と比べる。図毎に違う型番がほぼ揃っていれば今迄の答え、揃っていなければ塊毎の答えを採る"""
    if len(p["figs"]) < 2 or not cand:
        return old
    use = cand + (catalog.capitals(p) if not pattern and len({c["t"] for c in cand if c["w"] > 0.5}) < 0.3 * len(p["figs"]) else [])
    new, good = catalog.relink(p, use), {c["t"] for c in use if c["w"] >= 0.5}
    sure = {catalog.kind(c["t"]) for c in use if c["w"] >= 0.4}  # 型番らしい書き方
    got = {it["id"] for it in old if it["box"] and it["id"] and catalog.kind(it["id"]) in sure and not catalog.MEASURE.match(it["id"])}  # 今迄の方法で、違う型番が付いた図の数
    alt = {t for q in new for t in (q[1], *q[2])} & good
    if len(got) >= 0.85 * len(new) or len(alt) < 0.8 * len(got) or not alt:
        return old
    same, out = {(it["fig"], it["id"]): it for it in old if it["box"] and it["id"]}, []
    for i, t, more, d, c, text, why in new:
        det, rest = details(text)
        det.pop("型番", None)
        name = [q["text"] for q in rest]
        if name and "名称" not in det:
            det["名称"] = name.pop(0)
        if name:
            det["説明"] = " ".join(name)
        was = same.get((i, t))  # 型番が今迄の答えと同じ図は、今迄の詳細を使う
        if was and not more and was["detail"]:
            det, text = dict(was["detail"]), [dict(text=v) for v in was["text"]]
        if more:
            det["他の型番"] = "、".join(more)
        f = p["figs"][i]
        out.append(dict(page=n, fig=i, box=f[0], source=f[2], how=p["how"], id=t, side=d, line=c["b"] if c else None, score=p["lines"][c["i"]]["score"] if c else 0, detail=det, text=[q["text"] for q in text], block=why))
    return out


def assign(pages, pattern=None):
    """頁毎に「文字は図のどちら側か」を決め、型番・名前・詳細を図に付ける"""
    cand = catalog.collect(pages, pattern)
    shapes = decide_shapes(pages, pattern)
    top = max(shapes.values(), default=0)
    shapes = {s: v / top for s, v in shapes.items() if v > 0.2 * top}
    form = Counter(exact(t) for t in sorted({t for p in pages for r in p["lines"] for t, w in tokens(r) if shapes.get(shape(t), 0) > 0.5}))  # 並べてから数える（同数の時に、実行の度に答えが変わらない様に）。 同じ形（MSM-07 と HG-0012）なら、文書の中で一番多い書き方を選ぶ
    if form:
        shapes["書き方"] = form.most_common(1)[0][0]
    items = []
    for n, p in enumerate(pages):
        free = [i for i in range(len(p["figs"])) if i not in p["table"]]
        score = {}
        for d in "下上右左内":
            got = [pick(p["clusters"][i][d], shapes, pattern) for i in free]
            dup = Counter(id(g[2]) for g in got if g[2])
            gap = [min(max(0, r["box"][1] - b[3], b[1] - r["box"][3], r["box"][0] - b[2], b[0] - r["box"][2]) for r in p["clusters"][i][d]) for i, g in zip(free, got) if g[2] for b in [p["figs"][i][0]]]
            score[d] = sum(g[0] / dup[id(g[2])] for g in got if g[2]) * (0.9 if d == "左" else 1) / (1 + (statistics.median(gap) if gap else 0) / 150)  # 番号は、付いている図の近くに有る
        order = sorted("下上右左内", key=lambda d: -score[d])
        side = {i: order for i in free}
        both, seen = [], set()
        for i in free:  # 写真と文字の左右が段毎に入れ替わる頁：図毎に、右か左の良い方
            v, d, r = max(((g[0], d, g[2]) for d in "右左" for g in [pick(p["clusters"][i][d], shapes, pattern)]), key=lambda q: q[0])
            if r is not None and id(r) not in seen:
                seen.add(id(r))
                both.append((v, i, d, min(max(0, q["box"][0] - p["figs"][i][0][2], p["figs"][i][0][0] - q["box"][2]) for q in p["clusters"][i][d])))
        if both and 0.85 * sum(b[0] for b in both) / (1 + statistics.median(b[3] for b in both) / 150) > score[order[0]]:
            side.update({i: [d] + [q for q in order if q != d] for _, i, d, _ in both})
        first = {i: pick(p["clusters"][i][side[i][0]], shapes, pattern) for i in free}  # 頁で一番多い向きで決まる図を先に確定させる
        used = {id(r): i for i, (v, _, r) in first.items() if r is not None and v >= 0.12}
        for row in p["orphan"]:
            _, t, r = pick(row["型番"], shapes, pattern)
            r = r or row["型番"][0]
            items.append(dict(page=n, fig=None, box=None, source="", how=p["how"], id=t or r["text"], side="表", score=r["score"], detail={k: " ".join(q["text"] for q in v) for k, v in row.items() if k != "型番"}, text=[]))
        for i, f in enumerate(p["figs"]):
            it = dict(page=n, fig=i, box=f[0], source=f[2], how=p["how"])
            row = p["table"].get(i)
            if row is not None:
                _, t, r = pick(row.get("型番", []), {**defaultdict(float), **shapes}, pattern)
                if not t and row.get("型番"):
                    t, r = row["型番"][0]["text"], row["型番"][0]
                it.update(id=t, side="表", score=r["score"] if r else 0, detail={k: " ".join(q["text"] for q in v) for k, v in row.items() if k != "型番"}, text=[q["text"] for v in row.values() for q in v])
            else:
                for d in side[i]:
                    rows = [r for r in p["clusters"][i][d] if used.get(id(r), i) == i]
                    s, t, r = pick(rows, shapes, pattern)
                    if t and s >= 0.12:
                        break
                else:
                    d, rows, t, r = side[i][0], [], "", None
                det, rest = details(rows)
                det.pop("型番", None)
                same = next((q["text"] for q in rest if r is not None and q["box"] == r["box"]), None)
                name = [q["text"] for q in rest if r is None or q["box"] != r["box"]]
                if same:  # 型番と同じ行に書かれた名前
                    s = re.sub(r"^(?:型番|品番|部品番号|Part No\.?|Model No\.?|No\.?)\s*[:：]?\s*", "", same.replace(t, " ", 1), flags=re.I).strip(" :：/|・-[]()【】")
                    m = re.search(r"(?<!\d)1/\d{2,4}(?!\d)", s)
                    if m:
                        det.setdefault("縮尺", m[0])
                        s = s.replace(m[0], " ").strip(" /|・")
                    name = ([s] if len(s) > 1 else []) + name
                if name and "名称" not in det:
                    det["名称"] = name.pop(0)
                if name:
                    det["説明"] = " ".join(name)
                if t:
                    used.update({id(q): i for q in rows})
                it.update(id=t, side=d, line=r["box"] if r else None, score=r["score"] if r else 0, detail=det, text=[q["text"] for q in rows])
            items.append(it)
        mine = [it for it in items if it["page"] == n]  # 型番の無い図と、使われていない型番の両方が有る頁は、組み合わせがずれている疑い
        have = {it["id"] for it in mine}
        left = {t for r in p["lines"] for t, w in tokens(r) if w >= 1 and shapes.get(shape(t), 0) > 0.5} - have
        if left and any(not it["id"] for it in mine) and len(left) >= 0.15 * len(mine):
            for it in mine:
                it["odd"] = True
    items = [it for n, p in enumerate(pages) for it in better(n, p, [it for it in items if it["page"] == n], cand[n], pattern)]
    form = Counter(exact(it["id"]) for it in items if it["id"])
    count = Counter(it["id"] for it in items if it["id"])
    size = defaultdict(Counter)
    for it in items:
        if it["id"]:
            size[shape(it["id"])][len(it["id"])] += 1
    for it in items:
        why = []
        if it["id"] and form:
            near = [f for f, c in form.most_common(6) if len(f) == len(it["id"]) and c >= 3 and c > 4 * form[exact(it["id"])]]
            fixed = repair(it["id"], near[0]) if near else it["id"]
            if fixed != it["id"]:
                why.append(f"字の読み違えを直した（{it['id']}）")
                it["id"] = fixed
        if not it["id"]:
            why.append("型番が見付からない")
        elif "block" in it:
            why += it["block"] + (["同じ型番が複数有る"] if count[it["id"]] > 1 else [])
        elif not pattern and shape(it["id"]) not in shapes:
            why.append("型番の形が他と違う")
        elif count[it["id"]] > 1:
            why.append("同じ型番が複数有る")
        n = size[shape(it["id"])].most_common(1)
        if it["id"] and n and n[0][1] >= 4 and n[0][1] >= 0.8 * sum(size[shape(it["id"])].values()) and len(it["id"]) != n[0][0]:
            why.append("桁数が他と違う")
        if it.get("odd") and it["id"] and it["side"] != "表":
            why.append("図との組み合わせが怪しい")
        if it["box"] is None:
            why.append("図が見付からない")
        if it["id"] and it["score"] < 0.85:
            why.append("文字が読みにくい")
        it["check"] = "、".join(why)
    return items


def reread(pages, items, eng):
    """型番が抜けた図だけ、同じ頁の他の図で型番が有った側を2倍に拡大して読み直す。足した行の数を返す"""
    n = 0
    for k, p in enumerate(pages):
        its = [it for it in items if it["page"] == k and it["box"] and it["side"] != "表"]
        ok = [it for it in its if it["id"]]
        miss = [it for it in its if not it["id"]]
        if not miss or len(ok) < max(3, len(miss)):
            continue
        d = Counter(it["side"] for it in ok).most_common(1)[0][0]
        W, H = p["size"]
        for it in miss:
            x0, y0, x1, y1 = it["box"]
            g = {"下": [x0 - 20, y1, x1 + 20, y1 + 140], "上": [x0 - 20, y0 - 140, x1 + 20, y0], "右": [x1, y0 - 10, x1 + 500, y1 + 10], "左": [x0 - 500, y0 - 10, x0, y1 + 10], "内": it["box"]}[d]
            g = [int(max(0, g[0])), int(max(0, g[1])), int(min(W, g[2])), int(min(H, g[3]))]
            if min(g[2] - g[0], g[3] - g[1]) < 12:
                continue
            a = cv2.resize(p["im"][g[1]:g[3], g[0]:g[2]], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            if d in "上下":  # 短い番号は文字の検出から漏れやすい。同じ段の番号の高さに当たりを付けて、直接読む
                near = [q for q in ok if q["line"] and abs(q["box"][1] + q["box"][3] - y0 - y1) < 0.9 * (y1 - y0 + q["box"][3] - q["box"][1])]
                if near:
                    t, u = (statistics.median(q["line"][v] for q in near) for v in (1, 3))
                    w = 0.8 * max(q["line"][2] - q["line"][0] for q in near)
                    c = [(x0 + x1) / 2 - w, t - 3, (x0 + x1) / 2 + w, u + 3]
                    z = p["im"][int(max(0, c[1])):int(c[3]), int(max(0, c[0])):int(c[2])]
                    if min(z.shape[:2]) > 8 and not any(inter(c, q["box"]) > 0.3 * area(q["box"]) for q in p["lines"]):
                        v, v_ok = eng.recognize([z])[0]
                        if v_ok > 0.7 and TOKEN.fullmatch(norm(v)) and shape(norm(v)) in {shape(q["id"]) for q in ok}:
                            p["lines"].append(dict(text=norm(v), score=v_ok, box=c))
                            n += 1
                            continue
            for r in eng.read(a):
                b = [r["box"][0] / 2 + g[0], r["box"][1] / 2 + g[1], r["box"][2] / 2 + g[0], r["box"][3] / 2 + g[1]]
                if r["score"] > 0.7 and not any(inter(b, q["box"]) > 0.3 * area(b) for q in p["lines"]) and re.search(r"\d", r["text"]):
                    p["lines"].append(dict(text=norm(r["text"]), score=r["score"], box=b))
                    n += 1
        boxes = [f[0] for f in p["figs"]]
        p["clusters"] = [{d: cluster(b, d, boxes, p["lines"], W, H) for d in "下上右左内"} for b in boxes]
    return n


def crop(pdf, page, it, info, fig):
    """画像を保存用に切り出す。埋め込みなら元の画素、そうでなければ頁を高い解像度で描き直す"""
    if fig[1] is not None:
        try:
            a = fig[1].get_bitmap(render=True, scale_to_original=True).to_numpy()
            a = a[:, :, :3] if a.ndim == 3 and a.shape[2] >= 3 else np.repeat(a.reshape(a.shape[0], a.shape[1], -1)[:, :, :1], 3, 2)
            return a[:, :, ::-1]
        except Exception:
            pass
    x0, y0, x1, y1 = it["box"]
    m = 0 if it["source"] in ("配置モデル", "色見本") else 6
    if info["angle"] == 0:
        s = 2
        big = page.render(scale=K * s, crop=(max(0, x0 - m) / K, max(0, info["size"][1] - y1 - m) / K, max(0, info["size"][0] - x1 - m) / K, max(0, y0 - m) / K)).to_numpy()
        return big[:, :, :3][:, :, ::-1]
    return info["im"][max(0, int(y0) - m):int(y1) + m, max(0, int(x0) - m):int(x1) + m]


def run(path, out, eng, pattern=None, ocr="auto", pages=None, see=None):
    pdf = pdfium.PdfDocument(path)
    sel = [i for i in range(len(pdf)) if pages is None or i + 1 in pages]
    docs = [pdf[i] for i in sel]
    info = [analyze(p, eng, ocr) for p in docs]
    if pattern:  # 長い番号の一部だけに合うのを防ぐ
        pattern = rf"(?<![A-Za-z0-9-])(?:{pattern})(?![A-Za-z0-9-])"
    items = assign(info, pattern)
    if reread(info, items, eng):
        items = assign(info, pattern)
    if see:  # 画像を見るモデルにも答えさせて、合わせる
        items = vlm.apply(info, items, see)
    d = Path(out) / Path(path).stem
    (d / "img").mkdir(parents=True, exist_ok=True)
    rows = []
    for it in items:
        q, f = info[it["page"]], ""
        if it["box"]:
            f = f"img/p{sel[it['page']] + 1:03d}_{it['fig']:02d}.png"
            cv2.imencode(".png", crop(pdf, docs[it["page"]], it, q, q["figs"][it["fig"]])[:, :, ::-1])[1].tofile(str(d / f))
        rows.append(dict(型番=it["id"], 詳細=it["detail"], 画像=f, 頁=sel[it["page"]] + 1, 位置=[round(v / K, 1) for v in it["box"]] if it["box"] else None, 傾き=round(q["angle"], 2),
                         図の出所=it["source"], 文字の出所=it["how"], 文字の側=it["side"], 確からしさ=round(it["score"], 3), 要確認=it["check"], 文字=it["text"]))
    (d / "items.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    cols = [k for k in ("名称", "個数", "材質", "色", "価格", "寸法", "仕様", "重量", "縮尺", "表の行", "備考", "説明", "他の型番") if any(k in r["詳細"] for r in rows)]
    with open(d / "items.csv", "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["型番", *cols, "画像", "頁", "要確認"])
        w.writerows([r["型番"], *(r["詳細"].get(k, "") for k in cols), r["画像"], r["頁"], r["要確認"]] for r in rows)
    return rows, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--id-pattern", help="型番の正規表現。省くと文書から自動で決める")
    ap.add_argument("--ocr", choices=("auto", "always"), default="auto")
    ap.add_argument("--ocr-model", choices=("small", "mixed", "medium"), default="mixed")
    ap.add_argument("--pages", help="例: 1-5,8")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--vlm", metavar="URL", help="画像を見る公開モデルを動かしている llama-server の場所。例: http://127.0.0.1:8080（README 参照）")
    a = ap.parse_args()
    pages = None
    if a.pages:
        pages = {n for s in a.pages.split(",") for n in range(int(s.split("-")[0]), int(s.split("-")[-1]) + 1)}
    eng = Engine(a.ocr_model, a.threads)
    for f in a.pdf:
        rows, _ = run(f, a.out, eng, a.id_pattern, a.ocr, pages, a.vlm)
        print(f"{f}: 図 {sum(bool(r['画像']) for r in rows)} 点、型番有り {sum(bool(r['型番']) for r in rows)} 点、要確認 {sum(bool(r['要確認']) for r in rows)} 点")


if __name__ == "__main__":
    main()
